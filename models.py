"""The three frozen models: Stable Diffusion 1.5 (score distillation), CLIP ViT-B/32 (parent necessity)
and Qwen3-VL (the referee). None of them is trained."""
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

PROMPT_SUFFIX = "minimal 2d line drawing. on a white background."
NEGATIVE_PROMPT = "unrealistic, blurry, low quality, out of focus, ugly, low contrast, dull, dark, low-resolution, gloomy"


class ScoreDistillation:
    """Score distillation sampling from Stable Diffusion 1.5, in its noise-free form (Katzir et al., 2024).
    Adapted from the Stroke of Surprise code, itself adapted from calligraph (Daniel Berio, 2025)."""

    def __init__(self, target, device, seed=0, guidance=100.0, t_range=(0.05, 0.95),
                 model="stable-diffusion-v1-5/stable-diffusion-v1-5"):
        from diffusers import AutoPipelineForText2Image, DDIMScheduler
        pipe = AutoPipelineForText2Image.from_pretrained(model, torch_dtype=torch.float16).to(device)
        self.vae, self.unet = pipe.vae, pipe.unet
        self.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
        self.alphas = self.scheduler.alphas_cumprod.to(device)
        n = self.scheduler.config.num_train_timesteps
        self.t_min, self.t_max = max(int(t_range[0] * n), 1), min(int(t_range[1] * n), n - 1)
        self.guidance, self.device = guidance, device
        self.generator = torch.Generator(device=device).manual_seed(seed)
        embs = []
        for text in (f"{target} {PROMPT_SUFFIX}", NEGATIVE_PROMPT, ""):              # target, negative, null
            ids = pipe.tokenizer([text], padding="max_length", max_length=pipe.tokenizer.model_max_length,
                                 truncation=True, return_tensors="pt").input_ids.to(device)
            with torch.no_grad():
                embs.append(pipe.text_encoder(ids)[0])
        self.text = torch.cat(embs)

    def __call__(self, img):
        """img [512, 512, 3] in [0, 1] -> a loss whose gradient is the score-distillation gradient."""
        x = img.permute(2, 0, 1)[None].half()
        z = self.vae.encode(x * 2 - 1).latent_dist.sample() * self.vae.config.scaling_factor
        with torch.no_grad():
            t = torch.randint(self.t_min, self.t_max + 1, (1,), dtype=torch.long, device=self.device, generator=self.generator)
            noise = torch.normal(torch.zeros_like(z), torch.ones_like(z), generator=self.generator)
            zt = self.scheduler.add_noise(z, noise, t).half()
            e_text, e_neg, e_null = self.unet(torch.cat([zt] * 3), torch.cat([t] * 3), encoder_hidden_states=self.text).sample.chunk(3)
            w = (1 - self.alphas[t]).view(-1, 1, 1, 1)
            delta_c = self.guidance * (e_text - e_null)
            delta_d = e_null if t.item() < 200 else e_null - e_neg
            grad = torch.nan_to_num(w * (delta_c + delta_d)).float()
        return (grad * z).sum(1).mean()


class ClipSimilarity:
    """Cosine similarity between a render and the target word in CLIP ViT-B/32."""

    def __init__(self, target, device, model="openai/clip-vit-base-patch32"):
        from transformers import CLIPModel, CLIPTokenizer
        self.clip = CLIPModel.from_pretrained(model).to(device).eval().requires_grad_(False)
        with torch.no_grad():
            tok = CLIPTokenizer.from_pretrained(model)([target], return_tensors="pt").to(device)
            t = self.clip.text_projection(self.clip.text_model(**tok).pooler_output)
        self.text = t / t.norm(dim=-1, keepdim=True)
        self.mean = torch.tensor([0.4815, 0.4578, 0.4082], device=device).view(1, 3, 1, 1)
        self.std = torch.tensor([0.2686, 0.2613, 0.2758], device=device).view(1, 3, 1, 1)

    def __call__(self, img):
        x = F.interpolate(img.permute(2, 0, 1)[None], size=224, mode="bilinear", align_corners=False)
        f = self.clip.visual_projection(self.clip.vision_model(pixel_values=(x - self.mean) / self.std).pooler_output)
        return (f / f.norm(dim=-1, keepdim=True) * self.text).sum()


QUESTIONS = ['Does this simple line drawing show {}? Answer with only "Yes" or "No".',
             'Is this sketch a recognizable drawing of {}? Answer with only "Yes" or "No".']


class Referee:
    """Qwen3-VL answering yes/no questions about a render. phi = log-odds of "Yes" over "No"."""

    def __init__(self, model, workdir, device="cuda"):
        from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
        self.vlm = Qwen3VLForConditionalGeneration.from_pretrained(model, dtype=torch.bfloat16, device_map=device).eval()
        self.vlm.requires_grad_(False)
        self.proc = AutoProcessor.from_pretrained(model)
        self.yes = self.proc.tokenizer.encode("Yes", add_special_tokens=False)[0]
        self.no = self.proc.tokenizer.encode("No", add_special_tokens=False)[0]
        self.png, self.device, self.batch = workdir / "referee_view.png", device, None

    def _save(self, img):
        Image.fromarray((img.detach() * 255 + 0.5).clamp(0, 255).byte().cpu().numpy()).save(self.png)

    def _inputs(self, questions):
        msgs = [[{"role": "user", "content": [{"type": "image", "image": str(self.png)}, {"type": "text", "text": q}]}]
                for q in questions]
        return self.proc.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True, return_dict=True,
                                             return_tensors="pt", padding=True).to(self.device)

    @torch.no_grad()
    def phi(self, views, target):
        """Mean log-odds that the drawing shows the target, over the views and both phrasings."""
        vals = []
        for img in views:
            self._save(img)
            for q in QUESTIONS:
                logits = self.vlm(**self._inputs([q.format(target)])).logits[0, -1].float()
                vals.append((logits[self.yes] - logits[self.no]).item())
        return float(np.mean(vals))

    def _pixels(self, img):
        # the Qwen image processor written in torch, so that the reward has a gradient (no resizing: side a multiple of 32)
        ip = self.proc.image_processor
        mean = torch.tensor(ip.image_mean, device=img.device, dtype=img.dtype).view(3, 1, 1)
        std = torch.tensor(ip.image_std, device=img.device, dtype=img.dtype).view(3, 1, 1)
        ps, tp, ms = ip.patch_size, ip.temporal_patch_size, ip.merge_size
        x = ((img.permute(2, 0, 1) - mean) / std)[None].repeat(tp, 1, 1, 1)
        gh, gw = x.shape[2] // ps, x.shape[3] // ps
        x = x.reshape(1, tp, 3, gh // ms, ms, ps, gw // ms, ms, ps).permute(0, 3, 6, 4, 7, 2, 1, 5, 8)
        return x.reshape(gh * gw, 3 * tp * ps * ps), torch.tensor([[1, gh, gw]], device=img.device)

    def contrastive_reward(self, img, target, parents, alpha=1.0):
        """J = phi(target) - alpha * logsumexp_i phi(parent_i), differentiable in the render img.
        Returns J and the log-odds [target, parent_1, ...]."""
        names = [target] + list(parents)
        if self.batch is None or self.batch[0] != names:                    # questions are tokenised once
            self._save(img)
            inp = self._inputs([QUESTIONS[0].format(n) for n in names])
            ref = self.proc.image_processor(images=Image.open(self.png).convert("RGB"), return_tensors="pt")
            mine, thw = self._pixels(img.detach())
            assert ref["image_grid_thw"].tolist() == thw.tolist(), "the referee render must be a multiple of 32 pixels wide"
            assert (ref["pixel_values"].to(img.device).float() - mine.float()).abs().max() < 0.05, "image preprocessing mismatch"
            last = (torch.arange(inp["attention_mask"].shape[1], device=self.device)[None] * inp["attention_mask"]).argmax(1)
            self.batch = (names, {k: v for k, v in inp.items() if k not in ("pixel_values", "image_grid_thw")}, last)
        _, inp, last = self.batch
        n = len(names)
        pv, thw = self._pixels(img)
        logits = self.vlm(**inp, pixel_values=torch.cat([pv] * n).to(self.vlm.dtype), image_grid_thw=thw.repeat(n, 1),
                          use_cache=False).logits[torch.arange(n, device=self.device), last].float()
        phi = logits[:, self.yes] - logits[:, self.no]
        return phi[0] - alpha * torch.logsumexp(phi[1:], 0), phi.detach()
