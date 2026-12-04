r"""Crossover Sketching: create a child sketch from the strokes of its parents.

Given two to five parent sketches and a target word, the child is assembled only from copies of the parents'
strokes, each bent slightly. No stroke is drawn and the parents never change.

    python crossover.py --parents examples/deer/fish.svg examples/deer/dog.svg \
                        --names "a fish" "a dog" --target "a deer, side view" --out out/deer
"""
import argparse, itertools, json, random, time
from pathlib import Path
import numpy as np
import torch
from PIL import Image

from sketch import S, load_svg, save_svg, render, keep_gate, overlap
from models import ScoreDistillation, ClipSimilarity, Referee

# Settings (paper, supplementary Table "Hyper-parameters")
LR_BEND, LR_KEEP = 0.2, 0.1                 # Adam learning rates for the bends and the keep scores
KEEP_MAX = 3.0                              # keep scores start at 3 and stay in [-3, 3]
LAMBDA_NEC, MU = 10.0, 0.03                 # parent necessity: weight and CLIP margin
LAMBDA_OV, LAMBDA_KEEP, LAMBDA_BEND, LAMBDA_BOX = 5.0, 0.3, 50.0, 10.0
PRUNE_FROM, PRUNE_K, ETA, DELTA = 0.3, 3, 0.25, 1.0   # verified pruning
ALPHA, BETA = 1.0, 1.0                      # contrastive steering
RES_CHILD, RES_PARENT, RES_REFEREE = 512, 224, 448
COLORS = ["#d95c34", "#20a078", "#4469da", "#cf409f", "#dca72f"]   # parent colours used to trace strokes


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--parents", nargs="+", required=True, help="two to five parent sketches (SVG)")
    ap.add_argument("--names", nargs="+", required=True, help='what each parent shows, e.g. "a fish" "a dog"')
    ap.add_argument("--target", required=True, help='what the child should show, e.g. "a deer, side view"')
    ap.add_argument("--steps", type=int, default=2000, help="optimisation steps T (paper: 2,000; 5,000 for the best results)")
    ap.add_argument("--save_every", type=int, default=100, help="save the child every this many steps")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="out/child")
    ap.add_argument("--referee", default="Qwen/Qwen3-VL-32B-Instruct")
    a = ap.parse_args()
    N, T = len(a.parents), a.steps
    assert 2 <= N <= 5 and len(a.names) == N, "give two to five parents and one name per parent"
    K = 125 if T < 3000 else T // 40          # referee checks every K steps
    m = 3 if N == 2 else 2                     # floor: strokes each parent keeps at least

    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    dev, out = torch.device("cuda"), Path(a.out)
    (out / "steps").mkdir(parents=True, exist_ok=True)

    # ---------------- Stroke donation: every parent stroke is copied into the child, kept and unbent.
    # Each copy has a keep score ℓ (its opacity) and a bend Δ of its 4 control points; the parents never change.
    loaded = [load_svg(f) for f in a.parents]
    P = [x.to(dev) for x, _ in loaded]
    width = float(np.mean([w for _, w in loaded]))
    sizes = [len(x) for x in P]
    first = np.cumsum([0] + sizes)                                        # parent i owns copies first[i] : first[i+1]
    bend = [torch.zeros_like(x, requires_grad=True) for x in P]
    keep = [torch.full((n,), KEEP_MAX, device=dev, requires_grad=True) for n in sizes]
    opt = torch.optim.Adam([{"params": bend, "lr": LR_BEND}, {"params": keep, "lr": LR_KEEP}])
    copies = lambda: torch.cat([p + b for p, b in zip(P, bend)])
    kept = lambda: torch.cat([(k > 0).float() for k in keep])
    print(f"{' + '.join(a.names)} -> {a.target}   ({' + '.join(map(str, sizes))} strokes, {T} steps)", flush=True)

    sds = ScoreDistillation(a.target, dev, seed=a.seed)
    clip = ClipSimilarity(a.target, dev)
    referee = Referee(a.referee, out, dev)
    w = 2.0 / N                                                           # keeps loss scales equal for any number of parents
    pairs = list(itertools.combinations(range(N), 2))
    rgb = torch.tensor([[int(c[i:i + 2], 16) / 255 for i in (1, 3, 5)] for c in COLORS], device=dev)
    colors = torch.cat([rgb[i].expand(n, 3) for i, n in enumerate(sizes)])

    def views(on):                                                        # the referee looks at two slightly shifted renders
        return [render(copies() + torch.tensor(s, device=dev), on, width=width, res=S)[0] for s in ((0.0, 0.0), (8.0, -8.0))]

    def save(name, on):                                                   # child as SVG (black) and PNG (coloured by parent)
        with torch.no_grad():
            save_svg(out / f"{name}.svg", copies()[on > 0.5], width)
            img = render(copies(), on, colors, width=width, res=S)[0]
            Image.fromarray((img * 255).round().byte().cpu().numpy()).save(out / f"{name}.png")

    best = {"phi": -1e9, "step": 0, "state": None}
    log, t0 = [], time.time()
    for it in range(T + 1):
        prog = it / T
        G = [keep_gate(k, max(0.2, 1 - prog), max(0.0, 1 - 2 * prog)) for k in keep]   # opacity of every copy
        X = [p + b for p, b in zip(P, bend)]
        child, _ = render(torch.cat(X), torch.cat(G), width=width, res=RES_CHILD)
        own = [render(x, g, width=width, res=RES_PARENT) for x, g in zip(X, G)]         # each parent's share of the child

        # L_copy: score distillation towards the target, plus overlap, keep and bend penalties and a canvas term
        loss = sds(child)
        loss = loss + LAMBDA_OV * sum(overlap(own[i][1], own[j][1], 2.0 * RES_PARENT / S) for i, j in pairs) / len(pairs)
        loss = loss + LAMBDA_KEEP * min(1.0, max(0.0, 2 * prog - 1)) * w * sum(torch.sigmoid(k).mean() for k in keep)
        loss = loss + LAMBDA_BEND * w * sum(((b / S) ** 2).mean() for b in bend)
        xc = torch.cat(X) / S
        loss = loss + LAMBDA_BOX * (torch.relu(0.06 - xc) + torch.relu(xc - 0.94)).mean()
        # ---------------- Parent necessity: the whole child must look more like the target than any parent's share of it
        s_child = clip(child)
        loss = loss + LAMBDA_NEC * w * sum(torch.relu(MU - (s_child - clip(img))) for img, _ in own)
        opt.zero_grad(); loss.backward()

        # ---------------- Referee-guided optimisation, every K steps
        check = it % K == 0 and it < T
        if check:   # contrastive steering: gradient of J, rescaled to the size of the loss gradient
            params = bend + keep
            g_loss = [p.grad.clone() for p in params]
            for p in params:
                p.grad = None
            hard = lambda k: (k > 0).float() + torch.sigmoid(k) - torch.sigmoid(k).detach()
            J, phi = referee.contrastive_reward(render(copies(), torch.cat([hard(k) for k in keep]), width=width, res=RES_REFEREE)[0],
                                                a.target, a.names, ALPHA)
            (-J).backward()
            for p, g in zip(params, g_loss):
                gj = p.grad if p.grad is not None else torch.zeros_like(p)
                p.grad = g + BETA * g.norm() / (gj.norm() + 1e-12) * gj
        opt.step()
        with torch.no_grad():
            for k in keep:
                k.clamp_(-KEEP_MAX, KEEP_MAX)
                if int((k > 0).sum()) < m:                                 # floor: switch the strongest strokes back on
                    top = torch.topk(k, min(m, len(k))).indices
                    k[top] = k[top].clamp(min=0.5)

        if check:   # verified pruning: the k weakest kept copies leave only if the referee still sees the target
            with torch.no_grad():
                on = kept()
                phi_y, action = referee.phi(views(on), a.target), "-"
                if phi_y > best["phi"]:
                    best = {"phi": phi_y, "step": it, "state": [t.clone() for t in bend + keep]}
                if it >= PRUNE_FROM * T:
                    scores, n_on, cand = torch.cat(keep), [int((k > 0).sum()) for k in keep], []
                    for s in torch.argsort(scores).tolist():
                        i = int(np.searchsorted(first, s, side="right") - 1)
                        if scores[s] > 0 and n_on[i] > max(1, m) and len(cand) < PRUNE_K:
                            cand.append(s); n_on[i] -= 1
                    if cand:
                        trial = on.clone(); trial[cand] = 0
                        phi_try = referee.phi(views(trial), a.target)
                        ok = phi_try >= phi_y - ETA
                        for s in cand:
                            i = int(np.searchsorted(first, s, side="right") - 1)
                            keep[i][s - first[i]] = -KEEP_MAX if ok else keep[i][s - first[i]] + DELTA   # removed, or put back
                        action = f"{'removed' if ok else 'refused to remove'} {len(cand)}"
                        if ok:
                            phi_y = phi_try
                            if phi_y > best["phi"]:
                                best = {"phi": phi_y, "step": it, "state": [t.clone() for t in bend + keep]}
            log.append({"step": it, "phi_target": round(phi_y, 3), "phi_parents": [round(v, 3) for v in phi[1:].tolist()],
                        "pruning": action})
            print(f"step {it:5d}   referee {phi_y:+.2f}   parents " + " ".join(f"{v:+.1f}" for v in phi[1:].tolist())
                  + f"   pruning: {action}   kept {int(kept().sum())}/{sum(sizes)}", flush=True)

        if it % a.save_every == 0:
            save(f"steps/{it:05d}", kept())

    # ---------------- The child: the best state the referee has seen
    with torch.no_grad():
        last = referee.phi(views(kept()), a.target)
        if best["phi"] > last:
            for t, v in zip(bend + keep, best["state"]):
                t.copy_(v)
        on = kept()
        save("child", on)
        for i, p in enumerate(P):
            save_svg(out / f"parent{i}.svg", p, width)
        frames = [Image.open(f) for f in sorted((out / "steps").glob("*.png"))] + [Image.open(out / "child.png")] * 10
        frames[0].save(out / "progress.gif", save_all=True, append_images=frames[1:], duration=100, loop=0)
        json.dump({"parents": a.parents, "names": a.names, "target": a.target, "steps": T, "seed": a.seed,
                   "seconds": round(time.time() - t0), "returned_step": best["step"] if best["phi"] > last else T,
                   "kept": [torch.nonzero(k > 0).flatten().tolist() for k in keep], "referee": log},
                  open(out / "result.json", "w"), indent=1)
    print(f"done in {time.time() - t0:.0f} s: {out / 'child.svg'}")


if __name__ == "__main__":
    main()
