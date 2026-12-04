<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/title-dark.png">
    <img src="assets/title-light.png" alt="Crossover Sketching" width="620">
  </picture>
</p>

<h3 align="center">Creating Child Sketches from the Strokes of Their Parents</h3>

<p align="center">
  <a href="https://thecoder1012.github.io/"><b>Arkaprabha Basu</b></a><sup>1,2</sup>&nbsp;&nbsp;&nbsp;
  <a href="https://chaitron.github.io/"><b>Chaitat Utintu</b></a><sup>1,3</sup>&nbsp;&nbsp;&nbsp;
  <a href="https://www.surrey.ac.uk/people/yi-zhe-song"><b>Yi-Zhe Song</b></a><sup>1</sup>
  <br>
  <sup>1</sup>SketchX, CVSSP, University of Surrey&nbsp;&nbsp;&nbsp;
  <sup>2</sup>CoSTAR National Lab&nbsp;&nbsp;&nbsp;
  <sup>3</sup>UKRI AI: CDT in AI for Digital Media Inclusion
</p>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/logos-dark.png">
    <img src="assets/logos-light.png" alt="SketchX, CoSTAR National Lab and UKRI AI CDT in AI for Digital Media Inclusion" width="520">
  </picture>
</p>

<p align="center">
  <a href="https://thecoder1012.github.io/crossover_sketch/"><img src="https://img.shields.io/badge/Project-Page-2AA697?style=for-the-badge&logo=githubpages&logoColor=white" alt="Project page"></a>
  <!-- arXiv: replace ARXIV_ID (twice), then uncomment.
  <a href="https://arxiv.org/abs/ARXIV_ID"><img src="https://img.shields.io/badge/arXiv-ARXIV_ID-B31B1B?style=for-the-badge&logo=arxiv&logoColor=white" alt="arXiv"></a>
  -->
  <img src="https://img.shields.io/badge/Python-3.10%2B-5A8BDA?style=for-the-badge&logo=python&logoColor=white" alt="Python 3.10+">
  <img src="https://img.shields.io/badge/PyTorch-2.1%2B-E2675B?style=for-the-badge&logo=pytorch&logoColor=white" alt="PyTorch 2.1+">
  <img src="https://img.shields.io/badge/Hugging%20Face-Models-E59F39?style=for-the-badge&logo=huggingface&logoColor=white" alt="Models from Hugging Face">
</p>
<p align="center">
  <a href="https://github.com/Thecoder1012/crossover_sketch/stargazers"><img src="https://img.shields.io/github/stars/Thecoder1012/crossover_sketch?style=social" alt="GitHub stars"></a>
  <br>
  <sub>If you find Crossover Sketching useful (or it simply made you smile), a ⭐ would make our day!</sub>
</p>

<p align="center">
  <img src="assets/deer.gif" width="820" alt="A fish and a dog give their strokes to a deer">
</p>

<p align="center"><i>A fish and a dog give their strokes to a deer.</i></p>

## 🧬 What it does

Give it two to five parent sketches and a target word. Crossover Sketching builds a **child** from **copies of the
parents' strokes** alone, each bent slightly. No new stroke is drawn, and the parents never change.

The colours trace every stroke of the child back to the parent it came from. Strokes the child does not use stay grey.

## 📰 News

- **Dec 2026** &nbsp; Code released.
<!-- - **MMM YYYY** &nbsp; Paper on [arXiv](https://arxiv.org/abs/ARXIV_ID). -->

## ⚙️ Installation

Python 3.10 or newer:

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

The three models download from Hugging Face on the first run: Stable Diffusion 1.5, CLIP ViT-B/32 and the referee,
Qwen3-VL-32B-Instruct (over 60 GB of weights in bf16). We ran everything on one NVIDIA H200 (141 GB).

## 🚀 Quick start

**Two parents.** A fish and a dog become a deer:

```bash
python crossover.py \
  --parents examples/deer/fish.svg examples/deer/dog.svg \
  --names "a fish" "a dog" \
  --target "a deer, side view" --out out/deer
```

**Five parents.** A chair, a car, a bicycle, a cat and a dog become an octopus:

```bash
python crossover.py \
  --parents examples/octopus/chair.svg examples/octopus/car.svg examples/octopus/bicycle.svg \
            examples/octopus/cat.svg examples/octopus/dog.svg \
  --names "a chair" "a car" "a bicycle" "a cat" "a dog" \
  --target "an octopus, side view" --steps 5000 --out out/octopus
```

<p align="center">
  <img src="assets/octopus.gif" width="820" alt="A chair, a car, a bicycle, a cat and a dog give their strokes to an octopus">
</p>

⏱️ A 2,000-step child takes about five minutes on one H200; a 5,000-step child takes about twelve.

## ✏️ Your own sketches

Any SVG works as a parent. Every path segment becomes one stroke on a 512 × 512 canvas, scaled from the `viewBox`,
and the stroke width is read from the file. Give one `--names` entry per parent and any `--target` you like.

## 🎛️ Options

| Option | Meaning |
|---|---|
| `--parents` | two to five parent sketches (SVG) |
| `--names` | what each parent shows, one per parent |
| `--target` | what the child should show |
| `--steps` | optimisation steps: 2,000 as in the paper's tables, 5,000 for the best results |
| `--save_every` | save the child every this many steps (default 100) |
| `--seed` | random seed (default 0) |
| `--out` | output folder |
| `--referee` | the referee model, a Hugging Face name or a local folder (default `Qwen/Qwen3-VL-32B-Instruct`, as in the paper) |

## 📂 Outputs

Everything is saved in the `--out` folder:

| File | Content |
|---|---|
| `steps/00000.png`, `steps/00100.png`, ... | the child as it forms, every `--save_every` steps, coloured by parent |
| `steps/00000.svg`, ... | the same child as SVG, in black |
| `progress.gif` | all saved steps as an animation |
| `child.svg`, `child.png` | the final child: the best state the referee has seen |
| `parent0.svg`, `parent1.svg`, ... | the parents as loaded |
| `result.json` | the kept strokes of each parent, and the referee's scores and removals at every check |

## 🗂️ Code

| File | Content |
|---|---|
| `crossover.py` | the method and the command line |
| `sketch.py` | SVG reading and writing, the differentiable stroke renderer, the keep gate and the overlap term |
| `models.py` | score distillation (Stable Diffusion 1.5), CLIP similarity and the Qwen3-VL referee |
| `examples/` | the parents of the deer and the octopus, from ControlSketch |

<!-- Citation: replace ARXIV_ID, then uncomment.
## 📖 Citation

```bibtex
@article{basu2026crossover,
  title   = {Crossover Sketching: Creating Child Sketches from the Strokes of Their Parents},
  author  = {Basu, Arkaprabha and Utintu, Chaitat and Song, Yi-Zhe},
  journal = {arXiv preprint arXiv:ARXIV_ID},
  year    = {2026}
}
```
-->

## 🙏 Acknowledgements

This work is supported by the Arts and Humanities Research Council (AHRC) through the CoSTAR National Lab.
