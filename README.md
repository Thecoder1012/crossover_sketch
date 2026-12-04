# Crossover Sketching: Creating Child Sketches from the Strokes of Their Parents

[Arkaprabha Basu](https://thecoder1012.github.io/)<sup>1,2</sup>,
[Chaitat Utintu](https://chaitron.github.io/)<sup>1,3</sup>,
[Yi-Zhe Song](https://www.surrey.ac.uk/people/yi-zhe-song)<sup>1</sup>

<sup>1</sup>SketchX, CVSSP, University of Surrey &nbsp; <sup>2</sup>CoSTAR National Lab &nbsp; <sup>3</sup>UKRI AI: CDT in AI for Digital Media Inclusion

**[Project page](https://thecoder1012.github.io/crossover_sketch/)**
<!-- arXiv: replace ARXIV_ID, then uncomment.
&nbsp;|&nbsp; **[arXiv](https://arxiv.org/abs/ARXIV_ID)**
-->

<p align="center"><img src="assets/deer.gif" width="760" alt="A fish and a dog give their strokes to a deer"></p>

Given two to five parent sketches and a target word, Crossover Sketching builds a child using only copies of the
parents' strokes, each bent slightly. No stroke is drawn and the parents never change. Colours trace every stroke of
the child back to its parent; strokes the child does not use are grey.

## Installation

```
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

The three models download from Hugging Face on the first run: Stable Diffusion 1.5, CLIP ViT-B/32 and
Qwen3-VL-32B-Instruct (the referee, over 60 GB of weights in bf16). We ran every experiment on one NVIDIA H200 (141 GB).

## Usage

Two parents:

```
python crossover.py --parents examples/deer/fish.svg examples/deer/dog.svg \
                    --names "a fish" "a dog" --target "a deer, side view" --out out/deer
```

Five parents:

```
python crossover.py --parents examples/octopus/chair.svg examples/octopus/car.svg examples/octopus/bicycle.svg \
                             examples/octopus/cat.svg examples/octopus/dog.svg \
                    --names "a chair" "a car" "a bicycle" "a cat" "a dog" \
                    --target "an octopus, side view" --steps 5000 --out out/octopus
```

| Option | Meaning |
|---|---|
| `--parents` | two to five parent sketches (SVG) |
| `--names` | what each parent shows, one per parent |
| `--target` | what the child should show |
| `--steps` | optimisation steps: 2,000 as in the paper's tables, 5,000 for the best results |
| `--save_every` | save the child every this many steps (default 100) |
| `--seed` | random seed (default 0) |
| `--out` | output folder |
| `--referee` | the referee model (default `Qwen/Qwen3-VL-32B-Instruct`, as in the paper) |

A 2,000-step child takes about five minutes on one H200, and a 5,000-step child about twelve.

**Input sketches.** Any SVG: every path segment becomes one cubic stroke on a 512 × 512 canvas, scaled from the
`viewBox`. The stroke width is read from the file.

**Output** (in `--out`):

| File | Content |
|---|---|
| `steps/00000.png`, `steps/00100.png`, ... | the child as it forms, every `--save_every` steps, coloured by parent |
| `steps/00000.svg`, ... | the same child as SVG, in black |
| `progress.gif` | all saved steps as an animation |
| `child.svg`, `child.png` | the final child: the best state the referee has seen |
| `parent0.svg`, `parent1.svg`, ... | the parents as loaded |
| `result.json` | kept strokes of each parent, and the referee's scores and removals at every check |

## Method

All of the method is in `crossover.py`, in the order of the paper.

**Stroke donation.** Every parent stroke is copied into the child. Each copy has a keep score ℓ, which sets its
opacity, and a bend Δ of its four control points; only these are optimised, with Adam. Score distillation from
Stable Diffusion 1.5 pulls the child towards the target word; small penalties keep bends small, discourage
overlapping parents and, in the second half of the run, unused copies.

**Parent necessity.** In CLIP, the whole child must look more like the target than each parent's share of it, by a
margin μ. A floor keeps at least *m* strokes from every parent.

**Referee-guided optimisation.** Every *K* steps, Qwen3-VL referees the child:
- *Verified pruning*: the *k* weakest kept copies are removed only if the referee still sees the target without them
  (its log-odds drop by at most η); otherwise their keep scores rise by δ.
- *Contrastive steering*: the gradient of J = φ(target) − α · logsumexp φ(parents) is added to the loss gradient,
  rescaled to its size and weighted by β.

At the end, the child is the best state the referee has seen.

| Setting | Value |
|---|---|
| Steps *T* | 2,000 (5,000 for the best results) |
| Referee checks *K* | every 125 steps; *T*/40 for *T* ≥ 3,000 |
| Verified pruning | from 0.3*T*; *k* = 3, η = 0.25, δ = 1; 2 phrasings × 2 views |
| Contrastive steering | α = 1, β = 1 |
| Floor *m* | 3 strokes per parent (2 for three or more parents) |
| Keep scores ℓ | start at 3, bounded to [−3, 3] |
| Loss weights | λ<sub>n</sub> = 10 (μ = 0.03), overlap 5, keep 0.3, bend 50, canvas 10 |
| Learning rates | bends 0.2, keep scores 0.1 |
| Score distillation | Stable Diffusion 1.5, guidance 100, *t* ∈ [0.05, 0.95] |
| Renders | child 512 px; each parent's share 224 px; referee 512 px (pruning) and 448 px (steering) |

## Files

| File | Content |
|---|---|
| `crossover.py` | the method and the command line |
| `sketch.py` | SVG reading and writing, the differentiable stroke renderer, the keep gate and the overlap term |
| `models.py` | score distillation (Stable Diffusion 1.5), CLIP similarity and the Qwen3-VL referee |
| `examples/` | the parents of the deer and the octopus, from ControlSketch |

<!-- Citation: replace ARXIV_ID, then uncomment.
## Citation

```bibtex
@article{basu2026crossover,
  title   = {Crossover Sketching: Creating Child Sketches from the Strokes of Their Parents},
  author  = {Basu, Arkaprabha and Utintu, Chaitat and Song, Yi-Zhe},
  journal = {arXiv preprint arXiv:ARXIV_ID},
  year    = {2026}
}
```
-->

## Acknowledgements

The score-distillation code is adapted from [Stroke of Surprise](https://stroke-of-surprise.github.io/), which adapts
[calligraph](https://github.com/colormotor/calligraph) by Daniel Berio. This work is supported by the Arts and
Humanities Research Council (AHRC) through the CoSTAR National Lab (AH/Y001060/1).
