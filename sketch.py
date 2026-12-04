"""Strokes: reading and writing SVG sketches, a differentiable renderer, and the keep gate.

A sketch is a tensor of strokes [N, 4, 2]: one cubic Bezier per stroke (4 control points) on a 512 x 512 canvas.
"""
import re
from pathlib import Path
import numpy as np
import torch
from torchvision.transforms.functional import gaussian_blur

S = 512  # canvas size
_BERNSTEIN = {}


def bezier_points(strokes, k):
    """k points along each cubic: [N, 4, 2] -> [N, k, 2]."""
    key = (k, str(strokes.device))
    if key not in _BERNSTEIN:
        t = torch.linspace(0, 1, k, device=strokes.device)
        _BERNSTEIN[key] = torch.stack([(1 - t) ** 3, 3 * (1 - t) ** 2 * t, 3 * (1 - t) * t ** 2, t ** 3], 1)
    return torch.einsum("kc,nci->nki", _BERNSTEIN[key], strokes)


def render(strokes, opacity=None, colors=None, width=2.5, res=384, k=24, aa=0.6):
    """Draw strokes on white, in black or in colors [N, 3]; opacity [N] in [0, 1].
    Returns the image [res, res, 3] and the ink mask [res, res], both in [0, 1] and differentiable."""
    dev, sc = strokes.device, res / S
    q = bezier_points(strokes * sc, k)
    a, ab = q[:, :-1], q[:, 1:] - q[:, :-1]
    ab2 = (ab ** 2).sum(-1).clamp_min(1e-8)
    ys, xs = torch.meshgrid(torch.arange(res, device=dev), torch.arange(res, device=dev), indexing="ij")
    pix = torch.stack([xs, ys], -1).reshape(-1, 2).float() + 0.5
    ap = pix[None, None] - a[:, :, None]
    t = ((ap * ab[:, :, None]).sum(-1) / ab2[..., None]).clamp(0, 1)
    d = ((ap - t[..., None] * ab[:, :, None]) ** 2).sum(-1).min(1).values.clamp_min(1e-10).sqrt()  # distance to each stroke
    cov = torch.sigmoid((width * sc / 2 - d) / aa)                                                    # soft-edged coverage
    if opacity is not None:
        cov = cov * opacity[:, None]
    ink = 1 - torch.exp(torch.log1p(-cov.clamp(max=0.999)).sum(0))                                   # 1 - prod(1 - coverage)
    col = torch.zeros(pix.shape[0], 3, device=dev) if colors is None else (cov.t() @ colors) / (cov.sum(0)[:, None] + 1e-6)
    img = ink[:, None] * col + (1 - ink[:, None])
    return img.reshape(res, res, 3), ink.reshape(res, res)


def _number(s, default):
    m = re.search(r"[0-9.]+", s or "")
    return float(m.group()) if m else default


def load_svg(path, default_width=2.5):
    """Strokes [N, 4, 2] on the 512 canvas (every path segment becomes one cubic stroke) and the stroke width."""
    from svgpathtools import svg2paths2, CubicBezier, QuadraticBezier, Line
    paths, attrs, svg_attr = svg2paths2(str(path))
    vb = svg_attr.get("viewBox") or svg_attr.get("viewbox")
    if vb:
        x0, y0, w, h = [float(v) for v in re.split(r"[ ,]+", vb.strip())]
    else:
        x0 = y0 = 0.0
        w, h = _number(svg_attr.get("width"), S), _number(svg_attr.get("height"), S)
    xy = lambda z: [(z.real - x0) * S / w, (z.imag - y0) * S / h]
    strokes, widths = [], []
    for path, at in zip(paths, attrs):
        for sg in path:
            if isinstance(sg, CubicBezier):
                c = [sg.start, sg.control1, sg.control2, sg.end]
            elif isinstance(sg, QuadraticBezier):
                c = [sg.start, sg.start + 2 / 3 * (sg.control - sg.start), sg.end + 2 / 3 * (sg.control - sg.end), sg.end]
            elif isinstance(sg, Line):
                c = [sg.start, sg.start + (sg.end - sg.start) / 3, sg.start + 2 * (sg.end - sg.start) / 3, sg.end]
            else:
                c = [sg.point(t) for t in (0, 1 / 3, 2 / 3, 1)]
            strokes.append([xy(z) for z in c])
        sw = at.get("stroke-width") or (re.search(r"stroke-width:\s*([0-9.]+)", at.get("style", "")) or [None, None])[1]
        if sw:
            widths.append(_number(sw, default_width) * S / w)
    return torch.tensor(strokes, dtype=torch.float32), float(np.median(widths)) if widths else default_width


def save_svg(path, strokes, width):
    rows = ['<path d="M {:.2f} {:.2f} C {:.2f} {:.2f} {:.2f} {:.2f} {:.2f} {:.2f}" fill="none" stroke="black" '
            'stroke-width="{:.2f}" stroke-linecap="round"/>'.format(*[v for xy in p for v in xy], width) for p in strokes.tolist()]
    Path(path).write_text(f'<svg xmlns="http://www.w3.org/2000/svg" width="{S}" height="{S}" viewBox="0 0 {S} {S}">\n'
                          + "\n".join(rows) + "\n</svg>\n")


def keep_gate(keep, tau, noise):
    """Opacity of each copy, sigma((l + n_t * xi) / tau) with logistic noise xi: drawn as 0 or 1,
    with the gradient of the soft value (straight-through)."""
    u = torch.rand_like(keep).clamp(1e-6, 1 - 1e-6)
    soft = torch.sigmoid((keep + noise * (torch.log(u) - torch.log(1 - u))) / tau)
    return (soft > 0.5).float() + soft - soft.detach()


def overlap(ink_a, ink_b, sigma):
    """How much two parents' copies draw over each other (blurred ink masks, Dice-style overlap)."""
    k = int(4 * sigma) | 1
    a = gaussian_blur(ink_a[None, None], [k, k], [sigma, sigma])
    b = gaussian_blur(ink_b[None, None], [k, k], [sigma, sigma])
    return 2 * (a * b).sum() / (a.sum() + b.sum() + 1e-6)
