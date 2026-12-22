"""Train a texture from one exemplar image and write it as an SVG file.

    python -m feral.train --exemplar photo.jpg --out mytexture.svg
    python -m feral.train --preset marble --out marble.svg      # after scripts/fetch_exemplars.py

Next to the SVG it writes mytexture.preview.png: four outputs of the simulation above four crops of the
exemplar. A CUDA GPU is used when there is one; the CPU works but is slow.
"""
import argparse
import math
import pathlib
import time

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from .network import Net, TILE, MARGIN
from .presets import PRESETS, DEFAULT_LAYERS, layers as make_layers

SCALE = 0.5                     # training pixels per user unit: the 512-unit picture is trained at 256 px
PX = int(TILE * SCALE)
PAD = int(MARGIN * SCALE)
ROOT = pathlib.Path(__file__).resolve().parent.parent


def load_exemplar(path, device, width=560, box=(0, 0, 1, 1), soften=0.0, prep=None):
    """Read the exemplar as a (3, H, W) tensor in 0..1: crop to box, resize to `width` pixels across."""
    im = Image.open(path).convert("RGB")
    w, h = im.size
    x0, y0, x1, y1 = box
    im = im.crop((int(x0 * w), int(y0 * h), int(x1 * w), int(y1 * h)))
    width = max(width, PX)
    im = im.resize((width, max(PX, int(round(im.size[1] * width / im.size[0])))), Image.LANCZOS)
    t = torch.tensor(np.asarray(im)).permute(2, 0, 1).float().div(255).to(device)
    if soften:
        r = int(3 * soften) + 1
        x = torch.arange(-r, r + 1, device=device).float()
        k = torch.exp(-x * x / (2 * soften * soften))
        k = k / k.sum()
        t = F.conv2d(F.pad(t[None], (r, r, 0, 0), mode="reflect"), k.view(1, 1, 1, -1).repeat(3, 1, 1, 1), groups=3)
        t = F.conv2d(F.pad(t, (0, 0, r, r), mode="reflect"), k.view(1, 1, -1, 1).repeat(3, 1, 1, 1), groups=3)[0]
    if prep == "ink":
        # aged silk -> ink on off-white paper: stretch grey levels between the 2nd and 88th percentile
        g = (t * torch.tensor([0.299, 0.587, 0.114], device=device)[:, None, None]).sum(0)
        lo, hi = torch.quantile(g.flatten()[::7], 0.02), torch.quantile(g.flatten()[::7], 0.88)
        g = ((g - lo) / (hi - lo)).clamp(0, 1) ** 1.15
        t = g[None] * torch.tensor([0.90, 0.885, 0.84], device=device)[:, None, None] + 0.05
    return t


def crops(ex, n, flips):
    """n random PX x PX crops of the exemplar, randomly mirrored as `flips` allows."""
    _, H, W = ex.shape
    out = []
    for _ in range(n):
        y = np.random.randint(0, H - PX + 1)
        x = np.random.randint(0, W - PX + 1)
        c = ex[:, y:y + PX, x:x + PX]
        if "h" in flips and np.random.rand() < 0.5:
            c = c.flip(2)
        if "v" in flips and np.random.rand() < 0.5:
            c = c.flip(1)
        if "r" in flips and np.random.rand() < 0.5:
            c = c.transpose(1, 2)
        out.append(c)
    return torch.stack(out)


def palette(ex, tn):
    """tn colours of the exemplar from dark to light: mean colour of each brightness band."""
    px = ex.reshape(3, -1)
    lum = (px * torch.tensor([0.299, 0.587, 0.114], device=ex.device)[:, None]).sum(0)
    order = lum.argsort()
    n = order.numel() - 1
    edges = torch.linspace(0, 1, tn + 1)
    bands = [px[:, order[int(a * n):max(int(b * n), int(a * n) + 1)]].mean(1) for a, b in zip(edges[:-1], edges[1:])]
    return torch.stack(bands, 1).cpu()


def noise_inputs(canvases, batch, nudge=False):
    """A random moment of the animation for every batch item: each layer is a random crop of its canvas.
    nudge=True also returns the next moment: every layer moved by up to one pixel, each its own way."""
    n = PX + 2 * PAD
    out, moved = [], []
    for t in canvases:
        N = t.shape[-1]
        ar = torch.arange(n, device=t.device)[None]
        ox = torch.randint(1, N - n - 1, (batch, 1), device=t.device)
        oy = torch.randint(1, N - n - 1, (batch, 1), device=t.device)
        out.append(t[:, (ar + oy)[:, :, None], (ar + ox)[:, None, :]].permute(1, 0, 2, 3))
        if nudge:
            ox = ox + torch.randint(-1, 2, (batch, 1), device=t.device)
            oy = oy + torch.randint(-1, 2, (batch, 1), device=t.device)
            moved.append(t[:, (ar + oy)[:, :, None], (ar + ox)[:, None, :]].permute(1, 0, 2, 3))
    return (out, moved) if nudge else out


def inner(x):
    """Cut the padding off, leaving the picture."""
    return x[:, :, PAD:PAD + PX, PAD:PAD + PX]


def fit(ex, layers, steps=1000, tries=3, try_steps=200, seed=0, lr=0.02, batch=4, bank=48, flips="hvr",
        tn=9, ridge=False, calm=1.0, loss_weights=(1.0, 1.0, 3.0), init=None, device="cuda", weights_dir=None,
        on_preview=None, log=print):
    """Optimise a Net so that its output has the texture statistics of the exemplar `ex`.

    tries: this many random initialisations are each trained for try_steps; the best one continues.
    calm: weight of the anti-flicker term. Returns (net on the CPU, smoothed final loss)."""
    from .loss import TextureLoss
    torch.manual_seed(seed)
    np.random.seed(seed)
    pal = palette(ex, tn)

    def make(s):
        return Net(layers, tn=tn, seed=s, palette=pal, ridge=ridge).to(device)

    net = make(seed)
    canvases = [net.canvas(i, SCALE, device) for i in range(len(layers))]
    texture_loss = TextureLoss(device, crops(ex, bank, flips), loss_weights, weights_dir)
    t0 = time.time()

    def step(net, opt):
        a, a_next = noise_inputs(canvases, batch, nudge=True)
        out = inner(net(a, SCALE))
        loss, parts = texture_loss(out)
        if calm > 0:
            # anti-flicker: the picture must change little when every layer moves a little
            flicker = (out - inner(net(a_next, SCALE))).abs().mean()
            loss = loss + calm * flicker
            parts["t"] = float(flicker.detach())
        # keep the alpha of every arithmetic composite (k1 + k2 + k3 + k4) well above zero
        penalty = sum(F.relu(0.6 - p.sum()) ** 2 for k, p in net.P.items() if k.endswith("_k")) * 20
        opt.zero_grad()
        (loss + penalty).backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
        opt.step()
        return float(loss.detach()), parts

    if init is not None:
        net = init.to(device)
    elif tries > 1:
        best = None
        for i in range(tries):
            cand = make(seed * 100 + i)
            opt = torch.optim.Adam(cand.parameters(), lr=lr)
            losses = [step(cand, opt)[0] for _ in range(try_steps)]
            score = float(np.mean(losses[-40:]))
            log(f"try {i}: score {score:.4f}  {time.time() - t0:.0f}s")
            if best is None or score < best[0]:
                best = (score, cand)
        net = best[1]
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    ema = None
    for it in range(steps):
        for group in opt.param_groups:
            group["lr"] = lr * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * it / steps)))
        loss, parts = step(net, opt)
        ema = loss if ema is None else 0.98 * ema + 0.02 * loss
        if it % 100 == 0 or it == steps - 1:
            log(f"step {it:5d}  loss {loss:.4f}  smoothed {ema:.4f}  { {k: round(v, 3) for k, v in parts.items()} }  {time.time() - t0:.0f}s")
        if on_preview and (it % 500 == 0 or it == steps - 1):
            on_preview(net, canvases)
    return net.cpu(), ema


def save_preview(path, net, canvases, ex, flips):
    """Top row: four simulated outputs. Bottom row: four exemplar crops."""
    was = net.train_q
    net.train_q = False
    with torch.no_grad():
        out = inner(net(noise_inputs(canvases, 4), SCALE))
    net.train_q = was
    c = crops(ex, 4, flips)
    g = torch.cat([torch.cat(list(out), 2), torch.cat(list(c), 2)], 1).clamp(0, 1)
    Image.fromarray((g.permute(1, 2, 0).cpu().numpy() * 255).round().astype(np.uint8)).save(path)


def main():
    ap = argparse.ArgumentParser(description="Train an animated SVG texture from one exemplar image.")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--exemplar", help="path of the image to imitate")
    src.add_argument("--preset", choices=sorted(PRESETS), help="one of the shipped textures; needs exemplars/NAME.jpg")
    ap.add_argument("--out", required=True, help="SVG file to write")
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--tries", type=int, default=3, help="random starts to compare before the main run")
    ap.add_argument("--try-steps", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--width", type=int, help="resize the exemplar to this width in pixels; smaller = coarser detail (default 560)")
    ap.add_argument("--flips", help="symmetries allowed for exemplar crops: any of h, v, r (default hvr)")
    ap.add_argument("--speed", type=float, default=1.0, help="how fast the noise layers drift (with --exemplar)")
    ap.add_argument("--ridge", action="store_true", help="start from a veined look")
    ap.add_argument("--calm", type=float, help="weight of the anti-flicker term (default 1)")
    ap.add_argument("--init", help="continue from an SVG file written earlier")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--weights-dir", help="where the VGG-19 weights are kept (default: the torch hub cache)")
    a = ap.parse_args()

    if a.preset:
        cfg = dict(PRESETS[a.preset])
        path = ROOT / "exemplars" / f"{a.preset}.jpg"
        if not path.exists():
            ap.error(f"{path} is missing; run: python scripts/fetch_exemplars.py {a.preset}")
    else:
        cfg = dict(layers=make_layers(*DEFAULT_LAYERS, speed=a.speed))
        path = pathlib.Path(a.exemplar)
    for key in ("width", "flips", "calm"):
        if getattr(a, key) is not None:
            cfg[key] = getattr(a, key)
    if a.ridge:
        cfg["ridge"] = True
    flips = cfg.get("flips", "hvr")
    ex = load_exemplar(path, a.device, cfg.get("width", 560), cfg.get("box", (0, 0, 1, 1)), cfg.get("soften", 0.0), cfg.get("prep"))
    init = None
    if a.init:
        from .export import load
        init = load(a.init)
    out = pathlib.Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    preview = out.with_suffix(".preview.png")
    net, loss = fit(ex, cfg["layers"], steps=a.steps, tries=a.tries, try_steps=a.try_steps, seed=a.seed, flips=flips,
                    tn=cfg.get("tn", 9), ridge=cfg.get("ridge", False), calm=cfg.get("calm", 1.0), init=init,
                    device=a.device, weights_dir=a.weights_dir,
                    on_preview=lambda n, c: save_preview(preview, n, c, ex, flips))
    svg = net.svg()
    out.write_text(svg, encoding="utf8")
    print(f"wrote {out}: {len(svg.encode('utf8'))} bytes, {net.n_params()} parameters, {net.n_prims()} filter primitives; "
          f"final loss {loss:.4f}; preview in {preview}")


if __name__ == "__main__":
    main()
