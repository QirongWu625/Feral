"""Experiment: a grid of pixel creatures that keep changing, still one SVG file with no script.

Here the filtered element is not a plain rectangle. It is painted, with ordinary SVG rects and gradients, as
data for the filter:
  R, G  a displacement map that sends every point of a 12-unit block to that block's sample point, and the
        right half of each 8 x 8 sprite to the sample points of the left half (mirror symmetry),
  B     a trained 8 x 4 template: how readily each sprite pixel switches on (0 in the gutters between cells).
The filter: two drifting noise layers -> small trained mix -> feDisplacementMap by the painted map (this
pixelates and mirrors) -> add the template -> trained threshold curve -> tint with a smooth colour field.

The training target is a procedural sprite sheet generated in this file; no third-party image is involved.

    python -m feral.creatures --out creatures.svg
"""
import argparse
import math
import pathlib
import re
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

from .network import FilterNet, TILE, MARGIN, X0, Y0
from .export import NS, num, turbulence_tag, matrix_values, table_tag, parse_layer, parse_matrix, parse_k, parse_table

CELL = 128      # one creature per CELL x CELL units: a 4 x 4 grid in the picture
PIX = 12        # side of one sprite pixel, units
NPX = 8         # sprite pixels per side
OFF = 16        # gutter between the cell edge and the sprite
DISP = 200.0    # scale of the displacement map
BLUR = 2.0      # small blur that hides the 8-bit steps of the displacement map
BG = (0.07, 0.08, 0.11)
LAYERS = [dict(k=11, oct=2, seed=6, A=(150, 120), T=(263, 347)), dict(k=2.5, oct=2, seed=17, A=(160, 140), T=(283, 367))]


def sprite_sheet(rng, n=4, px=6):
    """The training target: an n x n sheet of mirror-symmetric blobs with eyes on a dark ground.
    px: image pixels per sprite pixel. Returns (H, W, 3) floats in 0..1."""
    side = n * CELL * px // PIX
    sheet = np.zeros((side, side, 3), np.float32) + np.array(BG, np.float32)
    yy, xx = np.mgrid[0:8, 0:4]
    prior = 0.62 - 0.07 * np.abs(yy - 3.5) + 0.09 * xx
    for cy in range(n):
        for cx in range(n):
            if rng.random() < 0.15:
                continue
            h = (rng.random((8, 4)) < prior).astype(int)
            for _ in range(2):  # two rounds of a cellular automaton make the random half-sprite blobby
                p = np.pad(h, 1)
                nb = sum(p[1 + dy:9 + dy, 1 + dx:5 + dx] for dy in (-1, 0, 1) for dx in (-1, 0, 1)) - h
                nb[:, 3] += p[1:9, 4]  # the mirror neighbour
                h = np.where(nb >= 4, 1, np.where(nb <= 1, 0, h))
            full = np.concatenate([h, h[:, ::-1]], 1)
            hue, sat, val = rng.random(), 0.55 + 0.35 * rng.random(), 0.75 + 0.25 * rng.random()
            i = int(hue * 6)
            f = hue * 6 - i
            p_, q_, t_ = val * (1 - sat), val * (1 - f * sat), val * (1 - (1 - f) * sat)
            col = np.array([(val, t_, p_), (q_, val, p_), (p_, val, t_), (p_, q_, val), (t_, p_, val), (val, p_, q_)][i % 6], np.float32)
            img = full[..., None] * col
            ey, ex = rng.integers(2, 4), rng.integers(1, 3)
            if full[ey, ex]:
                img[ey, ex] = img[ey, 7 - ex] = np.array([0.97, 0.97, 0.95], np.float32) if rng.random() < 0.5 else col * 0.25
            for j in range(8):
                for i2 in range(8):
                    if full[j, i2]:
                        y0 = (cy * CELL + OFF + j * PIX) * px // PIX
                        x0 = (cx * CELL + OFF + i2 * PIX) * px // PIX
                        sheet[y0:y0 + px, x0:x0 + px] = img[j, i2]
    return sheet


class CreatureNet(FilterNet):
    disp_mode = "nearest"

    def __init__(self, seed=0, layers=None):
        super().__init__()
        g = torch.Generator().manual_seed(seed)

        def rn(*shape):
            return torch.randn(*shape, generator=g)

        def matrix4(gain):
            M = rn(3, 4) * 0.4 * gain + torch.eye(3, 4) * gain
            return nn.Parameter(M), nn.Parameter(0.5 - M.sum(1) * 0.5)

        P = nn.ParameterDict()
        P["a1_M"], P["a1_b"] = matrix4(3.0)   # noise layer 1 -> pattern
        P["a2_M"], P["a2_b"] = matrix4(2.5)   # noise layer 2 -> pattern
        P["c_M"], P["c_b"] = matrix4(2.5)     # noise layer 2 -> colour field
        P["f_k"] = nn.Parameter(torch.tensor([0.0, 0.7, 0.5, -0.1]))
        P["f_M"] = nn.Parameter(torch.eye(3) * 1.3 + rn(3, 3) * 0.2)
        P["f_b"] = nn.Parameter(0.5 - P["f_M"].data.sum(1) * 0.5)
        P["z_k"] = nn.Parameter(torch.tensor([1.6, 0.0, 0.3, -0.15]))
        P["z_M"] = nn.Parameter(torch.tensor([[2.0, 0, 0], [2.0, 0, 0], [2.0, 0, 0]]) + rn(3, 3) * 0.1)
        P["z_b"] = nn.Parameter(0.5 - P["z_M"].data.sum(1) * 0.5)
        P["t_v"] = nn.Parameter(torch.tensor([0, 0, 0, 0.05, 0.5, 0.95, 1, 1, 1.0])[None].repeat(3, 1))
        P["o_k"] = nn.Parameter(torch.tensor([1.2, 0.2, 0.0, 0.0]))
        P["o_M"] = nn.Parameter(torch.eye(3) * 1.0 + rn(3, 3) * 0.1)
        P["o_b"] = nn.Parameter(torch.tensor(BG))
        yy, xx = torch.meshgrid(torch.arange(8.0), torch.arange(4.0), indexing="ij")
        P["B"] = nn.Parameter(0.62 - 0.035 * (yy - 3.5).abs() + 0.04 * xx)
        self.P = P
        self.layers = layers or LAYERS

    def n_prims(self):
        return 15

    def source(self, n, scale, device):
        """The painted source graphic on the padded canvas, rasterised at n x n pixels.
        Returns the R and G displacement maps, a mask of sprite pixels, and row / mirrored column indices."""
        u = (torch.arange(n, device=device, dtype=torch.float32) + 0.5) / scale - MARGIN
        inside = (u >= 0) & (u < TILE)
        c = u % CELL
        i = torch.floor((c - OFF) / PIX)
        ok = (i >= 0) & (i < NPX) & inside
        row = i.clamp(0, NPX - 1)
        col = torch.minimum(row, NPX - 1 - row)
        dx = (OFF + col * PIX + PIX / 2) - c
        dy = (OFF + row * PIX + PIX / 2) - c
        R = torch.round(torch.where(ok, 0.5 + dx / DISP, torch.full_like(dx, 0.5)) * 255) / 255
        G = torch.round(torch.where(ok, 0.5 + dy / DISP, torch.full_like(dy, 0.5)) * 255) / 255
        mask = ok[:, None] & ok[None, :]
        neutral = torch.full((n, n), 128 / 255, device=device)
        return (torch.where(mask, R[None, :].expand(n, n), neutral), torch.where(mask, G[:, None].expand(n, n), neutral),
                mask, row.long(), col.long())

    def forward(self, L, scale=0.5):
        """L: the two noise layers, (B, 4, H, W) each, on the padded canvas. scale: pixels per user unit."""
        P = self.P
        B, _, H, W = L[0].shape
        dev = L[0].device

        def matrix(x, n):
            return self.q(torch.einsum("oc,bchw->bohw", P[n + "_M"], x) + P[n + "_b"][None, :, None, None])

        a1, a2, colour = matrix(L[0], "a1"), matrix(L[1], "a2"), matrix(L[1], "c")
        f = matrix(self.arithmetic(a1, a2, P["f_k"]), "f")
        Rm, Gm, mask, row, col = self.source(H, scale, dev)
        ys, xs = torch.meshgrid(torch.arange(H, device=dev, dtype=torch.float32),
                                torch.arange(W, device=dev, dtype=torch.float32), indexing="ij")
        px = xs + DISP * scale * (Rm - 0.5)
        py = ys + DISP * scale * (Gm - 0.5)
        grid = torch.stack([(px + 0.5) * 2 / W - 1, (py + 0.5) * 2 / H - 1], -1)[None].expand(B, -1, -1, -1)
        p = self.q(F.grid_sample(f, grid, mode=self.disp_mode, padding_mode="zeros", align_corners=False))
        p = self.q(self.gaussian(p, BLUR * scale, int(math.ceil(3 * BLUR * scale))))
        tpl = P["B"]
        c = tpl.clamp(0, 1)
        tpl = c + 0.03 * ((tpl - c) - (tpl - c).detach())
        tpl = tpl + (torch.round(tpl * 255) / 255 - tpl).detach()
        tpl = torch.where(mask, tpl[row[:, None].expand(H, W), col[None, :].expand(H, W)], torch.zeros((), device=dev))
        z = matrix(self.arithmetic(p, tpl[None, None].expand(B, 3, -1, -1), P["z_k"]), "z")
        on = self.table(z, P["t_v"])
        return matrix(self.arithmetic(on, colour, P["o_k"]), "o")

    def svg(self, static_t=None, size=512):
        """The network as a standalone SVG. static_t: freeze the animation at this time, in seconds."""
        P = {k: p.detach().cpu() for k, p in self.P.items()}
        side = TILE + 2 * MARGIN
        span = NPX * PIX
        o = [f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" viewBox="{X0} {Y0} {TILE} {TILE}" '
             f'width="{size}" height="{size}" preserveAspectRatio="xMidYMid slice"><defs>']
        # displacement ramps: one gradient per sprite column (R), one repeating gradient for the rows (G)
        for i in range(NPX):
            im = min(i, NPX - 1 - i)
            x0 = OFF + i * PIX
            d0 = (OFF + im * PIX + PIX / 2) - x0
            d1 = d0 - PIX
            o.append(f'<linearGradient id="r{i}" gradientUnits="userSpaceOnUse" x1="{x0}" x2="{x0 + PIX}" y1="0" y2="0">'
                     f'<stop offset="0" stop-color="rgb({255 * (0.5 + d0 / DISP):.2f},0,0)"/>'
                     f'<stop offset="1" stop-color="rgb({255 * (0.5 + d1 / DISP):.2f},0,0)"/></linearGradient>')
        o.append(f'<linearGradient id="gy" gradientUnits="userSpaceOnUse" x1="0" x2="0" y1="{OFF}" y2="{OFF + PIX}" spreadMethod="repeat">'
                 f'<stop offset="0" stop-color="rgb(0,{255 * (0.5 + PIX / 2 / DISP):.2f},0)"/>'
                 f'<stop offset="1" stop-color="rgb(0,{255 * (0.5 - PIX / 2 / DISP):.2f},0)"/></linearGradient>')
        pat = f'patternUnits="userSpaceOnUse" x="{X0}" y="{Y0}" width="{CELL}" height="{CELL}"'
        o.append(f'<pattern id="px" {pat}><rect width="{CELL}" height="{CELL}" fill="rgb(128,0,0)"/>'
                 + "".join(f'<rect x="{OFF + i * PIX}" y="{OFF}" width="{PIX}" height="{span}" fill="url(#r{i})"/>' for i in range(NPX))
                 + '</pattern>')
        o.append(f'<pattern id="py" {pat}><rect width="{CELL}" height="{CELL}" fill="rgb(0,128,0)"/>'
                 f'<rect x="{OFF}" y="{OFF}" width="{span}" height="{span}" fill="url(#gy)"/></pattern>')
        tpl = (P["B"].clamp(0, 1) * 255).round()
        o.append(f'<pattern id="pb" {pat}><rect width="{CELL}" height="{CELL}" fill="#000"/>'
                 + "".join(f'<rect x="{OFF + i * PIX}" y="{OFF + j * PIX}" width="{PIX}" height="{PIX}" '
                           f'fill="rgb(0,0,{int(tpl[j, min(i, NPX - 1 - i)])})"/>' for j in range(NPX) for i in range(NPX))
                 + '</pattern>')
        o.append(f'<filter id="f" filterUnits="userSpaceOnUse" x="{X0 - MARGIN}" y="{Y0 - MARGIN}" width="{side}" height="{side}" '
                 f'color-interpolation-filters="sRGB">')
        freqs = self.freqs(static_t) if static_t is not None else None
        for i, layer in enumerate(self.layers):
            o.append(turbulence_tag(layer, freqs[i] if freqs else None, result=f"n{i}"))

        def matrix(n):
            return matrix_values(P[n + "_M"], P[n + "_b"])

        def arith(n, a, b, result):
            k = P[n + "_k"]
            return (f'<feComposite operator="arithmetic" in="{a}" in2="{b}" k1="{num(k[0])}" k2="{num(k[1])}" '
                    f'k3="{num(k[2])}" k4="{num(k[3])}" result="{result}"/>')

        o += [f'<feColorMatrix in="n0" values="{matrix("a1")}" result="a1"/>',
              f'<feColorMatrix in="n1" values="{matrix("a2")}" result="a2"/>',
              f'<feColorMatrix in="n1" values="{matrix("c")}" result="col"/>',
              arith("f", "a1", "a2", "fa"),
              f'<feColorMatrix in="fa" values="{matrix("f")}" result="f"/>',
              f'<feDisplacementMap in="f" in2="SourceGraphic" scale="{DISP:g}" xChannelSelector="R" yChannelSelector="G"/>',
              f'<feGaussianBlur stdDeviation="{BLUR:g}" result="p"/>',
              '<feColorMatrix in="SourceGraphic" values="0 0 1 0 0 0 0 1 0 0 0 0 1 0 0 0 0 0 0 1" result="bm"/>',
              arith("z", "p", "bm", "za"),
              f'<feColorMatrix in="za" values="{matrix("z")}" result="z"/>',
              table_tag(P["t_v"].clamp(0, 1), "z", "zt"),
              arith("o", "zt", "col", "oa"),
              f'<feColorMatrix in="oa" values="{matrix("o")}"/>']
        r = f'x="{X0}" y="{Y0}" width="{TILE}" height="{TILE}"'
        o.append(f'</filter></defs><g filter="url(#f)"><rect {r} fill="url(#px)"/>'
                 f'<rect {r} fill="url(#py)" style="mix-blend-mode:screen"/>'
                 f'<rect {r} fill="url(#pb)" style="mix-blend-mode:screen"/></g></svg>')
        return "".join(o)

    @classmethod
    def from_svg_root(cls, root):
        """Rebuild the network from a parsed creature SVG (use feral.export.from_svg)."""
        flt = root.find(f".//{NS}filter")
        by_result = {el.get("result"): el for el in flt}
        net = cls(layers=[parse_layer(el) for el in flt.findall(NS + "feTurbulence")])
        P = net.P
        for name, result, cols in (("a1", "a1", 4), ("a2", "a2", 4), ("c", "col", 4), ("f", "f", 3), ("z", "z", 3)):
            P[name + "_M"].data, P[name + "_b"].data = parse_matrix(by_result[result], cols)
        P["o_M"].data, P["o_b"].data = parse_matrix(list(flt)[-1], 3)
        for name, result in (("f", "fa"), ("z", "za"), ("o", "oa")):
            P[name + "_k"].data = parse_k(by_result[result])
        P["t_v"].data = parse_table(by_result["zt"])
        cells = [r for p in root.iter(NS + "pattern") if p.get("id") == "pb" for r in list(p)[1:]]
        blue = torch.tensor([float(re.findall(r"\d+", r.get("fill"))[2]) for r in cells]).view(NPX, NPX) / 255
        P["B"].data = blue[:, :NPX // 2].clone()
        return net


def fit(steps=900, device="cuda", weights_dir=None, preview=None, log=print):
    """Train against freshly generated sprite sheets. Returns the network on the CPU."""
    from .loss import TextureLoss
    from .train import noise_inputs, inner, SCALE
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    bank = torch.tensor(np.stack([sprite_sheet(rng) for _ in range(48)])).permute(0, 3, 1, 2).to(device)
    loss_fn = TextureLoss(device, bank, (1.0, 2.0, 4.0), weights_dir)
    net = CreatureNet().to(device)
    net.disp_mode = "bilinear"   # differentiable sampling while training
    canvases = [net.canvas(i, SCALE, device) for i in range(2)]
    opt = torch.optim.Adam(net.parameters(), lr=0.01)
    t0 = time.time()
    for it in range(steps):
        for group in opt.param_groups:
            group["lr"] = 0.01 * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * it / steps)))
        out = inner(net(noise_inputs(canvases, 4), SCALE))
        loss, parts = loss_fn(out)
        penalty = sum(F.relu(0.6 - p.sum()) ** 2 for k, p in net.P.items() if k.endswith("_k")) * 20
        opt.zero_grad()
        (loss + penalty).backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
        opt.step()
        if it % 100 == 0 or it == steps - 1:
            log(f"step {it:5d}  loss {float(loss.detach()):.4f}  { {k: round(v, 3) for k, v in parts.items()} }  {time.time() - t0:.0f}s")
            if preview:
                row = torch.cat(list(out.detach()), 2).permute(1, 2, 0).clamp(0, 1).cpu().numpy()
                Image.fromarray((row * 255).round().astype(np.uint8)).save(preview)
    net = net.cpu()
    net.disp_mode = "nearest"
    return net


def main():
    ap = argparse.ArgumentParser(description="Train the pixel-creature SVG.")
    ap.add_argument("--out", required=True, help="SVG file to write")
    ap.add_argument("--steps", type=int, default=900)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--weights-dir", help="where the VGG-19 weights are kept (default: the torch hub cache)")
    a = ap.parse_args()
    out = pathlib.Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    net = fit(a.steps, a.device, a.weights_dir, preview=out.with_suffix(".preview.png"))
    svg = net.svg()
    out.write_text(svg, encoding="utf8")
    print(f"wrote {out}: {len(svg.encode('utf8'))} bytes, {net.n_params()} parameters, {net.n_prims()} filter primitives")


if __name__ == "__main__":
    main()
