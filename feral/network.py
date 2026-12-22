"""Differentiable simulation of the SVG filter graph.

Geometry, in SVG user units: the picture is the TILE x TILE box at (X0, Y0), deliberately far from the
origin. Every noise layer is an feTurbulence whose baseFrequency is animated by about one percent. That far
from the origin, a one percent change of frequency slides the noise smoothly across the picture, by
fractions of a pixel per frame, each layer back and forth along its own path with its own period.

A browser clamps the result of every filter primitive to 0..1 and stores it in 8 bits. The simulation does
the same after every primitive (with a straight-through gradient), otherwise training finds solutions that
only exist in floating point.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .turbulence import turbulence, grid

TILE = 512           # side of the picture, user units
MARGIN = 80          # the filter region extends this far beyond the picture on every side
X0, Y0 = 20000, 14000  # top-left corner of the picture
CANVAS = 1536        # side of the noise canvas that training crops from, user units
SIGMA_MAX = 12.0     # largest blur standard deviation, user units
DISP_MAX = 80.0      # largest displacement scale, user units
OFFSET_MAX = 12.0    # largest feOffset distance, user units
LEAK = 0.03          # share of the gradient let through where a value is clamped


def freq_xy(layer):
    """(kx, ky): noise cycles per TILE along x and y."""
    k = layer["k"]
    return (k, k) if isinstance(k, (int, float)) else tuple(k)


def ease(x):
    """The SVG timing curve cubic-bezier(0.37, 0, 0.63, 1), evaluated at x in 0..1."""
    lo, hi = 0.0, 1.0
    for _ in range(40):
        t = (lo + hi) / 2
        if 3 * (1 - t) ** 2 * t * 0.37 + 3 * (1 - t) * t * t * 0.63 + t ** 3 < x:
            lo = t
        else:
            hi = t
    t = (lo + hi) / 2
    return 3 * (1 - t) * t * t + t ** 3


def wave(u):
    """Eased back-and-forth motion in -1..1 with period 1."""
    u = u % 1.0
    return -1 + 2 * ease(2 * u) if u < 0.5 else 1 - 2 * ease(2 * u - 1)


def phase(layer):
    """Starting phase (x, y) of a layer's drift, derived from its seed unless given."""
    return layer.get("ph") or ((layer["seed"] * 0.6180339) % 1.0, (layer["seed"] * 0.3819660 + 0.31) % 1.0)


def drift(layer):
    """Relative baseFrequency swing (x, y) that moves the noise by layer["A"] user units at the picture."""
    return (layer["A"][0] / (X0 + TILE / 2), layer["A"][1] / (Y0 + TILE / 2))


def default_graph():
    """The filter graph shared by all textures, as (name, type, inputs) in evaluation order.

    Types: cm = feColorMatrix, arith = feComposite arithmetic, disp = feDisplacementMap,
    blur = feGaussianBlur, offset = feOffset, table = feComponentTransfer with table functions.
    L1..L4 are the four noise layers, each after its own colour matrix.
    """
    return [
        ("w1a", "arith", ("L1", "L2")), ("w1", "cm", ("w1a",)),
        ("d1", "disp", ("L3", "w1")),
        ("w2a", "arith", ("d1", "L2")), ("w2", "cm", ("w2a",)),
        ("d2", "disp", ("L4", "w2")),
        ("ma", "arith", ("d1", "d2")), ("m", "cm", ("ma",)),
        ("d3", "disp", ("m", "w1")),
        ("b1", "blur", ("d3",)),
        ("e1a", "arith", ("d3", "b1")), ("e1", "cm", ("e1a",)),
        ("t1", "table", ("e1",)),
        ("b2", "blur", ("t1",)),
        ("of", "offset", ("t1",)),
        ("e2a", "arith", ("t1", "of")), ("e2", "cm", ("e2a",)),
        ("e3a", "arith", ("e2", "b2")), ("e3", "cm", ("e3a",)),
        ("e4a", "arith", ("e3", "L4")), ("e4", "cm", ("e4a",)),
        ("out", "table", ("e4",)),
    ]


class FilterNet(nn.Module):
    """What every network here shares: drifting noise layers and 8-bit quantisation."""

    layers = ()
    train_q = True           # add dither noise before rounding (training); turn off to compare with a browser
    disp_mode = "bilinear"   # how feDisplacementMap samples its input in the simulation

    def n_params(self):
        return sum(p.numel() for p in self.P.values())

    def freqs(self, t):
        """(fx, fy) of each layer's baseFrequency at animation time t, in seconds."""
        out = []
        for l in self.layers:
            k, e, ph = freq_xy(l), drift(l), phase(l)
            out.append(tuple(k[i] / TILE * (1 + e[i] * wave(t / l["T"][i] + ph[i])) for i in range(2)))
        return out

    @staticmethod
    def _premultiply(t):
        """The browser stores noise premultiplied by alpha in 8 bits; reproduce that rounding."""
        a = torch.round(t[3:4] * 255) / 255
        rgb = torch.round(t[:3] * a * 255) / 255 / a.clamp(min=1 / 255)
        return torch.cat([rgb.clamp(0, 1), a], 0)

    def canvas(self, i, scale, device):
        """A large piece of layer i at its centre frequency. Training takes random crops of it."""
        l = self.layers[i]
        n = int(CANVAS * scale)
        x, y = grid(n, n, scale, X0 - (CANVAS - TILE) / 2, Y0 - (CANVAS - TILE) / 2, device=device, sub=1.0)
        k = freq_xy(l)
        return self._premultiply(turbulence(x, y, k[0] / TILE, k[1] / TILE, l["oct"], l["seed"], True))

    def exact_inputs(self, t, px, device="cpu"):
        """All layers exactly as the browser generates them at time t. px = pixels per TILE."""
        s = px / TILE
        n = int(round((TILE + 2 * MARGIN) * s))
        out = []
        for l, (fx, fy) in zip(self.layers, self.freqs(t)):
            x, y = grid(n, n, s, x0=X0 - MARGIN, y0=Y0 - MARGIN, device=device, sub=1.0)
            out.append(self._premultiply(turbulence(x, y, fx, fy, l["oct"], l["seed"], True))[None])
        return out

    def q(self, x):
        """Clamp to 0..1 and round to 8 bits. Gradients pass straight through the rounding."""
        c = x.clamp(0, 1)
        y = c + LEAK * ((x - c) - (x - c).detach())
        noise = (torch.rand_like(y) - 0.5) / 255 if self.train_q else 0
        return y + (torch.round((y + noise) * 255) / 255 - y).detach()

    def arithmetic(self, a, b, k):
        """feComposite operator="arithmetic". It works on premultiplied colour: alpha becomes
        k1 + k2 + k3 + k4 and colour cannot exceed alpha."""
        r = k[0] * a * b + k[1] * a + k[2] * b + k[3]
        alpha = k.sum().clamp(0.25, 1.0)
        c = torch.minimum(r.clamp(min=0), alpha)
        r = c + LEAK * ((r - c) - (r - c).detach())
        return self.q(r) / alpha

    def table(self, a, values):
        """feComponentTransfer with type="table": piecewise-linear curve per channel. values: (3, n)."""
        n = values.shape[1]
        c = values.clamp(0, 1)
        values = c + LEAK * ((values - c) - (values - c).detach())
        pos = a.clamp(0, 1) * (n - 1)
        i0 = pos.floor().clamp(max=n - 2).long()
        ch = torch.arange(3, device=a.device)[None, :, None, None]
        lo, hi = values[ch, i0], values[ch, i0 + 1]
        return self.q(lo + (hi - lo) * (pos - i0))

    @staticmethod
    def gaussian(a, sigma, radius):
        """Separable Gaussian blur; sigma in pixels (may be a tensor), radius in whole pixels."""
        t = torch.arange(-radius, radius + 1, device=a.device, dtype=torch.float32)
        k = torch.exp(-t * t / (2 * sigma * sigma))
        k = k / k.sum()
        r = F.conv2d(a, k.view(1, 1, 1, -1).repeat(3, 1, 1, 1), padding=(0, radius), groups=3)
        return F.conv2d(r, k.view(1, 1, -1, 1).repeat(3, 1, 1, 1), padding=(radius, 0), groups=3)


class Net(FilterNet):
    """The texture network: four noise layers pushed through a fixed graph of trained filter primitives."""

    def __init__(self, layers, nodes=None, tn=9, seed=0, gain=3.0, palette=None, ridge=False):
        """layers: list of dict(k=cycles per TILE or (kx, ky), oct=octaves, seed=noise seed,
                   A=(ax, ay) drift distance in user units, T=(tx, ty) seconds per back-and-forth).
        nodes: filter graph, see default_graph(). tn: number of points in each table curve.
        seed: seed of the random initial parameters. gain: initial contrast of the noise layers.
        palette: optional (3, tn) colours; makes the last curve a gradient map starting from them.
        ridge: start the middle curve as a fold, which turns smooth noise into veins."""
        super().__init__()
        self.layers = layers
        self.nodes = nodes or default_graph()
        self.tn = tn
        g = torch.Generator().manual_seed(seed)

        def rn(*shape):
            return torch.randn(*shape, generator=g)

        P = nn.ParameterDict()
        for i in range(len(layers)):
            # first colour matrix of a layer reads R, G, B and A of the noise
            M = rn(3, 4) * 0.5 * gain / 2 + torch.eye(3, 4) * gain
            P[f"L{i + 1}_M"] = nn.Parameter(M)
            P[f"L{i + 1}_b"] = nn.Parameter(0.5 - M.sum(1) * 0.5)
        for name, typ, _ in self.nodes:
            if typ == "cm":
                M = torch.eye(3) * 1.2 + rn(3, 3) * 0.35
                P[name + "_M"] = nn.Parameter(M)
                P[name + "_b"] = nn.Parameter(0.5 - M.sum(1) * 0.5 + rn(3) * 0.05)
            elif typ == "arith":
                k = torch.tensor([0.0, 0.6, 0.6, -0.1]) + rn(4) * torch.tensor([0.3, 0.2, 0.2, 0.05])
                P[name + "_k"] = nn.Parameter(k)
            elif typ == "disp":
                P[name + "_s"] = nn.Parameter(torch.tensor(0.35) + rn(1)[0] * 0.15)
            elif typ == "blur":
                P[name + "_s"] = nn.Parameter(rn(1)[0] * 0.8 - 0.5)
            elif typ == "offset":
                P[name + "_d"] = nn.Parameter(rn(2) * 0.5)
            elif typ == "table":
                P[name + "_v"] = nn.Parameter(torch.linspace(0, 1, tn)[None].repeat(3, 1) + rn(3, tn) * 0.05)
        if palette is not None:
            # the last colour matrix collapses to one scalar field, the last curve maps it to colours
            w = torch.tensor([0.9, 0.6, 0.3]) + rn(3) * 0.1
            P["e4_M"].data = w[None].repeat(3, 1) + rn(3, 3) * 0.03
            P["e4_b"].data = 0.5 - P["e4_M"].data.sum(1) * 0.5
            P["out_v"].data = palette.clone()
        if ridge:
            x = torch.linspace(0, 1, tn)
            P["t1_v"].data = ((2 * x - 1).abs() ** 0.7)[None].repeat(3, 1) + rn(3, tn) * 0.03
        self.P = P

    def val(self, name, typ):
        """The number written into the SVG for a bounded parameter, in user units."""
        P = self.P
        if typ == "disp":
            return DISP_MAX * torch.tanh(P[name + "_s"])
        if typ == "blur":
            return 1.0 + (SIGMA_MAX - 1.0) * torch.sigmoid(P[name + "_s"])
        if typ == "offset":
            return OFFSET_MAX * torch.tanh(P[name + "_d"])
        raise KeyError(typ)

    def n_prims(self):
        """Filter primitives in the exported file: noise and colour matrix per layer, plus the graph."""
        return 2 * len(self.layers) + len(self.nodes)

    def forward(self, L, scale=0.5, trace=False):
        """L: list of (B, 4, H, W) noise layers on the padded canvas. scale: pixels per user unit.
        Returns the picture (B, 3, H, W); with trace=True also every intermediate result by name."""
        P = self.P
        v = {}
        for i, x in enumerate(L):
            M, b = P[f"L{i + 1}_M"], P[f"L{i + 1}_b"]
            v[f"L{i + 1}"] = self.q(torch.einsum("oc,bchw->bohw", M, x) + b[None, :, None, None])
        B, _, H, W = L[0].shape
        dev = L[0].device
        ys, xs = torch.meshgrid(torch.arange(H, device=dev, dtype=torch.float32),
                                torch.arange(W, device=dev, dtype=torch.float32), indexing="ij")

        def sample(img, px, py, mode="bilinear"):
            """Read img at pixel positions (px, py); outside is transparent black."""
            g = torch.stack([(px + 0.5) * 2 / W - 1, (py + 0.5) * 2 / H - 1], -1)
            return F.grid_sample(img, g, mode=mode, padding_mode="zeros", align_corners=False)

        for name, typ, ins in self.nodes:
            a = v[ins[0]]
            if typ == "cm":
                r = self.q(torch.einsum("oc,bchw->bohw", P[name + "_M"], a) + P[name + "_b"][None, :, None, None])
            elif typ == "arith":
                r = self.arithmetic(a, v[ins[1]], P[name + "_k"])
            elif typ == "disp":
                m = v[ins[1]]
                s = self.val(name, typ) * scale
                r = self.q(sample(a, xs[None] + s * (m[:, 0] - 0.5), ys[None] + s * (m[:, 1] - 0.5), self.disp_mode))
            elif typ == "blur":
                r = self.q(self.gaussian(a, self.val(name, typ) * scale, int(math.ceil(3 * SIGMA_MAX * scale))))
            elif typ == "offset":
                d = self.val(name, typ) * scale
                r = self.q(sample(a, (xs - d[0])[None].expand(B, -1, -1), (ys - d[1])[None].expand(B, -1, -1)))
            elif typ == "table":
                r = self.table(a, P[name + "_v"])
            v[name] = r
        return (v["out"], v) if trace else v["out"]

    def svg(self, **kw):
        """The network as a standalone animated SVG file (see feral.export.to_svg)."""
        from .export import to_svg
        return to_svg(self, **kw)
