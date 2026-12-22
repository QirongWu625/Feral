"""feTurbulence, ported from the reference code in the SVG 1.1 specification.

The port is vectorised with torch and returns the same values a browser paints (before 8-bit rounding),
so noise generated here can stand in for the browser's noise during training.
Run ``python -m feral.check_turbulence`` to compare it with a real browser.
"""
import numpy as np
import torch

RAND_M, RAND_A, RAND_Q, RAND_R = 2147483647, 16807, 127773, 2836
PERLIN_N = 4096

_cache = {}


def _rand(s):
    r = RAND_A * (s % RAND_Q) - RAND_R * (s // RAND_Q)
    return r + RAND_M if r <= 0 else r


def tables(seed, device):
    """Lattice permutation and gradient tables for one seed (the spec's ``init``)."""
    key = (int(seed), str(device))
    if key in _cache:
        return _cache[key]
    s = int(seed)
    if s <= 0:
        s = -(s % (RAND_M - 1)) + 1
    if s > RAND_M - 1:
        s = RAND_M - 1
    lat = np.zeros(514, np.int64)
    grad = np.zeros((4, 514, 2))
    for k in range(4):
        for i in range(256):
            lat[i] = i
            for j in range(2):
                s = _rand(s)
                grad[k, i, j] = ((s % 512) - 256) / 256
            n = np.hypot(grad[k, i, 0], grad[k, i, 1])
            if n > 0:
                grad[k, i] /= n
    for i in range(255, 0, -1):
        k = lat[i]
        s = _rand(s)
        j = s % 256
        lat[i] = lat[j]
        lat[j] = k
    lat[256:514] = lat[:258]
    grad[:, 256:514] = grad[:, :258]
    r = (torch.tensor(lat, device=device), torch.tensor(grad, device=device))
    _cache[key] = r
    return r


def turbulence(x, y, fx, fy, octaves, seed, fractal=True, stitch=None):
    """Evaluate feTurbulence at user-space points.

    x, y: tensors of coordinates with the same shape. fx, fy: baseFrequency.
    fractal: True for type="fractalNoise", False for type="turbulence".
    stitch: None, or (tile_w, tile_h) for stitchTiles="stitch" with the tile at the origin.
    Returns a (4, *shape) tensor, RGBA in 0..1.
    """
    dev = x.device
    lat, grad = tables(seed, dev)
    x = x.double()
    y = y.double()
    if stitch:
        tw, th = stitch

        def adjust(f, t):
            if f == 0:
                return f
            lo = np.floor(t * f) / t
            hi = np.ceil(t * f) / t
            return lo if (lo > 0 and f / lo < hi / f) else hi

        fx = adjust(fx, tw)
        fy = adjust(fy, th)
        nw = int(tw * fx + 0.5)
        nh = int(th * fy + 0.5)
        wx = PERLIN_N + nw
        wy = PERLIN_N + nh
    vx = x * fx
    vy = y * fy
    out = torch.zeros((4,) + tuple(x.shape), dtype=torch.float64, device=dev)
    ratio = 1.0

    def dot(b, rx, ry):
        g = grad[:, b]
        return g[..., 0] * rx + g[..., 1] * ry

    for _ in range(int(octaves)):
        tx = vx + PERLIN_N
        ty = vy + PERLIN_N
        ix = torch.floor(tx)
        iy = torch.floor(ty)
        rx0 = tx - ix
        ry0 = ty - iy
        rx1 = rx0 - 1
        ry1 = ry0 - 1
        bx0 = ix.long()
        by0 = iy.long()
        bx1 = bx0 + 1
        by1 = by0 + 1
        if stitch:
            bx0 = torch.where(bx0 >= wx, bx0 - nw, bx0)
            bx1 = torch.where(bx1 >= wx, bx1 - nw, bx1)
            by0 = torch.where(by0 >= wy, by0 - nh, by0)
            by1 = torch.where(by1 >= wy, by1 - nh, by1)
        bx0 &= 255
        bx1 &= 255
        by0 &= 255
        by1 &= 255
        i = lat[bx0]
        j = lat[bx1]
        b00 = lat[i + by0]
        b10 = lat[j + by0]
        b01 = lat[i + by1]
        b11 = lat[j + by1]
        sx = rx0 * rx0 * (3 - 2 * rx0)
        sy = ry0 * ry0 * (3 - 2 * ry0)
        u = dot(b00, rx0, ry0)
        v = dot(b10, rx1, ry0)
        a = u + sx * (v - u)
        u = dot(b01, rx0, ry1)
        v = dot(b11, rx1, ry1)
        b = u + sx * (v - u)
        n = a + sy * (b - a)
        out += (n if fractal else n.abs()) / ratio
        vx = vx * 2
        vy = vy * 2
        ratio *= 2
        if stitch:
            nw *= 2
            wx = 2 * wx - PERLIN_N
            nh *= 2
            wy = 2 * wy - PERLIN_N
    if fractal:
        out = (out + 1) / 2
    return out.clamp(0, 1).float()


def grid(w, h, scale, x0=0.0, y0=0.0, device="cpu", sub=0.5):
    """User-space sample points of a w x h raster drawn at ``scale`` device pixels per user unit.

    sub is the offset inside each pixel (0.5 = pixel centre).
    """
    xs = (torch.arange(w, device=device, dtype=torch.float64) + sub) / scale + x0
    ys = (torch.arange(h, device=device, dtype=torch.float64) + sub) / scale + y0
    return xs[None, :].expand(h, w), ys[:, None].expand(h, w)
