"""Check the torch port of feTurbulence against a browser.

    python -m feral.check_turbulence [--channel chrome]

For several frequencies, sizes, seeds and both noise types, the browser's rendering is compared with the
port. Browsers differ in where inside a pixel they sample the noise, so three sample points are tried and
the best is reported as "sub" (0 = top-left corner, 0.5 = centre, 1 = bottom-right corner).
"""
import argparse

import numpy as np

from .browser import Browser
from .turbulence import turbulence, grid

CASES = [  # pixels, viewBox side, baseFrequency, octaves, seed, type, stitchTiles
    (256, 256, 0.02, 3, 5, "fractalNoise", False), (512, 256, 0.02, 3, 5, "fractalNoise", False),
    (256, 512, 0.01171875, 4, 11, "fractalNoise", True), (384, 512, 0.01171875, 4, 11, "fractalNoise", True),
    (256, 256, 0.03, 2, 3, "turbulence", False), (512, 512, 0.005859375, 5, 2, "fractalNoise", True)]


def svg(px, vb, f, octaves, seed, typ, stitch, alpha):
    """A bare feTurbulence shown as colour, or its alpha channel shown as grey."""
    show = "0 0 0 1 0 0 0 0 1 0 0 0 0 1 0 0 0 0 0 1" if alpha else "1 0 0 0 0 0 1 0 0 0 0 0 1 0 0 0 0 0 0 1"
    st = ' stitchTiles="stitch"' if stitch else ""
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {vb} {vb}" width="{px}" height="{px}">'
            f'<filter id="f" filterUnits="userSpaceOnUse" x="0" y="0" width="{vb}" height="{vb}" color-interpolation-filters="sRGB">'
            f'<feTurbulence type="{typ}" baseFrequency="{f}" numOctaves="{octaves}" seed="{seed}"{st} x="0" y="0" width="{vb}" height="{vb}"/>'
            f'<feColorMatrix values="{show}"/></filter><rect width="{vb}" height="{vb}" filter="url(#f)"/></svg>')


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--channel", default="chrome")
    a = ap.parse_args()
    b = Browser(a.channel)
    print(f"browser: {a.channel} {b.version}")
    for px, vb, f, octaves, seed, typ, stitch in CASES:
        for alpha in (False, True):
            real = b.shot_doc(svg(px, vb, f, octaves, seed, typ, stitch, alpha), px).astype(float) / 255
            best = None
            for sub in (0.0, 0.5, 1.0):
                x, y = grid(px, px, px / vb, sub=sub)
                t = turbulence(x, y, f, f, octaves, seed, typ == "fractalNoise", (vb, vb) if stitch else None).numpy()
                ours = t[3][..., None].repeat(3, 2) if alpha else t[:3].transpose(1, 2, 0)
                c = np.corrcoef(real.ravel(), ours.ravel())[0, 1]
                d = np.abs(real - ours).mean() * 255
                if best is None or c > best[0]:
                    best = (c, d, sub)
            print(f"{px}px viewBox {vb} freq {f} octaves {octaves} seed {seed} {typ} stitch={stitch} {'alpha' if alpha else 'colour'}: "
                  f"correlation {best[0]:.5f}  mean abs diff {best[1]:.2f}/255  sub {best[2]}", flush=True)
    b.close()


if __name__ == "__main__":
    main()
