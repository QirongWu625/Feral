"""Which ways of moving a picture inside a filter move it by less than one device pixel?

    python -m feral.check_subpixel [--channel chrome]

A noise picture is shifted by 0.25 to 1.5 pixels in several ways and compared with the unshifted one.
A method that really moves by fractions of a pixel shows a difference that grows steadily with the shift.
A method that snaps to whole pixels shows steps: no change, then a jump.
"""
import argparse

import numpy as np

from .browser import Browser

SHIFTS = (0.25, 0.5, 0.75, 1.0, 1.5)
NOISE = ('<feTurbulence type="fractalNoise" baseFrequency="{f}" numOctaves="3" seed="4"/>'
         '<feColorMatrix values="3 0 0 0 -1 0 3 0 0 -1 0 0 3 0 -1 0 0 0 0 1" result="n"/>')


def svg(body, px, origin=0):
    o = origin
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="{o} {o} 256 256" width="{px}" height="{px}">'
            f'<filter id="f" filterUnits="userSpaceOnUse" x="{o - 32}" y="{o - 32}" width="320" height="320" color-interpolation-filters="sRGB">'
            + body + f'</filter><rect x="{o}" y="{o}" width="256" height="256" filter="url(#f)"/></svg>')


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--channel", default="chrome")
    a = ap.parse_args()
    b = Browser(a.channel)
    print(f"browser: {a.channel} {b.version}")
    print("mean abs difference from the unshifted picture (8-bit levels) for shifts of", SHIFTS, "pixels")

    def run(name, make, px=256, origin=0):
        base = b.shot_doc(svg(make(0), px, origin), px).astype(float)
        diffs = [round(float(np.abs(b.shot_doc(svg(make(d), px, origin), px).astype(float) - base).mean()), 3) for d in SHIFTS]
        print(f"{name:42s} at {px}px: {diffs}", flush=True)

    noise = NOISE.format(f=0.05)
    run("feOffset dx", lambda d: noise + f'<feOffset in="n" dx="{d}" dy="0"/>')
    run("feOffset dx (1.5 device px per unit)", lambda d: noise + f'<feOffset in="n" dx="{d / 1.5}" dy="0"/>', 384)
    run("feDisplacementMap by a flat colour", lambda d: noise + '<feFlood flood-color="rgb(255,128,0)" result="m"/>'
        f'<feDisplacementMap in="n" in2="m" scale="{2 * d}" xChannelSelector="R" yChannelSelector="B"/>')
    # the method the textures use: far from the origin, a tiny change of frequency is a shift
    X = 20000
    run("baseFrequency change, far-off viewBox", lambda d: NOISE.format(f=0.05 * (1 - d / (X + 128))), origin=X)
    b.close()


if __name__ == "__main__":
    main()
