"""Check an exported SVG against the simulation, in a real browser.

    python -m feral.verify textures/marble.svg
    python -m feral.verify textures/*.svg --full --json report.json
    python -m feral.verify textures/marble.svg --channel msedge

The file is parsed back into a network, the network is simulated at three animation times, the browser
renders the same file paused at the same times, and the two pictures are compared: correlation (1 = same
picture) and mean absolute difference in 8-bit levels. --full adds the checks listed under main().
"""
import argparse
import glob
import json
import pathlib

import numpy as np
import torch
from PIL import Image

from .browser import Browser
from .export import from_svg
from .network import MARGIN, TILE

TIMES = (0.0, 7.3, 33.1)


def simulate(net, t, px, trace=False):
    """The picture at animation time t as an (px, px, 3) array in 0..1; with trace, every node's output."""
    net.train_q = False
    with torch.no_grad():
        inputs = net.exact_inputs(t, px, "cpu")
        out = net(inputs, px / TILE, trace=True) if trace else net(inputs, px / TILE)
    m = int(round(MARGIN * px / TILE))
    cut = lambda x: x[0, :, m:m + px, m:m + px].permute(1, 2, 0).numpy()
    return {k: cut(v) for k, v in out[1].items()} if trace else cut(out)


def compare(a, b):
    """(correlation, mean absolute difference in 8-bit levels) of two pictures in 0..1."""
    return float(np.corrcoef(a.ravel(), b.ravel())[0, 1]), float(np.abs(a - b).mean() * 255)


def parity(net, browser, px=256, times=TIMES, save=None):
    """Browser versus simulation at each time. save: path prefix for side-by-side PNGs (browser left)."""
    out = []
    for t in times:
        sim = simulate(net, t, px)
        real = browser.shot_doc(net.svg(size=px), px, t=t).astype(float) / 255
        out.append(compare(real, sim))
        if save:
            both = np.concatenate([(real * 255).astype(np.uint8), (sim * 255).round().astype(np.uint8)], 1)
            Image.fromarray(both).save(f"{save}_{t}.png")
    return out


def trace(net, browser, px=256, t=0.0):
    """Compare every primitive on its own: the file is re-exported cut off after each node in turn."""
    sim = simulate(net, t, px, trace=True)
    for name, _, _ in net.nodes:
        real = browser.shot_doc(net.svg(static_t=t, size=px, upto=name), px).astype(float) / 255
        c, d = compare(real, sim[name])
        print(f"  {name:4s} correlation {c:.4f}  mean abs diff {d:.2f}/255")


def full(net, browser):
    """Size independence, frame-to-frame change, black pixels and frame rate."""
    svg = net.svg()
    res = {}
    resize = lambda a: np.asarray(Image.fromarray(a).resize((512, 512), Image.LANCZOS)).astype(float)
    ref = browser.shot_doc(svg, 512, t=15).astype(float)
    shots = {"256": browser.shot_doc(net.svg(size=256), 256, t=15), "1024": browser.shot_doc(net.svg(size=1024), 1024, t=15),
             "dpr1.5": browser.shot_doc(svg, 512, dpr=1.5, t=15)}
    # the same moment drawn at other sizes and display scaling, resampled to 512 and compared with 512
    res["size_corr"] = {k: round(float(np.corrcoef(resize(a).ravel(), ref.ravel())[0, 1]), 4) for k, a in shots.items()}
    frames = [browser.shot_doc(svg, 512, t=10 + i / 60).astype(float) for i in range(7)]
    # mean change per 1/60 s, in 8-bit levels: small and even means smooth motion
    res["frame_step"] = [round(float(np.abs(frames[i + 1] - frames[i]).mean()), 3) for i in range(6)]
    moments = np.stack([browser.shot_doc(svg, 512, t=t) for t in (0, 5, 15, 40)])
    res["black_fraction"] = round(float((moments.max(-1) < 8).mean()), 4)
    res["fps"] = {str(p): round(browser.fps(svg, p), 1) for p in (512, 1024)}
    return res


def main():
    ap = argparse.ArgumentParser(description="Compare exported SVG files with the simulation in a browser.")
    ap.add_argument("svg", nargs="+", help="SVG files written by this package")
    ap.add_argument("--px", type=int, default=256, help="size of the comparison in pixels")
    ap.add_argument("--channel", default="chrome", help="installed browser to use: chrome or msedge")
    ap.add_argument("--full", action="store_true", help="also check other sizes, smoothness of motion and frame rate")
    ap.add_argument("--trace", action="store_true", help="compare every primitive separately (textures only)")
    ap.add_argument("--save", help="folder for side-by-side PNGs, browser on the left")
    ap.add_argument("--json", help="write all numbers to this file")
    a = ap.parse_args()
    files = [f for pattern in a.svg for f in (sorted(glob.glob(pattern)) or [pattern])]
    browser = Browser(a.channel)
    print(f"browser: {a.channel} {browser.version}")
    report = {"browser": f"{a.channel} {browser.version}", "files": {}}
    if a.save:
        pathlib.Path(a.save).mkdir(parents=True, exist_ok=True)
    for f in files:
        path = pathlib.Path(f)
        text = path.read_text(encoding="utf8")
        net = from_svg(text)
        res = dict(params=net.n_params(), primitives=net.n_prims(), bytes=len(text.encode("utf8")))
        print(f"{path.name}: {res['params']} parameters, {res['primitives']} primitives, {res['bytes']} bytes")
        pairs = parity(net, browser, a.px, save=str(pathlib.Path(a.save) / path.stem) if a.save else None)
        res["parity_corr"] = [round(c, 4) for c, _ in pairs]
        res["parity_diff"] = [round(d, 2) for _, d in pairs]
        for t, (c, d) in zip(TIMES, pairs):
            print(f"  t={t:5.1f}s  correlation {c:.4f}  mean abs diff {d:.2f}/255")
        if a.trace and hasattr(net, "nodes"):
            trace(net, browser, a.px)
        if a.full:
            res.update(full(net, browser))
            print(f"  other sizes vs 512 px: {res['size_corr']}\n  change per frame: {res['frame_step']}\n"
                  f"  black pixels: {res['black_fraction']}  fps: {res['fps']}")
        report["files"][path.stem] = res
    browser.close()
    if a.json:
        pathlib.Path(a.json).write_text(json.dumps(report, indent=1), encoding="utf8")


if __name__ == "__main__":
    main()
