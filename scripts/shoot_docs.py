"""Screenshot every demo page at desktop and phone width and check it.

    python scripts/shoot_docs.py [output folder]     (default .cache/shots)

For each page and width it reports: whether the page scrolls sideways, images that failed to load, how much
the picture changed between two screenshots two seconds apart (the textures should be moving), and the
number of script elements (must be 0). Screenshots are saved for a human to look at.
"""
import io
import pathlib
import sys

import numpy as np
from PIL import Image
from playwright.sync_api import sync_playwright

ROOT = pathlib.Path(__file__).resolve().parent.parent
OUT = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / ".cache" / "shots"
CHANNEL = sys.argv[2] if len(sys.argv) > 2 else "chrome"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    ok = True
    with sync_playwright() as p:
        b = p.chromium.launch(channel=CHANNEL, headless=True, args=["--enable-gpu", "--ignore-gpu-blocklist"])
        for f in sorted((ROOT / "docs").glob("*.html")):
            for width in (1280, 390):
                pg = b.new_page(viewport={"width": width, "height": 900})
                pg.goto(f.as_uri())
                # scroll through the page once so that lazily loaded images load
                pg.evaluate("async () => { for (let y = 0; y < document.body.scrollHeight; y += 600) "
                            "{ scrollTo(0, y); await new Promise(r => setTimeout(r, 150)); } scrollTo(0, 0); }")
                pg.wait_for_timeout(1500)
                grab = lambda: np.asarray(Image.open(io.BytesIO(pg.screenshot(full_page=True))).convert("RGB")).astype(float)
                first = grab()
                pg.wait_for_timeout(2000)
                second = grab()
                info = pg.evaluate("""() => ({
                    sideways: document.documentElement.scrollWidth - window.innerWidth,
                    broken: [...document.images].filter(i => !i.complete || !i.naturalWidth).map(i => i.getAttribute('src')),
                    scripts: document.scripts.length })""")
                moved = float(np.abs(first - second).mean())
                Image.fromarray(first.astype(np.uint8)).save(OUT / f"{f.stem}_{width}.png")
                good = info["sideways"] <= 0 and not info["broken"] and info["scripts"] == 0 and moved > 0
                ok &= good
                print(f"{'ok  ' if good else 'FAIL'} {f.name:15s} {width:5d}px  sideways overflow {info['sideways']}px  "
                      f"broken images {info['broken']}  scripts {info['scripts']}  change in 2 s {moved:.3f}/255")
                pg.close()
        b.close()
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
