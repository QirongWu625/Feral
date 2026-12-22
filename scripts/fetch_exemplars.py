"""Download the exemplar photos of the shipped textures into exemplars/ (not kept in the repository).

    python scripts/fetch_exemplars.py            # all of them
    python scripts/fetch_exemplars.py marble     # one

Sources and licences are listed in CREDITS.md. Every photo is public domain or CC0.
"""
import io
import pathlib
import sys
import urllib.request
import zipfile

import numpy as np
from PIL import Image

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from feral.presets import PRESETS  # noqa: E402

OUT = ROOT / "exemplars"


def get(url):
    req = urllib.request.Request(url, headers={"User-Agent": "exemplar-fetch/1.0"})
    return urllib.request.urlopen(req, timeout=120).read()


def fetch(name):
    src = PRESETS[name]["source"]
    target = OUT / f"{name}.jpg"
    if target.exists():
        print("have", target.name)
        return
    data = get(src["url"])
    if src["kind"] == "ambientcg":
        # a zip of material maps: take the colour map; where there is an emission map (lava), add its glow
        z = zipfile.ZipFile(io.BytesIO(data))
        im = Image.open(io.BytesIO(z.read(next(n for n in z.namelist() if n.endswith("_Color.jpg"))))).convert("RGB")
        glow = [n for n in z.namelist() if n.endswith("_Emission.jpg")]
        if glow:
            e = np.asarray(Image.open(io.BytesIO(z.read(glow[0]))).convert("RGB")).astype(float)
            im = Image.fromarray(np.clip(np.asarray(im).astype(float) * 0.6 + e * 1.3, 0, 255).astype("uint8"))
    else:
        im = Image.open(io.BytesIO(data)).convert("RGB")
    if max(im.size) > 2600:
        im.thumbnail((2600, 2600), Image.LANCZOS)
    OUT.mkdir(exist_ok=True)
    im.save(target, quality=93)
    print("saved", target.name, im.size, "-", src["licence"], src["by"])


if __name__ == "__main__":
    for n in sys.argv[1:] or sorted(PRESETS):
        if n not in PRESETS:
            sys.exit(f"unknown texture {n!r}; choose from {', '.join(sorted(PRESETS))}")
        fetch(n)
