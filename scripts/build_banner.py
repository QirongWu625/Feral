"""Build assets/banner.svg: the word FERAL filled with the live lava texture.

    python scripts/build_banner.py

The banner is textures/lava.svg with a larger picture area: the same trained filter, enlarged to
1280 x 360 user units and clipped to the outline of the letters. Nothing else is added: no script,
no font file, no embedded image.
"""
import pathlib
import re

ROOT = pathlib.Path(__file__).resolve().parent.parent
W, H = 1280, 360
MARGIN = 80           # the same guard band around the picture that the texture files use
FONT = "system-ui,-apple-system,'Segoe UI',Roboto,'Helvetica Neue',Arial,sans-serif"


def main():
    src = (ROOT / "textures" / "lava.svg").read_text(encoding="utf8")
    x0, y0 = map(int, re.search(r'viewBox="(\d+) (\d+) ', src).groups())
    body = re.search(r"<filter[^>]*>(.*)</filter>", src, re.S).group(1)
    cx = x0 + W // 2
    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="{x0} {y0} {W} {H}" width="{W}" height="{H}">'
        f'<title>Feral: images that paint themselves</title>'
        f'<filter id="f" filterUnits="userSpaceOnUse" x="{x0 - MARGIN}" y="{y0 - MARGIN}" '
        f'width="{W + 2 * MARGIN}" height="{H + 2 * MARGIN}" color-interpolation-filters="sRGB">{body}</filter>'
        f'<clipPath id="t"><text x="{cx}" y="{y0 + 232}" text-anchor="middle" font-family="{FONT}" '
        f'font-weight="900" font-size="230" letter-spacing="6">FERAL</text></clipPath>'
        f'<rect x="{x0}" y="{y0}" width="{W}" height="{H}" rx="28" fill="#14161b"/>'
        f'<g clip-path="url(#t)"><rect x="{x0}" y="{y0}" width="{W}" height="{H}" filter="url(#f)"/></g>'
        f'<text x="{cx}" y="{y0 + 302}" text-anchor="middle" font-family="{FONT}" font-size="30" '
        f'letter-spacing="1.5" fill="#a3a8b3">Images that paint themselves.</text>'
        f"</svg>"
    )
    out = ROOT / "assets" / "banner.svg"
    out.write_text(svg, encoding="utf8", newline="\n")
    print(out.relative_to(ROOT), len(svg.encode("utf8")), "bytes")


if __name__ == "__main__":
    main()
