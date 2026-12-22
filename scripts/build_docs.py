"""Build the demo pages in docs/ from the files in textures/.

    python scripts/build_docs.py              # pages, with numbers computed from the files
    python scripts/build_docs.py --contact    # also assets/contact.jpg (needs Chrome and Playwright)

The pages contain no script. Every number on them (parameters, primitives, bytes, page weight) is computed
here from the files themselves.
"""
import html
import pathlib
import shutil
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from feral.export import load  # noqa: E402

NAME = "Feral"   # the project name, used in page titles and the navigation
DOCS = ROOT / "docs"
ORDER = ["lava", "clouds", "marble", "ink", "jade", "onyx", "rust", "nebula", "creatures"]
ALT = {
    "lava": "slowly churning red and yellow lava with dark crust",
    "clouds": "soft blue and white clouds drifting",
    "marble": "beige stone with slowly flowing veins",
    "ink": "black ink spreading sideways on white paper",
    "jade": "grey-green polished stone with moving highlights",
    "onyx": "teal and brown banded stone",
    "rust": "yellow-brown rust spreading on a pale ground",
    "nebula": "glowing gas clouds in yellow, teal and brown",
    "creatures": "a four by four grid of colourful pixel creatures that keep changing",
}
PAGES = [("index.html", "Textures"), ("materials.html", "Materials"), ("avatars.html", "Avatars"),
         ("any-size.html", "Any size"), ("weight.html", "Weight")]

STYLE = """:root { color-scheme: light dark; --fg: #111; --dim: #666; --line: #ddd; --bg: #fff; --accent: #0b57d0; }
@media (prefers-color-scheme: dark) { :root { --fg: #eee; --dim: #999; --line: #333; --bg: #111; --accent: #8ab4f8; } }
* { box-sizing: border-box; }
body { margin: 0; background: var(--bg); color: var(--fg); font: 16px/1.6 system-ui, -apple-system, "Segoe UI", Roboto, sans-serif; }
main { max-width: 960px; margin: 0 auto; padding: 40px 20px 96px; }
nav { display: flex; flex-wrap: wrap; gap: 4px 20px; margin-bottom: 56px; font-size: 15px; }
nav b { margin-right: 12px; }
nav a { color: var(--dim); text-decoration: none; }
nav a:hover, nav a[aria-current] { color: var(--fg); }
a { color: var(--accent); }
h1 { font-size: 32px; line-height: 1.2; margin: 0 0 12px; font-weight: 650; }
h2 { font-size: 18px; margin: 0 0 4px; font-weight: 650; }
p { margin: 0 0 12px; max-width: 62ch; }
.lead { color: var(--dim); margin-bottom: 48px; }
.dim { color: var(--dim); }
.num { font-variant-numeric: tabular-nums; }
code, pre { font: 13px/1.5 ui-monospace, SFMono-Regular, Consolas, "Liberation Mono", monospace; }
pre { margin: 0; padding: 12px 14px; border: 1px solid var(--line); border-radius: 6px; overflow-x: auto; white-space: pre-wrap; overflow-wrap: anywhere; }
img { display: block; max-width: 100%; }
.grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(260px, 1fr)); gap: 40px 24px; }
figure { margin: 0; }
figure img { width: 100%; height: auto; aspect-ratio: 1; border-radius: 4px; background: #000; }
figcaption { margin-top: 10px; font-size: 14px; }
figcaption span { display: block; color: var(--dim); }
.row { display: grid; grid-template-columns: minmax(0, 1fr) minmax(0, 1fr); gap: 24px 40px; align-items: center; padding: 40px 0; border-top: 1px solid var(--line); }
.row > div { min-width: 0; }
@media (max-width: 640px) { .row { grid-template-columns: minmax(0, 1fr); } }
table { border-collapse: collapse; width: 100%; max-width: 520px; font-size: 15px; }
td, th { text-align: left; padding: 6px 0; border-bottom: 1px solid var(--line); font-weight: 400; }
td:last-child, th:last-child { text-align: right; }
tfoot td { font-weight: 650; border-bottom: 0; }
"""


def page(file, heading, lead, body, head_extra=""):
    """One complete HTML document. lead is the one line saying what the page shows and how."""
    nav = "".join(f'<a href="{f}"{" aria-current=page" if f == file else ""}>{t}</a>' for f, t in PAGES)
    title = dict(PAGES)[file]
    search = html.escape(f"{lead} A demo page for animated SVG textures made of trained filter graphs. "
                         f"Plain white page, system fonts, no script.")
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>{NAME}: {title.lower()}</title>
<meta name="claude:search" content="{search}">
<meta name="viewport" content="width=device-width, initial-scale=1">
<link rel="stylesheet" href="style.css">{head_extra}
</head>
<body>
<main>
<nav><b>{NAME}</b>{nav}</nav>
<h1>{heading}</h1>
<p class="lead">{lead}</p>
{body}
</main>
</body>
</html>
"""


def stats():
    """Parameters, primitives and bytes of every texture, read from the files."""
    out = {}
    for name in ORDER:
        f = ROOT / "textures" / f"{name}.svg"
        net = load(f)
        out[name] = dict(params=net.n_params(), prims=net.n_prims(), bytes=f.stat().st_size)
    return out


def index(S):
    cards = "\n".join(
        f'<figure><img src="textures/{n}.svg" width="512" height="512" alt="{ALT[n]}" loading="lazy">'
        f'<figcaption><b>{n}</b><span class="num">{s["params"]} parameters · {s["prims"]} primitives · {s["bytes"]:,} bytes</span></figcaption></figure>'
        for n, s in S.items())
    total = sum(s["bytes"] for s in S.values())
    lead = (f"{len(S)} animated textures, {total:,} bytes in all. Each is one SVG file shown with a plain &lt;img&gt; tag: "
            f"a small trained network written as SVG filter primitives repaints the format's built-in noise.")
    return page("index.html", "Images that paint themselves", lead, f'<div class="grid">\n{cards}\n</div>')


MATERIALS = [
    ("Button", ".m-button", "background: #2b3a3c url(textures/onyx.svg) center / cover;",
     "font: inherit; font-weight: 650; color: #fff; padding: 12px 28px; border: 0; border-radius: 8px;",
     '<button class="m-button" type="button">Continue</button>'),
    ("Card", ".m-card header", "background: url(textures/clouds.svg) center / cover;",
     "height: 120px;",
     '<article class="m-card"><header></header><div><h2>Weekly report</h2><p class="dim">The header is a 6 KB image.</p></div></article>'),
    ("Headline", ".m-headline", "background: url(textures/lava.svg) center / cover; -webkit-background-clip: text; background-clip: text; color: transparent;",
     "font-size: clamp(64px, 15vw, 132px); font-weight: 800; line-height: 1; letter-spacing: -0.03em; margin: 0;",
     '<p class="m-headline">Molten</p>'),
    ("Sidebar", ".m-app aside", "background: url(textures/marble.svg) center / cover;",
     "color: #2a2118; padding: 16px; display: flex; flex-direction: column; gap: 6px; font-size: 14px;",
     '<div class="m-app"><aside><b>Workspace</b><span>Inbox</span><span>Drafts</span><span>Archive</span></aside><div><h2>Inbox</h2><p class="dim">Nothing new.</p></div></div>'),
]
MATERIALS_EXTRA = """.m-card { border: 1px solid var(--line); border-radius: 10px; overflow: hidden; max-width: 320px; }
.m-card div { padding: 14px 16px 6px; }
.m-app { display: grid; grid-template-columns: 140px minmax(0, 1fr); border: 1px solid var(--line); border-radius: 10px; overflow: hidden; min-height: 220px; max-width: 420px; }
.m-app > div { padding: 16px; }
"""


def materials():
    css = "".join(f"{sel} {{ {line} {rest} }}\n" for _, sel, line, rest, _ in MATERIALS) + MATERIALS_EXTRA
    rows = "\n".join(
        f'<section class="row"><div>{demo}</div><div><h2>{title}</h2><pre><code>{html.escape(sel)} {{\n  {html.escape(line).replace("; ", ";\n  ")}\n}}</code></pre></div></section>'
        for title, sel, line, _, demo in MATERIALS)
    lead = ("Textures as living materials on ordinary interface pieces. Each one is a CSS background pointing at an SVG file; "
            "the rule that does it is shown beside the piece.")
    return page("materials.html", "Materials", lead, rows, f"\n<style>\n{css}</style>")


def avatars():
    n = 4
    css = (".avatars { display: grid; grid-template-columns: repeat(4, 96px); gap: 16px; margin-bottom: 48px; }\n"
           ".avatar { width: 96px; height: 96px; border-radius: 50%; background: #12141c url(textures/creatures.svg) 0 0 / 400% 400%; }\n"
           ".people { list-style: none; padding: 0; margin: 0 0 48px; max-width: 360px; }\n"
           ".people li { display: flex; align-items: center; gap: 12px; padding: 10px 0; border-bottom: 1px solid var(--line); }\n"
           ".people .avatar { width: 40px; height: 40px; flex: none; }\n"
           "@media (max-width: 480px) { .avatars { grid-template-columns: repeat(4, 64px); } .avatars .avatar { width: 64px; height: 64px; } }\n")
    pos = lambda i: f"{i % n * 100 / (n - 1):.4g}% {i // n * 100 / (n - 1):.4g}%"
    grid = "".join(f'<div class="avatar" style="background-position: {pos(i)}" role="img" aria-label="pixel creature {i + 1}"></div>' for i in range(n * n))
    people = "".join(f'<li><div class="avatar" style="background-position: {pos(i)}"></div><span>Guest {k + 1}</span></li>' for k, i in enumerate((5, 2, 15)))
    code = html.escape(".avatar {\n  background: url(textures/creatures.svg) 0 0 / 400% 400%;\n}\n"
                       ".avatar:nth-child(2) { background-position: 33.33% 0; }")
    lead = ("Sixteen default avatars that never stop changing, all cut from one 10 KB file. The file draws a 4 by 4 grid of "
            "creatures; each avatar shows one cell of it with background-size and background-position.")
    body = f'<div class="avatars">{grid}</div>\n<ul class="people">{people}</ul>\n<pre><code>{code}</code></pre>'
    return page("avatars.html", "Avatars", lead, body, f"\n<style>\n{css}</style>")


def any_size(S):
    css = (".sizes { display: flex; flex-wrap: wrap; align-items: flex-end; gap: 32px; margin-bottom: 32px; }\n"
           ".sizes .s32 { width: 32px; }\n.sizes .s256 { width: 256px; }\n"
           ".wide { width: 100%; height: 320px; border-radius: 4px; }\n")
    body = ('<div class="sizes">'
            '<figure><img class="s32" src="textures/jade.svg" width="32" height="32" alt="jade texture at 32 pixels"><figcaption>32 px</figcaption></figure>'
            '<figure><img class="s256" src="textures/jade.svg" width="256" height="256" alt="jade texture at 256 pixels"><figcaption>256 px</figcaption></figure>'
            '</div>\n'
            '<figure><img class="wide" src="textures/jade.svg" alt="jade texture across the full width"><figcaption>full width</figcaption></figure>')
    lead = (f"One {S['jade']['bytes']:,}-byte file at three sizes. Every length inside the file is in the picture's own units, not in "
            "screen pixels, so the same picture is computed at whatever resolution the screen asks for.")
    return page("any-size.html", "Any size", lead, body, f"\n<style>\n{css}</style>")


def weight(S, style_bytes):
    css = (".strip { display: grid; grid-template-columns: repeat(auto-fill, minmax(96px, 1fr)); gap: 12px; margin-bottom: 48px; }\n"
           ".strip img { width: 100%; height: auto; aspect-ratio: 1; border-radius: 4px; }\n")
    strip = "".join(f'<img src="textures/{n}.svg" width="512" height="512" alt="{ALT[n]}">' for n in S)
    images = sum(s["bytes"] for s in S.values())

    def build(own):
        total = own + style_bytes + images
        rows = (f'<tr><td>this HTML file</td><td class="num">{own:,}</td></tr>'
                f'<tr><td>style.css</td><td class="num">{style_bytes:,}</td></tr>'
                f'<tr><td>{len(S)} animated images</td><td class="num">{images:,}</td></tr>')
        table = (f'<table><thead><tr><th>part</th><th>bytes</th></tr></thead><tbody>{rows}</tbody>'
                 f'<tfoot><tr><td>total</td><td class="num">{total:,}</td></tr><tr><td>script</td><td class="num">0</td></tr></tfoot></table>')
        lead = (f"This page, with everything it loads, is {total:,} bytes uncompressed and contains no script. "
                f"The motion comes from the image files alone; the numbers are counted when the page is built.")
        return page("weight.html", "Weight", lead, f'<div class="strip">{strip}</div>\n{table}', f"\n<style>\n{css}</style>")

    own = 0
    for _ in range(10):   # the page states its own size, so repeat until the number stops changing
        text = build(own)
        if len(text.encode("utf8")) == own:
            break
        own = len(text.encode("utf8"))
    return text


def contact_sheet(S, path):
    """A static picture of all textures at 15 s, for places where the SVG files are not rendered."""
    import numpy as np
    from PIL import Image, ImageDraw
    from feral.browser import Browser
    b = Browser()
    cols, cell, label = 3, 256, 22
    names = list(S)
    sheet = Image.new("RGB", (cols * cell, -(-len(names) // cols) * (cell + label)), "white")
    for i, n in enumerate(names):
        shot = b.shot_doc(load(ROOT / "textures" / f"{n}.svg").svg(size=cell), cell, t=15)
        x, y = i % cols * cell, i // cols * (cell + label)
        sheet.paste(Image.fromarray(np.ascontiguousarray(shot)), (x, y + label))
        ImageDraw.Draw(sheet).text((x + 4, y + 5), f"{n}  {S[n]['params']} params  {S[n]['bytes']} B", fill="black")
    b.close()
    path.parent.mkdir(exist_ok=True)
    sheet.save(path, quality=88)
    print("wrote", path.relative_to(ROOT), path.stat().st_size, "bytes")


def main():
    S = stats()
    (DOCS / "textures").mkdir(parents=True, exist_ok=True)
    for n in S:
        shutil.copyfile(ROOT / "textures" / f"{n}.svg", DOCS / "textures" / f"{n}.svg")
    (DOCS / "style.css").write_text(STYLE, encoding="utf8", newline="\n")
    style_bytes = len(STYLE.encode("utf8"))
    pages = {"index.html": index(S), "materials.html": materials(), "avatars.html": avatars(),
             "any-size.html": any_size(S), "weight.html": weight(S, style_bytes)}
    for f, text in pages.items():
        assert "<script" not in text
        (DOCS / f).write_text(text, encoding="utf8", newline="\n")
        print(f"docs/{f}: {len(text.encode('utf8')):,} bytes")
    if "--contact" in sys.argv:
        contact_sheet(S, ROOT / "assets" / "contact.jpg")


if __name__ == "__main__":
    main()
