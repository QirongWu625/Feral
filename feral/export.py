"""Write a network as a standalone SVG file, and read one back.

The SVG is the whole model: every trained number is an attribute of a filter primitive, so a file can be
parsed back into a network (from_svg) and checked against a browser without any side file.

    python -m feral.export texture.svg --freeze 15 --out still.svg    # a motionless copy, stopped at 15 s
"""
import argparse
import math
import pathlib
import re
import xml.etree.ElementTree as ET

import torch

from .network import Net, TILE, MARGIN, X0, Y0, SIGMA_MAX, DISP_MAX, OFFSET_MAX, freq_xy, drift, phase

NS = "{http://www.w3.org/2000/svg}"
TAGS = {"feColorMatrix": "cm", "feComposite": "arith", "feDisplacementMap": "disp",
        "feGaussianBlur": "blur", "feOffset": "offset", "feComponentTransfer": "table"}
SPLINE = 'keyTimes="0;0.5;1" calcMode="spline" keySplines="0.37 0 0.63 1;0.37 0 0.63 1" repeatCount="indefinite"'


def num(x):
    """A trained number with four decimals, trailing zeros removed."""
    return ("%.4f" % float(x)).rstrip("0").rstrip(".")


def g8(x):
    return "%.8g" % x


def turbulence_tag(layer, static_freq=None, result=None):
    """One noise layer. Animated: two <animate> elements add a slow swing to baseFrequency, one per axis,
    each with its own period and a negative begin so the layers start out of step."""
    res = f' result="{result}"' if result else ""
    head = f'numOctaves="{layer["oct"]}" seed="{layer["seed"]}"{res}'
    if static_freq is not None:
        return f'<feTurbulence type="fractalNoise" baseFrequency="{g8(static_freq[0])} {g8(static_freq[1])}" {head}/>'
    k, e, ph, T = freq_xy(layer), drift(layer), phase(layer), layer["T"]
    fx, fy = k[0] / TILE, k[1] / TILE
    ax, ay = fx * e[0], fy * e[1]
    anim = (f'<animate attributeName="baseFrequency" additive="sum" values="{g8(-ax)} 0;{g8(ax)} 0;{g8(-ax)} 0" '
            f'dur="{T[0]}s" begin="{g8(-ph[0] * T[0])}s" {SPLINE}/>'
            f'<animate attributeName="baseFrequency" additive="sum" values="0 {g8(-ay)};0 {g8(ay)};0 {g8(-ay)}" '
            f'dur="{T[1]}s" begin="{g8(-ph[1] * T[1])}s" {SPLINE}/>')
    return f'<feTurbulence type="fractalNoise" baseFrequency="{g8(fx)} {g8(fy)}" {head}>{anim}</feTurbulence>'


def matrix_values(M, b):
    """feColorMatrix values: three rows of [weights..., offset], alpha row fixed at opaque."""
    pad = "" if M.shape[1] == 4 else " 0"
    rows = [" ".join(num(M[r, c]) for c in range(M.shape[1])) + pad + " " + num(b[r]) for r in range(3)]
    return " ".join(rows) + " 0 0 0 0 1"


def table_tag(values, src=None, result=None):
    funcs = "".join(f'<feFunc{c} type="table" tableValues="{" ".join(num(x) for x in values[j])}"/>'
                    for j, c in enumerate("RGB"))
    a = (f' in="{src}"' if src else "") + (f' result="{result}"' if result else "")
    return f"<feComponentTransfer{a}>{funcs}</feComponentTransfer>"


def to_svg(net, static_t=None, size=512, upto=None):
    """net: a feral.network.Net. static_t: freeze the animation at this time (seconds) and write no
    <animate>. size: the width and height attributes (the picture scales to any size regardless).
    upto: stop after the node with this name and show it, for debugging one primitive at a time."""
    P = {k: p.detach().cpu() for k, p in net.P.items()}
    val = lambda name, typ: net.val(name, typ).detach().cpu()
    side = TILE + 2 * MARGIN
    o = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="{X0} {Y0} {TILE} {TILE}" width="{size}" height="{size}" '
         f'preserveAspectRatio="xMidYMid slice">',
         f'<filter id="f" filterUnits="userSpaceOnUse" x="{X0 - MARGIN}" y="{Y0 - MARGIN}" width="{side}" '
         f'height="{side}" color-interpolation-filters="sRGB">']
    freqs = net.freqs(static_t) if static_t is not None else None
    for i, layer in enumerate(net.layers):
        o.append(turbulence_tag(layer, freqs[i] if freqs else None))
        o.append(f'<feColorMatrix values="{matrix_values(P[f"L{i + 1}_M"], P[f"L{i + 1}_b"])}" result="L{i + 1}"/>')
    last = "out"
    for name, typ, ins in net.nodes:
        if typ == "cm":
            o.append(f'<feColorMatrix in="{ins[0]}" values="{matrix_values(P[name + "_M"], P[name + "_b"])}" result="{name}"/>')
        elif typ == "arith":
            k = P[name + "_k"]
            o.append(f'<feComposite operator="arithmetic" in="{ins[0]}" in2="{ins[1]}" k1="{num(k[0])}" k2="{num(k[1])}" '
                     f'k3="{num(k[2])}" k4="{num(k[3])}" result="{name}"/>')
        elif typ == "disp":
            o.append(f'<feDisplacementMap in="{ins[0]}" in2="{ins[1]}" scale="{num(val(name, typ))}" '
                     f'xChannelSelector="R" yChannelSelector="G" result="{name}"/>')
        elif typ == "blur":
            o.append(f'<feGaussianBlur in="{ins[0]}" stdDeviation="{num(val(name, typ))}" result="{name}"/>')
        elif typ == "offset":
            d = val(name, typ)
            o.append(f'<feOffset in="{ins[0]}" dx="{num(d[0])}" dy="{num(d[1])}" result="{name}"/>')
        elif typ == "table":
            o.append(table_tag(P[name + "_v"].clamp(0, 1), ins[0], name))
        last = name
        if upto == name:
            break
    if upto:
        o.append(f'<feColorMatrix in="{last}" values="1 0 0 0 0 0 1 0 0 0 0 0 1 0 0 0 0 0 0 1"/>')
    o.append(f'</filter><rect x="{X0}" y="{Y0}" width="{TILE}" height="{TILE}" filter="url(#f)"/></svg>')
    return "".join(o)


# ---- reading a file back ----

def floats(s):
    return [float(x) for x in re.split(r"[ ;,]+", s.strip()) if x]


def parse_layer(el):
    """feTurbulence element -> layer dict (the inverse of turbulence_tag)."""
    fx, fy = floats(el.get("baseFrequency"))
    layer = dict(k=(fx * TILE, fy * TILE), oct=int(el.get("numOctaves")), seed=int(el.get("seed")))
    anims = el.findall(NS + "animate")
    if len(anims) == 2:
        ax = abs(floats(anims[0].get("values"))[0])
        ay = abs(floats(anims[1].get("values"))[1])
        T = [float(a.get("dur").rstrip("s")) for a in anims]
        begin = [float(a.get("begin").rstrip("s")) for a in anims]
        layer["A"] = (ax / fx * (X0 + TILE / 2), ay / fy * (Y0 + TILE / 2))
        layer["T"] = tuple(int(t) if t == int(t) else t for t in T)
        layer["ph"] = (-begin[0] / T[0], -begin[1] / T[1])
    else:  # a frozen file: no motion
        layer.update(A=(0.0, 0.0), T=(1, 1), ph=(0.0, 0.0))
    return layer


def parse_matrix(el, cols):
    """feColorMatrix values -> (M, b); cols is 4 where the matrix reads alpha too, else 3."""
    v = torch.tensor(floats(el.get("values"))).view(4, 5)[:3]
    return v[:, :cols].clone(), v[:, 4].clone()


def parse_k(el):
    return torch.tensor([float(el.get(f"k{i}")) for i in (1, 2, 3, 4)])


def parse_table(el):
    return torch.tensor([floats(el.find(NS + "feFunc" + c).get("tableValues")) for c in "RGB"])


def atanh(x):
    x = max(min(x, 0.999999), -0.999999)
    return 0.5 * math.log((1 + x) / (1 - x))


def from_svg(text):
    """Rebuild the network from the text of an exported SVG file.

    Returns a feral.network.Net, or a feral.creatures.CreatureNet for the pixel-creature file."""
    root = ET.fromstring(text)
    if root.find(f".//{NS}pattern") is not None:
        from .creatures import CreatureNet
        return CreatureNet.from_svg_root(root)
    prims = list(root.find(NS + "filter"))
    layers, layer_cm, nodes, values = [], [], [], {}
    i = 0
    while prims[i].tag == NS + "feTurbulence":
        layers.append(parse_layer(prims[i]))
        layer_cm.append(parse_matrix(prims[i + 1], 4))
        i += 2
    for el in prims[i:]:
        typ = TAGS[el.tag[len(NS):]]
        name = el.get("result")
        ins = tuple(x for x in (el.get("in"), el.get("in2")) if x)
        nodes.append((name, typ, ins))
        values[name] = el
    tn = len(floats(prims[-1].find(NS + "feFuncR").get("tableValues")))
    net = Net(layers, nodes, tn=tn)
    P = net.P
    for n, (M, b) in enumerate(layer_cm):
        P[f"L{n + 1}_M"].data, P[f"L{n + 1}_b"].data = M, b
    for name, typ, _ in nodes:
        el = values[name]
        if typ == "cm":
            P[name + "_M"].data, P[name + "_b"].data = parse_matrix(el, 3)
        elif typ == "arith":
            P[name + "_k"].data = parse_k(el)
        elif typ == "disp":
            P[name + "_s"].data = torch.tensor(atanh(float(el.get("scale")) / DISP_MAX))
        elif typ == "blur":
            u = (float(el.get("stdDeviation")) - 1.0) / (SIGMA_MAX - 1.0)
            u = min(max(u, 1e-6), 1 - 1e-6)
            P[name + "_s"].data = torch.tensor(math.log(u / (1 - u)))
        elif typ == "offset":
            P[name + "_d"].data = torch.tensor([atanh(float(el.get(a)) / OFFSET_MAX) for a in ("dx", "dy")])
        elif typ == "table":
            P[name + "_v"].data = parse_table(el)
    return net


def load(path):
    """from_svg for a file path."""
    return from_svg(pathlib.Path(path).read_text(encoding="utf8"))


def main():
    ap = argparse.ArgumentParser(description="Write a motionless copy of a texture, stopped at a chosen time.")
    ap.add_argument("svg", help="an SVG file written by this package")
    ap.add_argument("--freeze", type=float, default=0.0, metavar="SECONDS", help="animation time to stop at")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    text = load(a.svg).svg(static_t=a.freeze)
    pathlib.Path(a.out).write_text(text, encoding="utf8")
    print(f"wrote {a.out}: {len(text.encode('utf8'))} bytes, no animation")


if __name__ == "__main__":
    main()
