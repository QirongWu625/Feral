"""Settings and exemplar sources of the textures shipped in textures/.

Layer fields: k = noise cycles per 512 units, or (kx, ky); oct = octaves; seed = feTurbulence seed;
A = how far the layer drifts (x, y), in units; T = seconds for one back-and-forth (x, y).
Exemplar fields: box = the part of the photo to use, as fractions (left, top, right, bottom);
width = the photo is resized to this many pixels across before 256-pixel crops are taken, which sets the
scale of the detail; flips = which symmetries may be applied to crops (h, v, r = transpose).
"""


def layers(*spec, speed=1.0):
    """Four layers from (k, octaves, seed) triples, with drift distances and periods spread out so that
    no two layers, and no two axes, repeat together."""
    out = []
    for i, (k, o, s) in enumerate(spec):
        A = (150 + 35 * ((s * 7 + i * 3) % 5), 150 + 35 * ((s * 3 + i * 5 + 2) % 5))
        T = (round((211 + 47 * ((s + 2 * i) % 5) + 13 * i) / speed), round((257 + 53 * ((s * 2 + i) % 5) + 17 * i) / speed))
        out.append(dict(k=k, oct=o, seed=s, A=A, T=T))
    return out


DEFAULT_LAYERS = ((2, 4, 10), (3, 4, 15), (4, 5, 27), (8, 4, 3))

PRESETS = {
    "clouds": dict(
        width=1400, box=(0, 0.02, 1, 0.40), flips="h",
        layers=[dict(k=2, oct=5, seed=3, A=(260, 50), T=(190, 410)), dict(k=3, oct=3, seed=8, A=(180, 120), T=(260, 330)),
                dict(k=4, oct=5, seed=21, A=(300, 60), T=(150, 370)), dict(k=8, oct=4, seed=5, A=(300, 90), T=(120, 290))],
        source=dict(kind="jpg", title="kloofendal_48d_partly_cloudy_puresky", licence="CC0", by="Poly Haven",
                    page="https://polyhaven.com/a/kloofendal_48d_partly_cloudy_puresky",
                    url="https://dl.polyhaven.org/file/ph-assets/HDRIs/extra/Tonemapped%20JPG/kloofendal_48d_partly_cloudy_puresky.jpg")),
    "nebula": dict(
        width=700, box=(0.05, 0.05, 0.95, 0.95), flips="hvr",
        layers=layers((2, 5, 4), (3, 4, 9), (4, 5, 17), (10, 4, 2), speed=0.8),
        source=dict(kind="jpg", title="Chaos at the Heart of Orion (PIA01322)", licence="Public domain",
                    by="NASA/JPL-Caltech/STScI", page="https://images.nasa.gov/details/PIA01322",
                    url="https://images-assets.nasa.gov/image/PIA01322/PIA01322~large.jpg")),
    "marble": dict(
        width=560, flips="hvr", ridge=True,
        layers=layers((2, 4, 6), (3, 4, 12), (3, 5, 19), (12, 3, 7), speed=0.6),
        source=dict(kind="ambientcg", title="Marble014", licence="CC0", by="ambientCG",
                    page="https://ambientcg.com/a/Marble014", url="https://ambientcg.com/get?file=Marble014_1K-JPG.zip")),
    "ink": dict(
        width=620, box=(0.05, 0.10, 0.75, 0.85), flips="h", prep="ink", soften=1.6, calm=2.0,
        layers=layers(((1.5, 3), 5, 14), ((2, 3), 3, 5), ((2, 5), 4, 23), ((6, 9), 2, 9), speed=0.8),
        source=dict(kind="jpg", title="Landscape Ink-Play, Fang Congyi, 1300s (1982.34)", licence="CC0",
                    by="Cleveland Museum of Art Open Access", page="https://clevelandart.org/art/1982.34",
                    url="https://openaccess-cdn.clevelandart.org/1982.34/1982.34_print.jpg")),
    "onyx": dict(
        width=560, flips="hvr", tn=17,
        layers=layers((2, 3, 2), (2, 4, 13), (3, 4, 29), (6, 4, 8), speed=0.6),
        source=dict(kind="ambientcg", title="Onyx011", licence="CC0", by="ambientCG",
                    page="https://ambientcg.com/a/Onyx011", url="https://ambientcg.com/get?file=Onyx011_1K-JPG.zip")),
    "lava": dict(
        width=560, flips="hvr",
        layers=layers((2, 4, 10), (3, 4, 15), (4, 5, 27), (8, 4, 3), speed=1.2),
        source=dict(kind="ambientcg", title="Lava004", licence="CC0", by="ambientCG",
                    page="https://ambientcg.com/a/Lava004", url="https://ambientcg.com/get?file=Lava004_1K-JPG.zip")),
    "rust": dict(
        width=640, flips="hvr",
        layers=layers((2, 5, 18), (3, 3, 6), (5, 5, 33), (20, 3, 1), speed=0.5),
        source=dict(kind="jpg", title="rusty_metal_02", licence="CC0", by="Poly Haven",
                    page="https://polyhaven.com/a/rusty_metal_02",
                    url="https://dl.polyhaven.org/file/ph-assets/Textures/jpg/2k/rusty_metal_02/rusty_metal_02_diff_2k.jpg")),
    # trained on a photo of ice; the result reads as polished green stone, hence the name
    "jade": dict(
        width=560, flips="hvr", ridge=True,
        layers=layers((4, 3, 11), (3, 3, 16), (6, 4, 31), (12, 3, 4), speed=0.6),
        source=dict(kind="ambientcg", title="Ice002", licence="CC0", by="ambientCG",
                    page="https://ambientcg.com/a/Ice002", url="https://ambientcg.com/get?file=Ice002_1K-JPG.zip")),
}
