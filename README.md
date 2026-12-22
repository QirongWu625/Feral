<p align="center">
  <a href="https://qirongwu625.github.io/feral/"><img src="assets/banner.svg" width="100%" alt="FERAL, the letters filled with moving lava. Images that paint themselves."></a>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/one_texture-about_6_KB-b8431f?style=flat-square&labelColor=14161b&color=b8431f" alt="one texture: about 6 KB">
  <img src="https://img.shields.io/badge/JavaScript-0_lines-b8431f?style=flat-square&labelColor=14161b&color=b8431f" alt="JavaScript: 0 lines">
  <img src="https://img.shields.io/badge/trained_parameters-233-b8431f?style=flat-square&labelColor=14161b&color=b8431f" alt="trained parameters: 233">
  <img src="https://img.shields.io/badge/licence-MIT_+_CC0-b8431f?style=flat-square&labelColor=14161b&color=b8431f" alt="licence: MIT + CC0">
</p>

<p align="center">
  <a href="https://qirongwu625.github.io/feral/"><b>Live demos</b></a> &nbsp;·&nbsp;
  <a href="#how-a-picture-is-computed">How it works</a> &nbsp;·&nbsp;
  <a href="#train-your-own">Train your own</a> &nbsp;·&nbsp;
  <a href="#limitations">Limitations</a>
</p>

<p align="center">
  Feral treats SVG filter primitives (<code>feTurbulence</code>, <code>feColorMatrix</code>, ...; <code>fe</code> is their prefix) as the layers of a very small
  neural network: about 230 numbers, trained by gradient descent to turn the format's built-in noise into lava, marble, ink or clouds.
  The trained numbers are written back as attributes of an ordinary <code>.svg</code> file, so a browser that draws the image is running
  the network, with no JavaScript, no WebGL and no video.
</p>

<table align="center">
  <tr>
    <td align="center" width="33%"><a href="textures/lava.svg"><img src="textures/lava.svg" width="240" height="240" alt="lava texture, animated"></a><br><b>lava</b><br><sub>233 parameters<br>6,371 bytes</sub></td>
    <td align="center" width="33%"><a href="textures/clouds.svg"><img src="textures/clouds.svg" width="240" height="240" alt="clouds texture, animated"></a><br><b>clouds</b><br><sub>233 parameters<br>6,398 bytes</sub></td>
    <td align="center" width="33%"><a href="textures/marble.svg"><img src="textures/marble.svg" width="240" height="240" alt="marble texture, animated"></a><br><b>marble</b><br><sub>233 parameters<br>6,366 bytes</sub></td>
  </tr>
  <tr>
    <td align="center" width="33%"><a href="textures/ink.svg"><img src="textures/ink.svg" width="240" height="240" alt="ink texture, animated"></a><br><b>ink</b><br><sub>233 parameters<br>6,412 bytes</sub></td>
    <td align="center" width="33%"><a href="textures/jade.svg"><img src="textures/jade.svg" width="240" height="240" alt="jade texture, animated"></a><br><b>jade</b><br><sub>233 parameters<br>6,372 bytes</sub></td>
    <td align="center" width="33%"><a href="textures/onyx.svg"><img src="textures/onyx.svg" width="240" height="240" alt="onyx texture, animated"></a><br><b>onyx</b><br><sub>281 parameters<br>6,685 bytes</sub></td>
  </tr>
  <tr>
    <td align="center" width="33%"><a href="textures/rust.svg"><img src="textures/rust.svg" width="240" height="240" alt="rust texture, animated"></a><br><b>rust</b><br><sub>233 parameters<br>6,419 bytes</sub></td>
    <td align="center" width="33%"><a href="textures/nebula.svg"><img src="textures/nebula.svg" width="240" height="240" alt="nebula texture, animated"></a><br><b>nebula</b><br><sub>233 parameters<br>6,382 bytes</sub></td>
    <td align="center" width="33%"><a href="textures/creatures.svg"><img src="textures/creatures.svg" width="240" height="240" alt="creatures texture, animated"></a><br><b>creatures</b><br><sub>152 parameters<br>10,498 bytes</sub></td>
  </tr>
</table>

<p align="center"><sub><i>These are nine plain image files, drawn live by your browser. Nothing on this page runs a script.</i></sub></p>

## Why

- **It works wherever an image works.** `<img>`, CSS `background`, `background-clip: text`,
  and Markdown images where the host serves SVG as it is. See the [live demos](https://qirongwu625.github.io/feral/).
- **A few KB instead of a video loop.** About 6.4 KB raw, 1.9 KB gzipped, against 1.2 MB for ten seconds
  of H.264.
- **It does not reach the end of a loop.** There is no clip to restart, so no seam.
- **Resolution independent.** The picture is computed at whatever size it is shown: a 32 px avatar and a
  4K background are the same file.
- **No script.** It survives content policies that forbid JavaScript, and it cannot break when a bundle
  fails to load.

## Use a texture

The files in [`textures/`](textures) are CC0. Copy one and point at it:

```html
<img src="lava.svg" width="512" height="512" alt="">
```

```css
.hero  { background: url(lava.svg) center / cover; }
.title { background: url(lava.svg) center / cover;
         -webkit-background-clip: text; background-clip: text; color: transparent; }
```

For visitors who ask for reduced motion, serve a frozen copy (still an SVG, about 4 KB):

```sh
python -m feral.export textures/lava.svg --freeze 15 --out lava-still.svg
```

```html
<picture>
  <source media="(prefers-reduced-motion: reduce)" srcset="lava-still.svg">
  <img src="lava.svg" alt="">
</picture>
```

## Demos

Five pages, plain HTML and CSS with no script, live at **<https://qirongwu625.github.io/feral/>**.
The source is in [`docs/`](docs); it also works opened from disk.

| page | shows |
| --- | --- |
| [index](https://qirongwu625.github.io/feral/index.html) | every texture with its parameter count, primitive count and size |
| [materials](https://qirongwu625.github.io/feral/materials.html) | a button, a card, a headline and a sidebar, each textured with one CSS rule |
| [avatars](https://qirongwu625.github.io/feral/avatars.html) | sixteen changing avatars cut from one 10 KB file with `background-position` |
| [any size](https://qirongwu625.github.io/feral/any-size.html) | one file at 32 px, 256 px and full width |
| [weight](https://qirongwu625.github.io/feral/weight.html) | a page that states its own total size in bytes |

## Numbers

Measured on the files in [`textures/`](textures), in headless Chrome 159 on a desktop GPU (RTX 4080 SUPER).
Raw output is in [`assets/measurements.json`](assets/measurements.json); reproduce it with
`python -m feral.verify "textures/*.svg" --full`.

| texture | trained parameters | filter primitives | bytes | gzipped | frames/s at 512 px | frames/s at 1024 px | browser vs simulator | repeats after |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [lava](textures/lava.svg) | 233 | 30 | 6,371 | 1,939 | 119 | 61 | 0.995 | 5.8 billion years |
| [clouds](textures/clouds.svg) | 233 | 30 | 6,398 | 1,932 | 111 | 45 | 0.999 | 2,270 years |
| [marble](textures/marble.svg) | 233 | 30 | 6,366 | 1,928 | 120 | 59 | 0.932 | 7.9 billion years |
| [ink](textures/ink.svg) | 233 | 30 | 6,412 | 1,970 | 114 | 48 | 0.993 | 17.6 billion years |
| [jade](textures/jade.svg) | 233 | 30 | 6,372 | 1,932 | 117 | 52 | 0.956 | 920 million years |
| [onyx](textures/onyx.svg) | 281 | 30 | 6,685 | 2,042 | 117 | 46 | 0.893 | 18.8 billion years |
| [rust](textures/rust.svg) | 233 | 30 | 6,419 | 1,955 | 120 | 54 | 0.991 | 490 million years |
| [nebula](textures/nebula.svg) | 233 | 30 | 6,382 | 1,947 | 120 | 47 | 0.991 | 27.3 billion years |
| [creatures](textures/creatures.svg) | 152 | 15 | 10,498 | 2,028 | 238 or more | 237 or more | 0.996 | 300 years |

- **frames/s** is counted with `requestAnimationFrame` in a measuring page (the SVG itself has no script).
  The counter seems to top out near 120 and 240 on this machine, so read the figures as "at least".
- **browser vs simulator** is the lowest correlation, over three animation times, between Chrome's rendering
  and the PyTorch simulation the texture was trained in (1 = identical).
- **repeats after** is the least common multiple of the drift periods in the file: each noise layer swings
  along x and along y with its own period of a few hundred seconds, and the whole picture only returns to
  the same state when all of them line up.

The same picture as a video, recorded from Chrome with `python scripts/video_size.py textures/lava.svg`:

| lava, 512 px | bytes | times the SVG |
| --- | ---: | ---: |
| `lava.svg`, runs indefinitely | 6,371 | 1 |
| 10 s loop, H.264 (crf 23) | 1,238,055 | 194 |
| 10 s loop, VP9 (crf 32) | 6,075,646 | 954 |
| 10 s loop, GIF | 54,705,893 | 8,587 |

## How a picture is computed

```mermaid
flowchart LR
  L1([noise 1]) & L2([noise 2]) --> W1[mix]
  L3([noise 3]) --> D1[warp]
  W1 -. map .-> D1
  D1 & L2 --> W2[mix]
  L4([noise 4]) --> D2[warp]
  W2 -. map .-> D2
  D1 & D2 --> M[mix]
  M --> D3[warp]
  W1 -. map .-> D3
```

The last warp is then finished into a picture:

```mermaid
flowchart LR
  D3[warp] --> B1[blur]
  D3 & B1 --> E1[mix]
  E1 --> T1[/curve/]
  T1 --> B2[blur]
  T1 --> OF[offset]
  T1 & OF --> E2[mix]
  E2 & B2 --> E3[mix]
  L4([noise 4]) & E3 --> E4[mix]
  E4 --> OUT[/palette curve/]
  OUT --> P((picture))
```

| in the diagram | SVG primitive | what is trained |
| --- | --- | --- |
| noise | `feTurbulence` + `feColorMatrix` | a 3 x 4 matrix and offsets that turn raw noise into a useful signal |
| mix | `feComposite operator="arithmetic"` + `feColorMatrix` | `k1*a*b + k2*a + k3*b + k4` (the only multiplication available), then a 3 x 3 matrix and offsets |
| warp | `feDisplacementMap` | how far one image is pushed around by another |
| blur | `feGaussianBlur` | the radius |
| offset | `feOffset` | the distance |
| curve | `feComponentTransfer`, table functions | a 9-point curve per colour channel: the nonlinearity |

The graph is fixed ([`feral/network.py`](feral/network.py), `default_graph`); only the numbers differ
between lava and marble.

## How the numbers are found

```mermaid
flowchart LR
  PH[one exemplar photo] --> CR[random crops]
  PORT[feTurbulence, ported to PyTorch] --> SIM[simulator: every primitive,<br>clamped and rounded to 8 bits]
  SIM --> OUT[simulated picture]
  SIM --> NEXT[the same moment,<br>layers moved by up to 1 px]
  CR --> LOSS{{texture loss:<br>VGG features, pixel patches, colour}}
  OUT --> LOSS
  OUT --> CALM{{anti-flicker term}}
  NEXT --> CALM
  LOSS --> ADAM[Adam, 1000 steps]
  CALM --> ADAM
  ADAM -- updates 233 numbers --> SIM
  SIM --> SVG[export .svg]
  SVG --> CHK[headless Chrome,<br>paused at fixed times]
  CHK --> CMP{compare with<br>the simulator}
```

The photo is never copied. The loss compares distributions of features, not positions, so the result is
new material with the same statistics.

## Anatomy of a file

[`textures/marble.svg`](textures/marble.svg), reflowed, with comments added and long runs cut at `...`.
Nothing else is in the file.

```xml
<!-- the picture lives far from the origin on purpose; see "sub-pixel drift" below -->
<svg xmlns="http://www.w3.org/2000/svg" viewBox="20000 14000 512 512" width="512" height="512"
     preserveAspectRatio="xMidYMid slice">
<filter id="f" filterUnits="userSpaceOnUse" x="19920" y="13920" width="672" height="672"
        color-interpolation-filters="sRGB">

  <!-- noise layer 1 of 4. The two <animate> elements swing its frequency by about 1 percent,
       x and y on different clocks (430 s and 605 s), started out of step by a negative begin -->
  <feTurbulence type="fractalNoise" baseFrequency="0.00390625 0.00390625" numOctaves="4" seed="6">
    <animate attributeName="baseFrequency" additive="sum"
             values="-4.2425701e-05 0;4.2425701e-05 0;-4.2425701e-05 0" dur="430s" begin="-304.52746s"
             keyTimes="0;0.5;1" calcMode="spline" keySplines="0.37 0 0.63 1;0.37 0 0.63 1"
             repeatCount="indefinite"/>
    <animate attributeName="baseFrequency" additive="sum"
             values="0 -4.1101115e-05;0 4.1101115e-05;0 -4.1101115e-05" dur="605s" begin="-364.08658s" .../>
  </feTurbulence>

  <!-- 15 trained numbers: a linear layer on the noise's R, G, B and A -->
  <feColorMatrix values="3.9496 -0.3786 -1.8641 0.3426 -1.0389  -0.448 2.2967 0.6494 1.0463 -0.1173
                         -0.8193 -0.7322 2.0957 -0.1676 -0.8549  0 0 0 0 1" result="L1"/>

  ... three more noise layers: L2, L3, L4 ...

  <!-- "mix": the multiplication, then a 3 x 3 linear layer -->
  <feComposite operator="arithmetic" in="L1" in2="L2" k1="..." k2="..." k3="..." k4="..." result="w1a"/>
  <feColorMatrix in="w1a" values="..." result="w1"/>

  <!-- "warp": L3 is pushed around by w1; the trained number is the distance -->
  <feDisplacementMap in="L3" in2="w1" scale="..." xChannelSelector="R" yChannelSelector="G" result="d1"/>

  ... 18 more primitives ...

  <!-- the last curve maps a grey field to colours that started as the exemplar's own palette -->
  <feComponentTransfer in="e4" result="out">
    <feFuncR type="table" tableValues="..."/> <feFuncG .../> <feFuncB .../>
  </feComponentTransfer>
</filter>
<rect x="20000" y="14000" width="512" height="512" filter="url(#f)"/>
</svg>
```

Because every trained number is an attribute, the file is also the checkpoint:
`feral.export.from_svg` parses a texture back into the network, and exporting that network again gives
the same bytes.

## What had to be solved

**Everything is 8 bits, after every step.** A browser clamps the output of each filter primitive to 0..1
and stores it in 8 bits. A network trained in floating point learns to rely on values that do not survive
that. The simulator clamps and rounds after every primitive (with dither noise and a straight-through
gradient), and reproduces the premultiplied-alpha rounding of the noise itself.

**`feComposite` hides an alpha trap.** The arithmetic operator works on premultiplied colour: its alpha
becomes `k1+k2+k3+k4` and colour is clamped to it. Let the sum drift towards zero and the picture goes
black. The simulator models this, and a penalty keeps the sum above 0.6.

**Nothing may be measured in screen pixels.** `feConvolveMatrix` and the lighting primitives look at
neighbouring device pixels, so their result changes with image size and display scaling. They are not
used. Every length in a file is in the picture's own units. The same moment rendered at 1024 px and at
512 px correlates 0.936 to 0.9995 across the nine files (median 0.9985); at 1.5x display scaling, 0.949 to
0.9995.

**`feOffset` cannot move smoothly.** Chrome rounds its distance to whole device pixels, so animating it
gives visible steps. `python -m feral.check_subpixel` measures the difference from the unshifted picture:

| shift in device pixels | 0.25 | 0.5 | 0.75 | 1.0 | 1.5 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `feOffset` | 0.0 | 0.0 | 12.6 | 12.6 | 12.6 |
| `feDisplacementMap` by a flat colour | 0.0 | 12.6 | 17.6 | 17.6 | 26.9 |
| change of `baseFrequency`, far-off viewBox | 4.8 | 9.0 | 13.3 | 17.5 | 25.4 |

**Sub-pixel drift from a far-off viewBox.** Noise is a function of `position x frequency`. Put the picture
at x = 20000 instead of 0 and a change of frequency by one part in 20000 moves the noise by one unit, while
stretching it across the 512-unit picture by only 2.5 percent of that. `baseFrequency` can be animated
with plain `<animate>` and takes any real value, so the layers glide by fractions of a pixel per frame.
For the eight textures the measured change between consecutive frames at 60 per second is even to
within about 6 percent (`frame_step` in the measurements).

**An anti-flicker term.** A warp of a warp of noise amplifies tiny input motion into boiling. During
training each sample is rendered twice, the second time with every noise layer moved by up to one pixel,
and the difference between the two pictures is penalised.

**The palette comes from the photo.** The exemplar's pixels are sorted by brightness and averaged in nine
bands. Those nine colours initialise the final curve, and the last matrix is initialised to produce a
single grey field. The network starts as "some pattern in exactly the right colours" and spends its
training on the pattern.

**The noise is ported, not approximated.** [`feral/turbulence.py`](feral/turbulence.py) follows the
reference code in the SVG specification. Against Chrome it correlates 0.996 to 0.99996 on twelve test cases
(`python -m feral.check_turbulence`).

## Train your own

```sh
pip install -r requirements.txt
python -m feral.train --exemplar photo.jpg --out mytexture.svg
python -m feral.verify mytexture.svg
```

- Training takes about four minutes on the GPU above for the default 1000 steps. The first run downloads the
  VGG-19 weights (about 550 MB) into the torch cache. A CPU works but is slow.
- `mytexture.preview.png` shows simulated output above crops of the exemplar.
- `--width` sets how large the photo's detail appears, `--speed` how fast the layers drift, `--ridge`
  starts from a veined look, `--calm` weights the anti-flicker term. `python -m feral.train -h` lists all.
- `feral.verify` needs Chrome or Edge installed (`--channel msedge`); Playwright drives the installed
  browser, so `playwright install` is not needed.
- To retrain a shipped texture: `python scripts/fetch_exemplars.py marble`, then
  `python -m feral.train --preset marble --out marble.svg`.
- `python -m feral.creatures --out creatures.svg` trains the pixel-creature file, which uses a different
  graph, described at the top of [`feral/creatures.py`](feral/creatures.py).

```
feral/
  turbulence.py        feTurbulence, ported from the SVG specification
  network.py           the simulator: every primitive, differentiable, 8-bit
  export.py            network -> .svg, and .svg -> network
  loss.py              texture loss
  train.py             python -m feral.train
  creatures.py         the pixel-creature experiment
  presets.py           settings and exemplar sources of the shipped textures
  browser.py           headless browser helpers
  verify.py            python -m feral.verify
  check_turbulence.py  noise port vs browser
  check_subpixel.py    which primitives can move by less than a pixel
scripts/
  fetch_exemplars.py   download the exemplar photos
  build_docs.py        build docs/ and the contact sheet
  build_banner.py      build assets/banner.svg, the README banner
  shoot_docs.py        screenshot and check the demo pages
  video_size.py        size of the same picture as a video
textures/              the nine SVG files
docs/                  demo pages
```

## Limitations

- **Textures, not pictures of things.** The loss only knows statistics. It can make marble; it cannot make
  a cat. The creature file gets shapes from a hand-built displacement map, not from learning.
- **Tested in Chromium only.** Chrome 159 and Edge 159 on Windows give identical numbers. Firefox and
  Safari have not been tested; their filter engines and `<animate>` support for `baseFrequency` may differ.
- **Whether GitHub's README view shows the animation has not been verified** at the time of writing. The
  line under the images at the top is the test.
- **It starts from the same frame on every load.** An image cannot read a clock or a random seed.
- **Platforms that re-encode uploads flatten it.** Avatars and most social networks convert an upload to
  a static bitmap. The file must be served as SVG.
- **Every frame is computed.** About 30 filter passes per frame per texture. One or two large ones are
  cheap on a GPU; a page full of large ones is not, and phones have not been measured.
- **The simulator is close, not exact.** Correlation with Chrome is 0.89 to 0.999 depending on the file
  (lowest for onyx and marble, whose fine veins are sensitive to how the browser samples a displacement).
  What you train is not pixel-for-pixel what ships; check with `feral.verify`.
- **No pause control** inside the file. Use the `<picture>` pattern above for reduced motion.
- "jade" was trained on a photo of ice and did not come out looking like ice. It is named for what it
  looks like.

## Related work

- [brain.svg](https://github.com/so1ve/brain.svg) runs a 64-64-10 digit recogniser (4,810 parameters) in
  the browser's SVG filter engine, with JavaScript only to prepare the input and show the output.
- [fenet](https://github.com/fMindstormer/fenet) describes itself as a handwritten-digit recogniser that
  runs inside SVG filters without JavaScript. (Shares the `fe` pun; unrelated to this project.)
- Hand-tuned SVG filter art built on `feTurbulence` and `feDisplacementMap` (paper, water, clouds) is a
  long-standing craft.
- The loss follows neural texture synthesis (Gatys et al., 2015) and sliced-Wasserstein texture losses
  (Heitz et al., 2021).

The difference here: those projects use filters to recognise, or tune them by hand; this one trains them
by gradient descent to generate, with a simulator that matches the browser closely enough for the result
to be exported as a plain animated image.

## Credits and licences

Code: MIT. Texture files in `textures/` and `docs/textures/`: CC0. See [LICENSE](LICENSE).
Exemplar photographs are public domain or CC0 and are listed with their sources in [CREDITS.md](CREDITS.md);
they are downloaded on demand and are not part of this repository.

<details>
<summary>Static preview, for viewers that do not animate SVG</summary>
<br>
<p align="center"><img src="assets/contact.jpg" width="640" alt="one still frame of each of the nine textures"></p>
</details>
