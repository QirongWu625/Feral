"""How large is the same picture as a video loop? Records a texture from the browser and encodes it.

    python scripts/video_size.py textures/lava.svg [seconds] [fps]      (needs ffmpeg on the PATH)

Frames are taken from the browser with the animation paused at exact times, so the recording is what the
SVG really shows. Prints the size of the SVG and of 512 px H.264, VP9 and GIF encodings of the recording.
"""
import pathlib
import subprocess
import sys
import tempfile

from PIL import Image

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from feral.browser import Browser  # noqa: E402


def main():
    svg_path = pathlib.Path(sys.argv[1])
    seconds = float(sys.argv[2]) if len(sys.argv) > 2 else 10.0
    fps = int(sys.argv[3]) if len(sys.argv) > 3 else 30
    svg = svg_path.read_text(encoding="utf8")
    b = Browser()
    with tempfile.TemporaryDirectory() as d:
        d = pathlib.Path(d)
        for i in range(int(seconds * fps)):
            Image.fromarray(b.shot_doc(svg, 512, t=i / fps)).save(d / f"{i:05d}.png")
        b.close()
        src = ["ffmpeg", "-loglevel", "error", "-y", "-framerate", str(fps), "-i", str(d / "%05d.png")]
        jobs = {"H.264 mp4 (crf 23)": ("a.mp4", ["-c:v", "libx264", "-crf", "23", "-pix_fmt", "yuv420p"]),
                "VP9 webm (crf 32)": ("a.webm", ["-c:v", "libvpx-vp9", "-crf", "32", "-b:v", "0"]),
                "GIF (256 colours)": ("a.gif", ["-vf", "split[a][b];[a]palettegen[p];[b][p]paletteuse"])}
        print(f"{svg_path.name}: {svg_path.stat().st_size:,} bytes, runs indefinitely")
        print(f"the same picture as a {seconds:g} s loop, 512 px, {fps} frames per second:")
        for label, (name, args) in jobs.items():
            subprocess.run(src + args + [str(d / name)], check=True)
            size = (d / name).stat().st_size
            print(f"  {label:20s} {size:>10,} bytes  ({size / svg_path.stat().st_size:.0f}x)")


if __name__ == "__main__":
    main()
