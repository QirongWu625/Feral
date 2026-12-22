"""Headless browser helpers (Playwright): render an SVG to a numpy array, measure frame rate.

The browser already installed on the machine is used: channel "chrome" by default, "msedge" also works.
"""
import base64
import io
import pathlib
import tempfile
import time

import numpy as np
from PIL import Image
from playwright.sync_api import sync_playwright


class Browser:
    def __init__(self, channel="chrome", gpu=True):
        self.p = sync_playwright().start()
        args = ["--force-color-profile=srgb"] + (["--enable-gpu", "--ignore-gpu-blocklist"] if gpu else ["--disable-gpu"])
        self.b = self.p.chromium.launch(channel=channel, headless=True, args=args)
        self.version = self.b.version
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = pathlib.Path(self._tmp.name)

    def close(self):
        self.b.close()
        self.p.stop()
        self._tmp.cleanup()

    def page(self, w, h, dpr=1.0):
        return self.b.new_page(viewport={"width": w, "height": h}, device_scale_factor=dpr)

    @staticmethod
    def _shot(pg):
        return np.asarray(Image.open(io.BytesIO(pg.screenshot())).convert("RGB"))

    def shot_doc(self, svg, px, dpr=1.0, t=None):
        """Open SVG text as a document px x px CSS pixels large; with t, pause its animation at t seconds.
        Returns an (H, W, 3) uint8 array."""
        f = self.tmp / "doc.svg"
        f.write_text(svg, encoding="utf8")
        pg = self.page(px, px, dpr)
        pg.goto(f.as_uri())
        if t is not None:
            pg.evaluate("t=>{const s=document.documentElement;s.pauseAnimations();s.setCurrentTime(t)}", t)
        pg.wait_for_timeout(150)
        a = self._shot(pg)
        pg.close()
        return a

    def shot_img(self, svgs, px, dpr=1.0, times=(0,)):
        """Show SVG texts side by side as <img> elements, running in real time.
        Returns {seconds since load: array} for each of `times`."""
        uris = ["data:image/svg+xml;base64," + base64.b64encode(s.encode("utf8")).decode() for s in svgs]
        html = "<!DOCTYPE html><body style='margin:0;background:#000;display:flex'>" + "".join(
            f"<img src='{u}' style='width:{px}px;height:{px}px;display:block'>" for u in uris)
        f = self.tmp / "img.html"
        f.write_text(html, encoding="utf8")
        pg = self.page(px * len(svgs), px, dpr)
        t0 = time.time()
        pg.goto(f.as_uri())
        out = {}
        for t in times:
            pg.wait_for_timeout(max(300, (t - (time.time() - t0)) * 1000))
            out[t] = self._shot(pg)
        pg.close()
        return out

    def fps(self, svg, px, dpr=1.0, secs=4.0):
        """Frames per second with the SVG animating at px x px, counted with requestAnimationFrame.
        The script is in the measuring page only, never in the SVG."""
        html = f"<!DOCTYPE html><body style='margin:0;background:#000'><div style='width:{px}px;height:{px}px'>{svg}</div>"
        f = self.tmp / "fps.html"
        f.write_text(html, encoding="utf8")
        pg = self.page(px, px, dpr)
        pg.goto(f.as_uri())
        pg.evaluate("()=>{const s=document.querySelector('svg');s.setAttribute('width','100%');s.setAttribute('height','100%')}")
        pg.wait_for_timeout(500)
        r = pg.evaluate("""secs=>new Promise(res=>{let n=0,t0=performance.now();
            function f(t){n++;if(t-t0>=secs*1000)res(n*1000/(t-t0));else requestAnimationFrame(f)}
            requestAnimationFrame(f)})""", secs)
        pg.close()
        return r
