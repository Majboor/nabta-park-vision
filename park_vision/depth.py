"""Depth estimation via Replicate Depth-Anything-V2 + point-cloud renders.

Visuals 01 (colorized depth map) and 02/03 (two point-cloud orbits).

Requires the REPLICATE_API_TOKEN environment variable:
    export REPLICATE_API_TOKEN=r8_...
The token is never stored in this repo; without it, park_vision skips
these three visuals and still produces 04-11.
"""
from __future__ import annotations

import json
import os
import pathlib
import tempfile
import time
import urllib.request

import cv2
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

API = "https://api.replicate.com/v1"
MODEL = "chenxwh/depth-anything-v2"


def _token() -> str:
    tok = os.environ.get("REPLICATE_API_TOKEN")
    if not tok:
        raise RuntimeError("REPLICATE_API_TOKEN is not set")
    return tok


def _req(method: str, url: str, data=None, headers=None, raw=False):
    h = {"Authorization": f"Bearer {_token()}", "User-Agent": "park-vision/0.1"}
    if headers:
        h.update(headers)
    body = None
    if data is not None and not raw:
        body = json.dumps(data).encode()
        h["Content-Type"] = "application/json"
    elif raw:
        body = data
    r = urllib.request.Request(url, data=body, headers=h, method=method)
    with urllib.request.urlopen(r, timeout=120) as resp:
        return json.loads(resp.read())


def _upload(path: pathlib.Path) -> str:
    boundary = "----parkvision" + str(int(time.time() * 1_000_000))
    body = (
        f"--{boundary}\r\nContent-Disposition: form-data; "
        f'name="content"; filename="{path.name}"\r\n'
        f"Content-Type: image/png\r\n\r\n"
    ).encode() + path.read_bytes() + f"\r\n--{boundary}--\r\n".encode()
    return _req(
        "POST",
        f"{API}/files",
        data=body,
        raw=True,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
    )["urls"]["get"]


def depth_map(frame: np.ndarray) -> np.ndarray | None:
    """Run Depth-Anything-V2 on one BGR frame; return normalized [0,1] depth."""
    H, W = frame.shape[:2]
    try:
        version = _req("GET", f"{API}/models/{MODEL}")["latest_version"]["id"]
        with tempfile.TemporaryDirectory() as td:
            p = pathlib.Path(td) / "frame.png"
            cv2.imwrite(str(p), frame)
            url = _upload(p)
        pred = _req(
            "POST", f"{API}/predictions",
            {"version": version, "input": {"image": url}},
        )
        while pred["status"] not in ("succeeded", "failed", "canceled"):
            time.sleep(6)
            pred = _req("GET", f"{API}/predictions/{pred['id']}")
        if pred["status"] != "succeeded":
            return None
        urls: list[str] = []

        def walk(o):
            if isinstance(o, str) and o.startswith("http"):
                urls.append(o)
            elif isinstance(o, dict):
                for v in o.values():
                    walk(v)
            elif isinstance(o, list):
                for v in o:
                    walk(v)

        walk(pred["output"])
        if not urls:
            return None
        r = urllib.request.Request(urls[-1], headers={"User-Agent": "park-vision/0.1"})
        with urllib.request.urlopen(r, timeout=120) as resp:
            buf = np.frombuffer(resp.read(), np.uint8)
        dm = cv2.imdecode(buf, cv2.IMREAD_UNCHANGED)
        if dm is None:
            return None
        if dm.ndim == 3:
            dm = cv2.cvtColor(dm, cv2.COLOR_BGR2GRAY)
        dm = cv2.resize(dm, (W, H)).astype(np.float32)
        return (dm - dm.min()) / max(1e-6, dm.max() - dm.min())
    except Exception as e:  # network / API failures degrade gracefully
        print(f"[park_vision] depth error: {e}")
        return None


def pointcloud_renders(frame: np.ndarray, depth: np.ndarray, outdir: pathlib.Path):
    """02/03: back-project the depth map and render two scatter orbits."""
    H, W = frame.shape[:2]
    step = 6
    ys, xs = np.mgrid[0:H:step, 0:W:step]
    z = depth[::step, ::step]
    cols = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)[::step, ::step].reshape(-1, 3) / 255.0
    X = (xs - W / 2).ravel()
    Y = -(ys - H / 2).ravel()
    Z = (z * 400).ravel()
    for tag, (elev, azim) in {
        "02-pointcloud-a": (18, -55),
        "03-pointcloud-b": (35, 25),
    }.items():
        fig = plt.figure(figsize=(12.8, 7.2), facecolor="#141b12")
        ax = fig.add_subplot(111, projection="3d", facecolor="#141b12")
        ax.scatter(X, Z, Y, c=cols, s=1.1, depthshade=False)
        ax.view_init(elev=elev, azim=azim)
        ax.set_axis_off()
        fig.subplots_adjust(0, 0, 1, 1)
        fig.savefig(outdir / f"{tag}.png", dpi=100)
        plt.close(fig)


def run(frames, outdir: pathlib.Path) -> None:
    """Produce 01-depth.png and the two point-cloud renders."""
    mid = frames[len(frames) // 2]
    dm = depth_map(mid)
    if dm is None:
        print("[park_vision] depth unavailable; skipping visuals 01-03")
        return
    cv2.imwrite(
        str(outdir / "01-depth.png"),
        cv2.applyColorMap((dm * 255).astype(np.uint8), cv2.COLORMAP_MAGMA),
    )
    print("[park_vision] wrote 01-depth.png")
    pointcloud_renders(mid, dm, outdir)
    print("[park_vision] wrote 02-pointcloud-a.png, 03-pointcloud-b.png")
