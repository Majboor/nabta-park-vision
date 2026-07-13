"""CLI entry point.

Usage:
    python -m park_vision <video.mp4> -o outdir

Produces up to 11 visualizations:
    01 depth map + 02/03 point-cloud orbits (requires REPLICATE_API_TOKEN,
    Depth-Anything-V2 via Replicate; skipped gracefully when absent)
    04-11 pure OpenCV/numpy (always produced, no token needed)
"""
from __future__ import annotations

import argparse
import os
import pathlib
import sys

from . import viz


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        prog="python -m park_vision",
        description="Video -> depth / flow / point-cloud analysis suite.",
    )
    ap.add_argument("video", type=pathlib.Path, help="input video (e.g. orbit .mp4)")
    ap.add_argument(
        "-o", "--outdir", type=pathlib.Path, default=pathlib.Path("park_vision_out"),
        help="output directory for the PNG visualizations",
    )
    ap.add_argument(
        "-n", "--frames", type=int, default=90,
        help="number of frames to sample across the video (default 90)",
    )
    args = ap.parse_args(argv)

    if not args.video.exists():
        ap.error(f"video not found: {args.video}")
    args.outdir.mkdir(parents=True, exist_ok=True)

    frames = viz.grab_frames(args.video, args.frames)
    if len(frames) < 60:
        print(f"error: could not read enough frames from {args.video}", file=sys.stderr)
        return 1
    print(f"[park_vision] {args.video.name}: sampled {len(frames)} frames")

    # 01-03: depth + point clouds (optional, Replicate Depth-Anything-V2)
    if os.environ.get("REPLICATE_API_TOKEN"):
        try:
            from . import depth
        except ImportError:
            print("[park_vision] depth module unavailable; skipping visuals 01-03")
        else:
            depth.run(frames, args.outdir)
    else:
        print(
            "[park_vision] REPLICATE_API_TOKEN not set; "
            "skipping 01-depth and 02/03-pointcloud"
        )

    # 04-11: pure OpenCV/numpy
    for name, fn in viz.CV_VISUALS:
        fn(frames, args.outdir / name)
        print(f"[park_vision] wrote {name}")

    n = len(list(args.outdir.glob("*.png")))
    print(f"[park_vision] done: {n} visuals in {args.outdir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
