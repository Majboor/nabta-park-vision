"""Pure OpenCV/numpy visualizations (no API token required).

Every function takes the sampled frame stack and writes one PNG.
Numbering matches the full 11-visual suite; 01-03 (depth and the two
point-cloud orbits) live in park_vision.depth and need a Replicate token.
"""
from __future__ import annotations

import pathlib

import cv2
import numpy as np

INK = (31, 48, 34)  # BGR of #22301F (nabta ink green)
LEAF = (143, 203, 155)[::-1]  # BGR of nabta leaf green

# nabta palette for the segmentation visual (RGB -> BGR at use site)
SEG_PALETTE = np.array(
    [
        [34, 48, 31],
        [47, 107, 74],
        [169, 198, 160],
        [192, 90, 50],
        [78, 143, 168],
        [231, 220, 195],
    ],
    np.uint8,
)[:, ::-1]


def grab_frames(video: pathlib.Path, n: int = 90) -> list[np.ndarray]:
    """Sample n frames evenly across the video."""
    cap = cv2.VideoCapture(str(video))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total <= 0:
        cap.release()
        return []
    idxs = np.linspace(0, total - 2, n).astype(int)
    frames, j = [], 0
    for i in range(total):
        ok, f = cap.read()
        if not ok:
            break
        if j < len(idxs) and i == idxs[j]:
            frames.append(f)
            j += 1
    cap.release()
    return frames


def _gray(frame: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)


def save(path: pathlib.Path, img: np.ndarray) -> None:
    cv2.imwrite(str(path), img)


def optical_flow_hsv(frames, out: pathlib.Path) -> None:
    """04: dense Farneback flow, hue = direction, value = magnitude."""
    a, b = frames[40], frames[43]
    H, W = a.shape[:2]
    flow = cv2.calcOpticalFlowFarneback(
        _gray(a), _gray(b), None, 0.5, 3, 21, 3, 5, 1.2, 0
    )
    mag, ang = cv2.cartToPolar(flow[..., 0], flow[..., 1])
    hsv = np.zeros((H, W, 3), np.uint8)
    hsv[..., 0] = ang * 180 / np.pi / 2
    hsv[..., 1] = 255
    hsv[..., 2] = cv2.normalize(mag, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    save(out, cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR))


def flow_vector_field(frames, out: pathlib.Path) -> None:
    """05: sparse arrow field of the dense flow over a dimmed frame."""
    a, b = frames[40], frames[43]
    H, W = a.shape[:2]
    flow = cv2.calcOpticalFlowFarneback(
        _gray(a), _gray(b), None, 0.5, 3, 21, 3, 5, 1.2, 0
    )
    vf = (a * 0.45).astype(np.uint8)
    for y in range(0, H, 28):
        for x in range(0, W, 28):
            dx, dy = flow[y, x] * 4
            cv2.arrowedLine(
                vf, (x, y), (int(x + dx), int(y + dy)), LEAF, 1, cv2.LINE_AA,
                tipLength=0.3,
            )
    save(out, vf)


def feature_trails(frames, out: pathlib.Path) -> None:
    """06: Lucas-Kanade feature tracks accumulated over ~50 frames."""
    ft = (frames[0] * 0.35).astype(np.uint8)
    p0 = cv2.goodFeaturesToTrack(_gray(frames[0]), 400, 0.005, 8)
    prev, pts = _gray(frames[0]), p0
    rng = np.random.default_rng(7)
    colors = rng.integers(120, 255, (400, 3)).tolist()
    for f in frames[1:50]:
        gy = _gray(f)
        p1, st, _ = cv2.calcOpticalFlowPyrLK(
            prev, gy, pts, None, winSize=(21, 21), maxLevel=3
        )
        if p1 is None:
            break
        for i, (a, b, s) in enumerate(zip(pts, p1, st.ravel())):
            if s:
                cv2.line(
                    ft,
                    tuple(a.ravel().astype(int)),
                    tuple(b.ravel().astype(int)),
                    tuple(int(c) for c in colors[i % 400]),
                    1,
                    cv2.LINE_AA,
                )
        prev, pts = gy, p1[st.ravel() == 1].reshape(-1, 1, 2)
        if len(pts) < 30:
            break
    save(out, ft)


def motion_energy(frames, out: pathlib.Path) -> None:
    """07: accumulated frame-difference heatmap blended over the scene."""
    H, W = frames[0].shape[:2]
    acc = np.zeros((H, W), np.float32)
    for a, b in zip(frames[:-1], frames[1:]):
        acc += cv2.absdiff(_gray(a), _gray(b)).astype(np.float32)
    acc = cv2.normalize(acc, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    heat = cv2.applyColorMap(acc, cv2.COLORMAP_INFERNO)
    save(out, cv2.addWeighted(frames[45], 0.35, heat, 0.75, 0))


def long_exposure(frames, out: pathlib.Path) -> None:
    """08: temporal mean of all sampled frames."""
    save(out, np.mean(np.stack(frames), axis=0).astype(np.uint8))


def slitscan(frames, out: pathlib.Path) -> None:
    """09: x-t slit-scan; each column is sampled from a successive frame."""
    H, W = frames[0].shape[:2]
    col = np.stack(
        [f[:, int(W * i / len(frames))] for i, f in enumerate(frames)], axis=1
    )
    save(out, cv2.resize(col, (W, H)))


def neon_edges(frames, out: pathlib.Path) -> None:
    """10: Canny edges glowing on the nabta ink background."""
    mid = frames[len(frames) // 2]
    H, W = mid.shape[:2]
    e = cv2.Canny(_gray(mid), 60, 150)
    neon = np.zeros((H, W, 3), np.uint8)
    neon[:] = INK
    neon[e > 0] = LEAF
    neon = cv2.addWeighted(neon, 1.0, cv2.GaussianBlur(neon, (0, 0), 3), 0.8, 0)
    save(out, neon)


def segmentation(frames, out: pathlib.Path) -> None:
    """11: k-means color segmentation remapped to the nabta palette."""
    mid = frames[len(frames) // 2]
    H, W = mid.shape[:2]
    small = cv2.resize(mid, (W // 3, H // 3)).reshape(-1, 3).astype(np.float32)
    _c, labels, _centers = cv2.kmeans(
        small,
        6,
        None,
        (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 12, 1.0),
        2,
        cv2.KMEANS_PP_CENTERS,
    )
    seg = SEG_PALETTE[labels.ravel() % 6].reshape(H // 3, W // 3, 3)
    save(out, cv2.resize(seg, (W, H), interpolation=cv2.INTER_NEAREST))


# (number, filename, function) for the token-free visuals
CV_VISUALS = [
    ("04-optical-flow.png", optical_flow_hsv),
    ("05-flow-field.png", flow_vector_field),
    ("06-feature-trails.png", feature_trails),
    ("07-motion-energy.png", motion_energy),
    ("08-long-exposure.png", long_exposure),
    ("09-slitscan.png", slitscan),
    ("10-neon-edges.png", neon_edges),
    ("11-segmentation.png", segmentation),
]
