# nabta-park-vision

Video → depth / flow / point-cloud analysis toolkit from the **nabta**
wellness park entry to the [Dubai Municipality AI Park design
challenge](https://aipark.dm.gov.ae/ai-competition).

Feed it one continuous orbit video of a scene and it produces a suite of
11 computer-vision visualizations — monocular depth, colored 3D point
clouds, dense and sparse optical flow, feature trails, motion energy,
long exposure, slit-scan, neon edges, and palette segmentation.

![Point cloud reconstructed from a single generated video frame](examples/room-08/02-pointcloud-a.png)

*Point cloud of "room 08" of the nabta park, back-projected from a
Depth-Anything-V2 depth map of a single frame of generated video.*

## Usage

```bash
pip install -r requirements.txt

# 8 pure-CV visuals (04-11), no API key needed:
python -m park_vision path/to/video.mp4 -o outdir

# all 11 (adds 01-depth + 02/03 point-cloud orbits via Replicate):
export REPLICATE_API_TOKEN=r8_...   # https://replicate.com/account/api-tokens
python -m park_vision path/to/video.mp4 -o outdir
```

`REPLICATE_API_TOKEN` is read from the environment only — it is never
stored in this repo. Without it the depth visuals are skipped
gracefully and everything else still runs.

## Pipeline

```
                       ┌──────────────────────────────────────────────┐
 splat-shoot rules ──► │ generated orbit video  room-NN.mp4 (Kling)   │
 (docs/SPLAT_RULES.md) │ seg1 ─► seg2 ─► seg3   (overlapping, 1 seed) │
                       └───────────────────┬──────────────────────────┘
                                           │ sample 90 frames
                                           ▼
                       ┌──────────────────────────────────────────────┐
                       │              park_vision CLI                 │
                       ├──────────────────────┬───────────────────────┤
                       │ depth.py (token)     │ viz.py (no token)     │
                       │  Replicate           │  04 optical flow HSV  │
                       │  Depth-Anything-V2   │  05 flow vector field │
                       │   ├─ 01 depth map    │  06 feature trails    │
                       │   └─ back-project    │  07 motion energy     │
                       │      ├─ 02 cloud a   │  08 long exposure     │
                       │      └─ 03 cloud b   │  09 slit-scan (x-t)   │
                       │                      │  10 neon edges        │
                       │                      │  11 k-means segments  │
                       └──────────────────────┴───────────────────────┘
                                           │
                                           ▼
                              outdir/01..11-*.png
```

## Example: room 08

Real output from the competition entry. Source video
(`room-08.mp4`, ~7.5 MB) is not committed — videos are excluded by
`.gitignore`; it lives with the entry's splat footage and is
regenerated from the [splat-shoot rules](docs/SPLAT_RULES.md) plus the
review collage below.

![Review collage of the room-08 orbit](examples/room-08-collage.jpg)

| # | Visual | Preview |
|---|--------|---------|
| 01 | Depth map (Depth-Anything-V2, magma) | ![depth](examples/room-08/01-depth.png) |
| 02 | Point cloud, orbit A | ![pointcloud a](examples/room-08/02-pointcloud-a.png) |
| 03 | Point cloud, orbit B | *second camera orbit of the same cloud — run with `REPLICATE_API_TOKEN` to reproduce* |
| 04 | Dense optical flow (HSV: hue=direction, value=magnitude) | ![optical flow](examples/room-08/04-optical-flow.png) |
| 05 | Flow vector field | ![flow field](examples/room-08/05-flow-field.png) |
| 06 | Lucas-Kanade feature trails (~50 frames) | ![feature trails](examples/room-08/06-feature-trails.png) |
| 07 | Motion-energy heatmap | ![motion energy](examples/room-08/07-motion-energy.png) |
| 08 | Long exposure (temporal mean) | ![long exposure](examples/room-08/08-long-exposure.png) |
| 09 | Slit-scan (x-t) | ![slitscan](examples/room-08/09-slitscan.png) |
| 10 | Neon edges (Canny on nabta ink) | ![neon edges](examples/room-08/10-neon-edges.png) |
| 11 | K-means segmentation, nabta palette | ![segmentation](examples/room-08/11-segmentation.png) |

## Splat-shoot rules (summary)

The input footage is generated video that must behave like real capture.
Full rules with rationale in [docs/SPLAT_RULES.md](docs/SPLAT_RULES.md):

1. **One continuous camera path** — a single slow orbit, no cuts.
2. **Continuous overlapping segments** — each segment starts from the
   last frame of the previous one.
3. **Locked seed** — one generation seed per room, all segments.
4. **Slow motion only** — walking-pace parallax, no fast pans.
5. **Constant lighting** — no flicker, ramps, or time-of-day drift.
6. **Constant focal length** — no zoom or lens breathing.
7. **Static scene** — all apparent motion must be camera parallax.
8. **Collage review** — tile sampled frames into a collage and inspect
   for drift/seams before a room is accepted.

## Limitations

- **Monocular depth is relative, not metric.** Depth-Anything-V2 gives
  per-frame relative depth; the point clouds use an arbitrary scale and
  a made-up intrinsic. No measurements should be read off them.
- **Generated video is not multi-view consistent.** Frames come from a
  video model, not a real camera in a real room, so geometry can subtly
  differ between viewpoints. This toolkit visualizes the footage; it is
  not a substitute for true multi-view reconstruction (SfM / Gaussian
  splatting) on real capture.
- Flow/trail visuals assume the splat-shoot rules were followed; footage
  with cuts, moving subjects, or lighting drift will produce misleading
  motion visuals.

## License

[MIT](LICENSE)
