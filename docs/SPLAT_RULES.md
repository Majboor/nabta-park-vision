# Splat-Shoot Rules

How the orbit footage feeding this pipeline is generated. The goal is
video that *behaves* like a real camera move through a static scene, so
that depth estimation, optical flow, and feature tracking stay coherent
across the whole clip — the same discipline you would use when shooting
capture footage for a Gaussian-splat reconstruction, hence the name.

Each room is shot as a chain of generated video segments
(`room-NN-seg1.mp4`, `seg2`, `seg3`, ...) that are concatenated into one
continuous clip (`room-NN.mp4`).

## The 8 rules

1. **One continuous camera path.** A single slow orbit/dolly through the
   room. No cuts, no teleports, no camera shake. Downstream flow and
   tracking assume smooth ego-motion.

2. **Continuous overlapping segments.** Generated clips are short, so
   each segment must start exactly where the previous one ended: extract
   the last frame of segment *k* (`room-NN-segK-last.png`) and use it as
   the image-conditioning start frame for segment *k+1*. The overlap
   frame is the stitch point.

3. **Locked seed.** Use the same generation seed for every segment of a
   room. Different seeds drift in texture and micro-geometry, which reads
   as scene deformation to the CV pipeline.

4. **Slow motion only.** Prompt for slow, gentle camera movement. Fast
   pans blur frames, break Lucas-Kanade tracking, and alias the
   slit-scan. Target parallax of a walking pace, not a drone fly-through.

5. **Constant lighting.** No time-of-day changes, no flicker, no exposure
   ramps within or across segments. Lighting drift shows up as false
   motion energy and corrupts the long-exposure mean.

6. **Constant focal length.** No zooms, no lens breathing, no dolly-zoom
   effects. The point-cloud back-projection assumes a fixed (if unknown)
   intrinsic across the clip.

7. **Static scene.** Nothing in the room moves except the camera — no
   people, fans, foliage sway, or water ripple. All apparent motion must
   be parallax so that flow magnitude is a proxy for inverse depth.

8. **Collage review before acceptance.** After stitching, tile evenly
   sampled frames into a review collage (`room-NN-collage.jpg`) and
   inspect it for identity drift, lighting jumps, geometry warping, or
   seam artifacts at segment boundaries. A room is only accepted into the
   dataset when its collage passes; otherwise regenerate the offending
   segment with the same seed and start frame.

## Why it matters

The analysis suite (`python -m park_vision`) treats the clip as if it
were real capture footage. Every rule above removes one class of
confound: seams (2), texture drift (3), motion blur (4), photometric
noise (5, 6), and non-parallax motion (7). Rule 8 is the human gate that
catches what the prompts miss.
