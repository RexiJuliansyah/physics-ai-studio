---
name: wgpu-ffmpeg-pipeline
description: Enforces coordinate conversion, offscreen wgpu RGBA buffer readback, audio event alignment, and deterministic FFmpeg 60 FPS MP4 export (16:9 and 9:16). Use when working on sim-render, shaders, or video export.
---

# WGPU & FFmpeg Export Standards

- Convert Rapier2D meters (Y-up) to screen pixels (Y-down) consistently via `PIXELS_PER_METER = 40.0`.
- Render offscreen texture at fixed 60 FPS steps (`1/60s` per frame), stripping `COPY_BYTES_PER_ROW_ALIGNMENT` row padding before writing to pipe.
- Pipe raw `rgba` bytes directly to `ffmpeg` stdin (`-f rawvideo -pix_fmt rgba -s WxH -r 60 -i -`).
- Support both 1920x1080 (16:9 Long-form) and 1080x1920 (9:16 Shorts) framing profiles.
- Validate exported MP4 integrity in integration tests using `ffprobe`.
