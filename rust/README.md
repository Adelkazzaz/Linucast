# linucast-engine

The Rust engine: camera in, effects applied, virtual camera out. No Python, no
OpenCV, no C++.

```sh
cargo build --release -p linucast-engine
./target/release/linucast-engine --help
```

## Try it without a camera or a kernel module

```sh
# composite the built-in test pattern and write PNGs
linucast-engine --source test --sink png --png-dir /tmp/out --frames 30 --mask ellipse

# measure the compositor
linucast-engine --bench 300 --resolution 1280x720 --mode blur
```

## Use it for real

```sh
sudo modprobe v4l2loopback video_nr=10 card_label=LinucastCam exclusive_caps=1
linucast-engine --input /dev/video0 --output /dev/video10 --mode blur
```

Then pick "LinucastCam" in Zoom, Meet, Teams or Discord. If the device is not
listed, check `ls -l /dev/video10` and whether your user is in the `video` group.

## Status

Working and tested without hardware:

- V4L2 capture with format negotiation (YUYV, NV12, RGB24, BGR24, GREY)
- the compositor: subpixel crop and zoom, feathered alpha, temporal mask
  smoothing, blur / remove / replace
- a Kalman crop tracker that leads a moving face instead of trailing it
- frame pacing with drop accounting
- a synthetic source, PNG and file sinks, and a `REPORT` JSON line for tests
- 77 unit tests, including the V4L2 struct layout and ioctl numbers checked
  against the kernel headers

Not verified yet:

- **the virtual camera path**. The loopback writer is written to spec and
  unit-tested down to the ioctl numbers, but it has never run against a real
  `v4l2loopback` device, because neither development machine has one. CI has a
  device job (`ci/device-test.sh`) that loads the module and reads frames back
  with ffmpeg; until that job passes, treat camera output as untested.
- **performance on real hardware**. The numbers below are from a single shared
  vCPU, which is the worst case for a parallel pipeline.

## Performance (single vCPU, release build, 2026-12-22)

| Resolution | Mode | avg | p95 | stage breakdown |
|---|---|---|---|---|
| 1280x720 | blur | 34.5 ms | 36.1 ms | mask 12.4, blur 19.9, blend 2.1 |
| 1280x720 | blur, zoom 1.8 | 51.7 ms | 53.9 ms | |
| 1280x720 | remove | 15.0 ms | 16.2 ms | |
| 640x480 | blur | 12.1 ms | 14.1 ms | |
| 1920x1080 | blur | 97.3 ms | 101.5 ms | |

720p blur at 34.5 ms is a 29 fps ceiling on one core, which is not enough. The
hot spots are the blur (a downsample, three box passes at quarter resolution,
and a bilinear upsample) and the alpha path. Both are parallelised with rayon,
but this machine reports one vCPU so the parallel gain cannot be measured here.
The next step is precomputed integer sampling tables in the two bilinear loops,
which should cut both without changing the output.

## Inference

There is no model wired in yet. `MaskSource` is the seam, `crates/linucast-infer`
holds the letterbox, normalisation, logits-to-mask and centroid code with tests,
and `docs/inference.md` explains the runtime choice that is still open.
