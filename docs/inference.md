# Inference: the model, the runtime, and where the seam is

The engine does not care where the mask comes from. `MaskSource` in
`crates/linucast-infer/src/mask_source.rs` is the seam:

```rust
pub trait MaskSource {
    fn mask(&mut self, frame: &RgbImage, sequence: u64) -> Option<Mask>;
    fn center(&mut self) -> Option<(f32, f32)>;
    fn describe(&self) -> String;
}
```

Four implementations: `NoMask` (nothing is the subject, so the effect covers the
whole frame), `EllipseMask` (the synthetic ellipse: the fallback, and what the
device test uses), `CircleMask` (a clean round crop), and `ModelMask`, which
wraps a `Segmenter`, runs it every N frames and reuses the last mask in between.
`ModelWithEllipseFallback` puts the ellipse underneath the model, so a model that
will not start cannot leave the effect doing nothing.

The sources live in `linucast-infer` rather than in the engine binary because
the window needs them too. Before this, the window had its own copy of the frame
loop with the ellipse hardcoded, which is exactly the kind of duplicate that
drifts.

## The runtime: ONNX Runtime, decided

The choice was made with a real model in hand, and by measurement.

| Candidate | Median | p95 | Size | Peak RSS | Input |
| --- | --- | --- | --- | --- | --- |
| MediaPipe Selfie Segmentation | 5.9 ms | 6.6 ms | 0.5 MB | 119 MB | 256x256 |
| PP-HumanSeg 2023mar | 13.6 ms | 14.4 ms | 6.2 MB | 128 MB | 192x192 |
| MODNet | 406 ms | 433 ms | 25.9 MB | 324 MB | 512x512 |

One shared vCPU, ONNX Runtime CPU, the same frames and the same preprocessing,
real portraits rather than the test pattern. All three are Apache-2.0, so the
licence eliminated none of them. MediaPipe was fastest, smallest, and the only
one that separated the background cleanly on both portraits. PP-HumanSeg left the
background behind; MODNet was 69x slower for a marginally better hair edge.

The pure-Rust alternative, `tract`, was rejected on speed: it would keep the
"one binary, no C++" property, but the model has to fit inside a 21 ms frame
alongside the compositor, and ONNX Runtime's 5.9 ms is what makes
`--model-stride 1` affordable.

## What it costs the package

ONNX Runtime is a C++ shared library. The package carries it in
`/usr/lib/linucast`, with an `ld.so.conf.d` entry and `ldconfig` in postinst, and
the binaries link it at run time. That is the price of the runtime, and the
README states the real size rather than keeping an old claim about one
self-contained binary.

The build does not download anything either: `ci/fetch-ort.sh` fetches the
pinned ONNX Runtime archive, checks its SHA-256, and prints the directory that
`ORT_LIB_LOCATION` wants.

## The model

MediaPipe Selfie Segmentation, 256x256, the general model. The ONNX file is
compiled into `linucast-infer` with `include_bytes!`, so nothing is read from
disk and nothing is fetched at run time.

`crates/linucast-infer/models/PROVENANCE.md` records the upstream project, the
file it was taken from, the exact revision, the size and the SHA-256, and how to
fetch and check the same bytes again.

The interface the code relies on:

- input `pixel_values`, float32 `[1, 3, 256, 256]`, RGB scaled to -1..1 and
  letterboxed with the padding at zero
- output `alphas`, float32 `[1, 1, 256, 256]`, probabilities in 0..1

`runtime.rs` checks both names before running and refuses an output that looks
like logits: reading a logits model as probabilities would give an all-black
mask, which is a silent wrong answer.

The mask is returned cropped to the letterboxed content area, so it maps onto
the frame with one scale factor and the compositor's own sampling lines it up
without extra geometry.

## Face centre

The crop tracker uses the mask's centroid, scaled from mask pixels to camera
pixels. A landmark model is only worth adding if tracking has to work when the
person is small in frame; the centroid is free and it is already smoothed by the
existing Kalman tracker.
