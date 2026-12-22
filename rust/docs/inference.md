# Inference: what plugs in where, and what is not decided yet

The engine does not care where the mask comes from. `MaskSource` in
`crates/linucast-engine/src/pipeline.rs` is the seam:

```rust
pub trait MaskSource {
    fn mask(&mut self, frame: &RgbImage, sequence: u64) -> Option<Mask>;
    fn center(&mut self) -> Option<(f32, f32)>;
}
```

Three implementations: `NoMask` (pass the frame through), `EllipseMask` (a
synthetic ellipse, used by the device test and by demos), and `ModelMask`, which
wraps a `linucast_infer::Segmenter`, runs it every N frames and reuses the last
mask in between. That last part is the point: the camera keeps flowing at its own
rate while inference runs at its own.

`crates/linucast-infer` holds everything that does not depend on a runtime and is
tested without a model file: letterbox geometry, the normalised NCHW tensor, the
logits-to-mask mapping back through the padding, the centroid the crop tracker
uses, and a `NoRuntime` placeholder that fails with a clear message.

## The runtime decision is open

Two candidates, and the choice should be made with a real model in hand:

**onnxruntime via `ort`.** Fast, CPU and GPU, the same engine most model zoos
target. Costs a C++ dependency: either a shared library to ship and find at
runtime, or `download-binaries`, which fetches a prebuilt runtime during the
build. For a project whose pitch is one self-contained binary, that is a real
cost.

**Pure Rust via `tract`.** No C++, no shared library, one binary, plain cargo
build. Slower than ORT on the same model, and its ONNX op coverage is good but
not universal, so the model has to be checked against it.

Either way the trait above does not change and the frame path is already
decoupled, so this is a contained decision.

## Models

The old Python app used MediaPipe's `selfie_segmentation` (256x256) and
`face_mesh` (468 landmarks). For a Rust port:

- Segmentation: any portrait matting or person segmentation ONNX export works.
  The letterbox helper assumes a square input with a single-channel logits or
  probability output.
- Face centre: the cheapest path is the mask centroid, which `ModelMask` already
  does and the Kalman tracker already smooths. A landmark model is only worth it
  if tracking has to work when the person is small in frame.

Neither model is in the repository yet. Adding one means either a download at
first run with a checksum or shipping it in the package, which is a packaging
decision (scope document, section 4).
