# Where the segmentation model comes from

`mediapipe_selfie_segmentation_256.onnx`, compiled into `linucast-infer` with
`include_bytes!`. Nothing reads it from disk at run time and nothing downloads
it, so this file is the record of what is inside the binary.

| | |
| --- | --- |
| Model | MediaPipe Selfie Segmentation (256x256, the general model) |
| Upstream weights | `google-ai-edge/mediapipe`, `mediapipe/modules/selfie_segmentation/`, Apache-2.0 |
| File taken from | `onnx-community/mediapipe_selfie_segmentation`, `onnx/model.onnx` |
| Revision | `be49485c8e027524be38591817fc5cd31bd9d00e` |
| Size | 462352 bytes |
| SHA-256 | `3241ac4ad8aa35bdaf33946776db29f7c283a413aa0b0dacb9483594b4531aad` |
| Licence | Apache-2.0 (upstream repository `LICENSE`, and the model repository's card) |

Fetch and check the exact file:

```sh
curl -fL -o model.onnx \
  https://huggingface.co/onnx-community/mediapipe_selfie_segmentation/resolve/be49485c8e027524be38591817fc5cd31bd9d00e/onnx/model.onnx
sha256sum model.onnx   # 3241ac4ad8aa35bdaf33946776db29f7c283a413aa0b0dacb9483594b4531aad
```

The interface this code relies on:

- input `pixel_values`, float32, `[1, 3, 256, 256]`, RGB scaled to -1..1 and
  letterboxed to a square with the padding left at zero
- output `alphas`, float32, `[1, 1, 256, 256]`, probabilities in 0..1 (not
  logits; `runtime.rs` rejects a model whose output goes above 1.5 rather than
  reading it as an all-black mask)

## Why this model

Chosen by measurement, not preference. One shared vCPU, ONNX Runtime CPU, the
same frames and the same preprocessing:

| Model | Median | p95 | Size | Peak RSS | Input |
| --- | --- | --- | --- | --- | --- |
| MediaPipe Selfie Segmentation | 5.9 ms | 6.6 ms | 0.5 MB | 119 MB | 256x256 |
| PP-HumanSeg 2023mar | 13.6 ms | 14.4 ms | 6.2 MB | 128 MB | 192x192 |
| MODNet | 406 ms | 433 ms | 25.9 MB | 324 MB | 512x512 |

All three are Apache-2.0, so the licence eliminated none of them. MediaPipe was
fastest, smallest, and the only one that separated the background cleanly on
both test portraits.

## Replacing it

`--model <path>` runs a different ONNX file with the same interface; the engine
does not need rebuilding. The check in `runtime.rs` names the input and output
it expects, so a model that does not match fails with a sentence instead of
producing a wrong mask.
