//! Model plumbing for Linucast.
//!
//! The engine asks for a mask at camera resolution. Everything between "a frame"
//! and "a mask" that does not depend on a particular runtime lives here, so it
//! can be tested without a model file: the letterbox geometry, the normalised
//! NCHW tensor, the logits-to-mask mapping back through the padding, and the
//! centroid the crop tracker uses.
//!
//! The runtime is ONNX Runtime, behind [`runtime::MediaPipeSelfie`], and the
//! mask sources the engine and the window both use live in [`mask_source`].
//! MediaPipe Selfie Segmentation was picked by measurement; `docs/inference.md`
//! records the numbers and the alternatives.

use linucast_core::{Mask, RgbImage};

pub mod mask_source;
#[cfg(feature = "onnxruntime")]
pub mod runtime;

/// The segmentation model compiled into this build. Nothing is read from disk
/// and nothing is downloaded: the weights are part of the executable.
#[cfg(feature = "onnxruntime")]
pub fn embedded_model() -> &'static [u8] {
    include_bytes!("../models/mediapipe_selfie_segmentation_256.onnx")
}

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("{0}")]
    Model(String),
    #[error("input tensor has {got} values, expected {want}")]
    Shape { got: usize, want: usize },
    #[error("no inference runtime in this build: {0}")]
    NoRuntime(String),
}

pub type Result<T> = std::result::Result<T, Error>;

/// A segmentation model: frames in, a mask at the frame's own size out.
pub trait Segmenter: Send {
    fn input_size(&self) -> (u32, u32);
    fn segment(&mut self, frame: &RgbImage) -> Result<Mask>;
    fn name(&self) -> &str;
}

/// How a frame is fitted into the model's square input.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Letterbox {
    pub src_w: u32,
    pub src_h: u32,
    pub size: u32,
    /// Scale applied to the source.
    pub scale: f32,
    pub pad_x: u32,
    pub pad_y: u32,
    pub content_w: u32,
    pub content_h: u32,
}

/// Fit the source into a `size` x `size` square, keeping the aspect ratio and
/// centring it. Models trained with letterboxing expect this; stretching instead
/// distorts the mask at the edges.
pub fn letterbox_plan(src_w: u32, src_h: u32, size: u32) -> Letterbox {
    let sw = src_w.max(1) as f32;
    let sh = src_h.max(1) as f32;
    let size = size.max(2);
    let scale = (size as f32 / sw).min(size as f32 / sh);
    let content_w = ((sw * scale).round() as u32).clamp(1, size);
    let content_h = ((sh * scale).round() as u32).clamp(1, size);
    Letterbox {
        src_w: src_w.max(1),
        src_h: src_h.max(1),
        size,
        scale,
        pad_x: (size - content_w) / 2,
        pad_y: (size - content_h) / 2,
        content_w,
        content_h,
    }
}

/// Fill an NCHW float tensor from a frame, letterboxed, normalised per channel.
/// Padding stays at zero, which is what the models were trained with.
pub fn letterbox_tensor(
    img: &RgbImage,
    plan: &Letterbox,
    mean: [f32; 3],
    std: [f32; 3],
    out: &mut [f32],
) -> Result<()> {
    let n = (plan.size as usize) * (plan.size as usize) * 3;
    if out.len() != n {
        return Err(Error::Shape {
            got: out.len(),
            want: n,
        });
    }
    out.iter_mut().for_each(|v| *v = 0.0);
    let size = plan.size as usize;
    let plane = size * size;
    for oy in 0..plan.content_h as usize {
        // nearest neighbour into the letterboxed area; the source pixel is
        // sampled from the original frame
        let sy = ((oy as f32 + 0.5) / plan.scale - 0.5)
            .round()
            .clamp(0.0, plan.src_h as f32 - 1.0) as u32;
        for ox in 0..plan.content_w as usize {
            let sx = ((ox as f32 + 0.5) / plan.scale - 0.5)
                .round()
                .clamp(0.0, plan.src_w as f32 - 1.0) as u32;
            let px = img.pixel(sx, sy);
            let dx = plan.pad_x as usize + ox;
            let dy = plan.pad_y as usize + oy;
            let idx = dy * size + dx;
            for c in 0..3 {
                out[c * plane + idx] = (px[c] as f32 / 255.0 - mean[c]) / std[c];
            }
        }
    }
    Ok(())
}

#[inline]
pub fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// Turn a logits (or probability) plane into a mask at the source resolution,
/// undoing the letterbox. Values are treated as logits when `logits` is true.
pub fn logits_to_mask(
    logits: &[f32],
    plane_w: u32,
    plane_h: u32,
    plan: &Letterbox,
    threshold: f32,
    apply_sigmoid: bool,
) -> Result<Mask> {
    let want = (plane_w as usize) * (plane_h as usize);
    if logits.len() < want {
        return Err(Error::Shape {
            got: logits.len(),
            want,
        });
    }
    let mut out = Mask::new(plan.src_w, plan.src_h);
    for y in 0..plan.src_h {
        // map source pixel back into the letterboxed plane
        let py = (y as f32 + 0.5) * plan.scale - 0.5 + plan.pad_y as f32;
        let py = py.clamp(0.0, plane_h as f32 - 1.0);
        for x in 0..plan.src_w {
            let px = (x as f32 + 0.5) * plan.scale - 0.5 + plan.pad_x as f32;
            let px = px.clamp(0.0, plane_w as f32 - 1.0);
            let v = logits[py as usize * plane_w as usize + px as usize];
            let p = if apply_sigmoid { sigmoid(v) } else { v };
            out.set(x, y, if p >= threshold { 255 } else { 0 });
        }
    }
    Ok(out)
}

/// Centre of mass of the person pixels, in mask coordinates. None when there is
/// nothing to track.
pub fn centroid(mask: &Mask) -> Option<(f32, f32)> {
    let mut sum = 0.0f64;
    let mut sx = 0.0f64;
    let mut sy = 0.0f64;
    for y in 0..mask.height {
        for x in 0..mask.width {
            let v = mask.get(x, y) as f64;
            if v > 127.0 {
                sum += v;
                sx += v * x as f64;
                sy += v * y as f64;
            }
        }
    }
    if sum <= 0.0 {
        return None;
    }
    Some(((sx / sum) as f32, (sy / sum) as f32))
}

/// A segmenter using the model compiled into this build, or a clear error in a
/// build made without the runtime.
pub fn embedded_segmenter() -> Result<Box<dyn Segmenter>> {
    #[cfg(feature = "onnxruntime")]
    {
        Ok(Box::new(runtime::MediaPipeSelfie::embedded()?))
    }
    #[cfg(not(feature = "onnxruntime"))]
    {
        Err(Error::NoRuntime(
            "this build has no inference backend, so the model cannot run; rebuild with the \
             onnxruntime feature"
                .into(),
        ))
    }
}

/// A segmenter reading a model file from disk, for `--model`.
pub fn segmenter_from_path(path: &std::path::Path) -> Result<Box<dyn Segmenter>> {
    #[cfg(feature = "onnxruntime")]
    {
        Ok(Box::new(runtime::MediaPipeSelfie::from_path(path)?))
    }
    #[cfg(not(feature = "onnxruntime"))]
    {
        let _ = path;
        Err(Error::NoRuntime(
            "this build has no inference backend, so a model file cannot be loaded; rebuild \
             with the onnxruntime feature"
                .into(),
        ))
    }
}

/// A placeholder used when the build has no runtime, so the CLI can say so
/// clearly instead of pretending.
pub struct NoRuntime;

impl Segmenter for NoRuntime {
    fn input_size(&self) -> (u32, u32) {
        (0, 0)
    }

    fn segment(&mut self, _frame: &RgbImage) -> Result<Mask> {
        Err(Error::NoRuntime(
            "this build was compiled without an inference backend; see docs/inference.md".into(),
        ))
    }

    fn name(&self) -> &str {
        "none"
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn letterbox_keeps_aspect_for_landscape() {
        let p = letterbox_plan(1280, 720, 256);
        assert!((p.scale - 0.2).abs() < 1e-6, "scale {}", p.scale);
        assert_eq!(p.content_w, 256);
        assert_eq!(p.content_h, 144);
        assert_eq!(p.pad_x, 0);
        assert_eq!(p.pad_y, 56);
    }

    #[test]
    fn letterbox_keeps_aspect_for_portrait() {
        let p = letterbox_plan(480, 640, 256);
        assert_eq!(p.content_w, 192);
        assert_eq!(p.content_h, 256);
        assert_eq!(p.pad_x, 32);
        assert_eq!(p.pad_y, 0);
    }

    #[test]
    fn letterbox_of_a_square_is_identity() {
        let p = letterbox_plan(256, 256, 256);
        assert_eq!(
            (p.content_w, p.content_h, p.pad_x, p.pad_y),
            (256, 256, 0, 0)
        );
        assert!((p.scale - 1.0).abs() < 1e-6);
    }

    #[test]
    fn letterbox_survives_nonsense() {
        let p = letterbox_plan(0, 0, 256);
        assert!(p.scale > 0.0 && p.content_w >= 1 && p.content_h >= 1);
    }

    #[test]
    fn tensor_is_normalised_and_padded_with_zero() {
        let img = RgbImage::filled(128, 72, [255, 0, 128]);
        let p = letterbox_plan(128, 72, 64);
        let mut t = vec![0f32; 64 * 64 * 3];
        letterbox_tensor(&img, &p, [0.5, 0.5, 0.5], [0.5, 0.5, 0.5], &mut t).unwrap();
        let plane = 64 * 64;
        // red channel of a white-red pixel: 1.0 after normalisation
        let px = p.pad_y as usize * 64 + 0;
        assert!((t[px] - 1.0).abs() < 1e-5, "red {}", t[px]);
        assert!(
            (t[plane + px] + 1.0).abs() < 1e-5,
            "green {}",
            t[plane + px]
        );
        // the pad rows are untouched
        assert!(t[0] == 0.0);
    }

    #[test]
    fn tensor_rejects_wrong_size() {
        let img = RgbImage::filled(64, 64, [0, 0, 0]);
        let p = letterbox_plan(64, 64, 32);
        let mut t = vec![0f32; 10];
        assert!(matches!(
            letterbox_tensor(&img, &p, [0.0; 3], [1.0; 3], &mut t),
            Err(Error::Shape { .. })
        ));
    }

    #[test]
    fn sigmoid_is_sane() {
        assert!((sigmoid(0.0) - 0.5).abs() < 1e-6);
        assert!(sigmoid(20.0) > 0.99);
        assert!(sigmoid(-20.0) < 0.01);
    }

    #[test]
    fn logits_become_a_mask_at_source_size() {
        let plan = letterbox_plan(128, 72, 32);
        let logits = vec![10.0f32; 32 * 32];
        let mask = logits_to_mask(&logits, 32, 32, &plan, 0.5, true).unwrap();
        assert_eq!(mask.width, 128);
        assert_eq!(mask.height, 72);
        assert!(mask.data.iter().all(|v| *v == 255));
        let logits = vec![-10.0f32; 32 * 32];
        let mask = logits_to_mask(&logits, 32, 32, &plan, 0.5, true).unwrap();
        assert!(mask.data.iter().all(|v| *v == 0));
    }

    #[test]
    fn probabilities_skip_the_sigmoid() {
        let plan = letterbox_plan(8, 8, 8);
        let probs = vec![0.9f32; 64];
        let mask = logits_to_mask(&probs, 8, 8, &plan, 0.5, false).unwrap();
        assert!(mask.data.iter().all(|v| *v == 255));
        let probs = vec![0.1f32; 64];
        let mask = logits_to_mask(&probs, 8, 8, &plan, 0.5, false).unwrap();
        assert!(mask.data.iter().all(|v| *v == 0));
    }

    #[test]
    fn centroid_of_an_ellipse_is_its_centre() {
        let m = Mask::ellipse(80, 60, 40.0, 30.0, 12.0, 12.0);
        let (x, y) = centroid(&m).expect("centroid");
        assert!((x - 40.0).abs() < 1.5, "x {x}");
        assert!((y - 30.0).abs() < 1.5, "y {y}");
    }

    #[test]
    fn centroid_of_nothing_is_none() {
        assert!(centroid(&Mask::filled(8, 8, 0)).is_none());
    }

    #[test]
    fn no_runtime_says_so() {
        let mut s = NoRuntime;
        let err = s.segment(&RgbImage::filled(4, 4, [0, 0, 0])).unwrap_err();
        assert!(matches!(err, Error::NoRuntime(_)));
    }
}
