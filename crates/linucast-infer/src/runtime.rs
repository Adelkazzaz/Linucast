//! The ONNX Runtime backend: MediaPipe Selfie Segmentation, through `ort`.
//!
//! The model is 256x256 RGB in, one probability map out. It is compiled into
//! the binary with `include_bytes!`, so a normal run reads no model file and
//! fetches nothing: the whole thing is inside the executable that the package
//! installs. `models/PROVENANCE.md` records where the file came from, which
//! commit of which repository it was taken from, and its hash.
//!
//! Why this model: it was chosen by measurement, not preference. On one shared
//! vCPU, onnxruntime CPU, the same frames and the same preprocessing:
//! MediaPipe Selfie Segmentation 5.9 ms median and 0.5 MB, PP-HumanSeg 13.6 ms
//! and 6.2 MB (and it left background behind), MODNet 406 ms and 25.9 MB. All
//! three are Apache-2.0, so the licence eliminated none of them.

use std::path::Path;

use linucast_core::{Mask, RgbImage};
use ort::session::builder::GraphOptimizationLevel;
use ort::session::Session;
use ort::value::Tensor;

use crate::{letterbox_plan, letterbox_tensor, Error, Letterbox, Result, Segmenter};

/// The model's input is a square 256x256 RGB image.
pub const MODEL_SIZE: u32 = 256;
/// SHA-256 of the ONNX file this build carries.
pub const MODEL_SHA256: &str = "3241ac4ad8aa35bdaf33946776db29f7c283a413aa0b0dacb9483594b4531aad";
/// What the engine calls this mask source when it talks to a person.
pub const MODEL_NAME: &str = "MediaPipe Selfie Segmentation 256x256";

/// ONNX Runtime allows exactly one environment per process, so it is made once
/// and shared, whatever creates the first session.
static ENVIRONMENT: std::sync::OnceLock<ort::environment::Environment> = std::sync::OnceLock::new();

fn environment() -> Result<&'static ort::environment::Environment> {
    if let Some(existing) = ENVIRONMENT.get() {
        return Ok(existing);
    }
    let built = ort::init()
        .with_name("linucast")
        .with_telemetry(false)
        .build()
        .map_err(|e| Error::Model(format!("ONNX Runtime could not start: {e}")))?;
    let _ = ENVIRONMENT.set(built);
    ENVIRONMENT
        .get()
        .ok_or_else(|| Error::Model("ONNX Runtime environment is not available".into()))
}

/// MediaPipe Selfie Segmentation, on ONNX Runtime, with the weights compiled in.
pub struct MediaPipeSelfie {
    session: Session,
    plan: Option<Letterbox>,
    /// The input tensor, allocated once and refilled in place: a 256x256x3
    /// tensor copied every frame would be 3 MB of memcpy at 30 fps for nothing.
    input: Tensor<f32>,
}

impl MediaPipeSelfie {
    /// The model that ships inside this build.
    pub fn embedded() -> Result<Self> {
        Self::from_bytes(crate::embedded_model())
    }

    /// A model file from disk, for `--model`. Same architecture and the same
    /// 256x256 interface; anything else is rejected by the first run.
    pub fn from_path(path: &Path) -> Result<Self> {
        let bytes = std::fs::read(path)
            .map_err(|e| Error::Model(format!("cannot read {}: {e}", path.display())))?;
        Self::from_bytes(&bytes)
    }

    pub fn from_bytes(model: &[u8]) -> Result<Self> {
        let mut builder = Session::builder(environment()?)
            .map_err(|e| Error::Model(format!("ONNX Runtime session: {e}")))?
            .with_optimization_level(GraphOptimizationLevel::Level3)
            .map_err(|e| Error::Model(format!("ONNX Runtime optimisation level: {e}")))?;
        let session = builder
            .commit_from_memory(model)
            .map_err(|e| Error::Model(format!("the segmentation model was rejected: {e}")))?;
        let input = Tensor::from_array((
            [1i64, 3, MODEL_SIZE as i64, MODEL_SIZE as i64],
            vec![0f32; (MODEL_SIZE * MODEL_SIZE * 3) as usize],
        ))
        .map_err(|e| Error::Model(format!("input tensor: {e}")))?;
        Ok(Self {
            session,
            plan: None,
            input,
        })
    }

    /// The input and output names the model actually uses, so a replacement
    /// model with different names fails with a sentence rather than a mystery.
    fn check_interface(&self) -> Result<()> {
        let inputs: Vec<&str> = self.session.inputs().iter().map(|i| i.name()).collect();
        let outputs: Vec<&str> = self.session.outputs().iter().map(|o| o.name()).collect();
        if !inputs.contains(&"pixel_values") {
            return Err(Error::Model(format!(
                "the model's input is {inputs:?}, expected pixel_values"
            )));
        }
        if !outputs.contains(&"alphas") {
            return Err(Error::Model(format!(
                "the model's output is {outputs:?}, expected alphas"
            )));
        }
        Ok(())
    }
}

impl Segmenter for MediaPipeSelfie {
    fn input_size(&self) -> (u32, u32) {
        (MODEL_SIZE, MODEL_SIZE)
    }

    fn segment(&mut self, frame: &RgbImage) -> Result<Mask> {
        if frame.width == 0 || frame.height == 0 {
            return Err(Error::Model("empty frame".into()));
        }
        self.check_interface()?;
        let plan = match self.plan {
            Some(p) if p.src_w == frame.width && p.src_h == frame.height => p,
            _ => {
                let p = letterbox_plan(frame.width, frame.height, MODEL_SIZE);
                self.plan = Some(p);
                p
            }
        };
        // MediaPipe's own preprocessing: pixel/255 scaled to -1..1, letterboxed
        // to a square with the padding left at zero.
        {
            let (_shape, data) = self
                .input
                .try_extract_tensor_mut::<f32>()
                .map_err(|e| Error::Model(format!("input tensor: {e}")))?;
            letterbox_tensor(frame, &plan, [0.5, 0.5, 0.5], [0.5, 0.5, 0.5], data)?;
        }
        let outputs = self
            .session
            .run(ort::inputs!["pixel_values" => &self.input])
            .map_err(|e| Error::Model(format!("inference failed: {e}")))?;
        let (shape, probabilities) = outputs["alphas"]
            .try_extract_tensor::<f32>()
            .map_err(|e| Error::Model(format!("the model's output was not a float map: {e}")))?;
        let dims: Vec<usize> = shape.iter().map(|d| *d as usize).collect();
        if dims.len() != 4 || dims[1] != 1 {
            return Err(Error::Model(format!(
                "expected an output of shape [1,1,H,W], got {dims:?}"
            )));
        }
        let (plane_h, plane_w) = (dims[2] as u32, dims[3] as u32);
        // The model answers in probabilities, not logits: the plane is already
        // 0..1, so no sigmoid here. A logits model would read as an all-black
        // mask, which is the sort of silent wrong answer that is worth a test.
        let peak = probabilities.iter().fold(0f32, |a, b| a.max(*b));
        if peak > 1.5 {
            return Err(Error::Model(format!(
                "the model returned values up to {peak:.2}; it is a logits model, not a probabilities one"
            )));
        }
        mask_from_probabilities(probabilities, plane_w, plane_h, &plan)
    }

    fn name(&self) -> &str {
        MODEL_NAME
    }
}

/// Crop the letterbox padding away and turn the probabilities into a mask that
/// maps onto the frame one to one: `content_w` x `content_h` is the frame
/// scaled by the letterbox factor, so the compositor's own sampling lines the
/// mask up with the picture without any extra geometry.
fn mask_from_probabilities(
    probabilities: &[f32],
    plane_w: u32,
    plane_h: u32,
    plan: &Letterbox,
) -> Result<Mask> {
    let want = (plane_w as usize) * (plane_h as usize);
    if probabilities.len() < want {
        return Err(Error::Shape {
            got: probabilities.len(),
            want,
        });
    }
    let w = plan.content_w.min(plane_w);
    let h = plan.content_h.min(plane_h);
    let mut data = Vec::with_capacity((w as usize) * (h as usize));
    for y in 0..h {
        let row = (plan.pad_y + y) as usize * plane_w as usize + plan.pad_x as usize;
        for x in 0..w {
            let p = probabilities[row + x as usize].clamp(0.0, 1.0);
            data.push((p * 255.0).round() as u8);
        }
    }
    Ok(Mask::from_data(w, h, data))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn a_person_shaped_frame(width: u32, height: u32) -> RgbImage {
        // A rough head-and-shoulders silhouette on a plain wall: a skin-tone
        // blob over a neutral background. It is not a photograph and this test
        // does not claim the model is accurate on it; it claims the runtime
        // runs, returns a mask of the frame's shape, and that the mask is not
        // the ellipse the build used to fake.
        let mut data = Vec::with_capacity((width * height * 3) as usize);
        let cx = width as f32 / 2.0;
        let head_r = height as f32 * 0.16;
        let head_y = height as f32 * 0.30;
        for y in 0..height {
            for x in 0..width {
                let dx = x as f32 - cx;
                let dy = y as f32 - head_y;
                let in_head = dx * dx + dy * dy < head_r * head_r;
                let shoulders =
                    y as f32 > height as f32 * 0.52 && (x as f32 - cx).abs() < width as f32 * 0.26;
                let px = if in_head {
                    [206u8, 168, 140]
                } else if shoulders {
                    [40, 60, 90]
                } else {
                    [120, 122, 118]
                };
                data.extend_from_slice(&px);
            }
        }
        RgbImage::from_rgb(width, height, data)
    }

    #[test]
    fn the_embedded_model_loads_and_runs() {
        let mut model = MediaPipeSelfie::embedded().expect("the embedded model loads");
        let frame = a_person_shaped_frame(640, 480);
        let mask = model.segment(&frame).expect("inference runs");
        assert_eq!(mask.width, 256);
        assert_eq!(mask.height, 192);
        assert_eq!(mask.data.len(), (256 * 192) as usize);
        assert_eq!(model.name(), MODEL_NAME);
        assert_eq!(model.input_size(), (MODEL_SIZE, MODEL_SIZE));
    }

    #[test]
    fn the_mask_is_not_the_ellipse() {
        let mut model = MediaPipeSelfie::embedded().expect("the embedded model loads");
        let frame = a_person_shaped_frame(640, 480);
        let mask = model.segment(&frame).expect("inference runs");
        let ellipse = Mask::ellipse(
            mask.width,
            mask.height,
            mask.width as f32 * 0.5,
            mask.height as f32 * 0.5,
            mask.width as f32 * 0.30,
            mask.height as f32 * 0.45,
        );
        let differing = mask
            .data
            .iter()
            .zip(ellipse.data.iter())
            .filter(|(a, b)| a.abs_diff(**b) > 32)
            .count();
        let fraction = differing as f32 / mask.data.len() as f32;
        assert!(
            fraction > 0.02,
            "the model's mask matches the synthetic ellipse to within {:.1}%, which means the \
             runtime is not producing a real segmentation",
            fraction * 100.0
        );
    }

    #[test]
    fn the_same_frame_gives_the_same_mask() {
        let mut model = MediaPipeSelfie::embedded().expect("the embedded model loads");
        let frame = a_person_shaped_frame(320, 240);
        let a = model.segment(&frame).expect("inference runs");
        let b = model.segment(&frame).expect("inference runs");
        assert_eq!(a, b);
    }

    #[test]
    fn a_non_square_frame_keeps_the_mask_aligned() {
        let mut model = MediaPipeSelfie::embedded().expect("the embedded model loads");
        let frame = a_person_shaped_frame(1280, 720);
        let mask = model.segment(&frame).expect("inference runs");
        // 1280x720 letterboxes to 256x144, so the mask maps 1:1 onto the frame.
        assert_eq!((mask.width, mask.height), (256, 144));
        assert_eq!(
            mask.width as f32 / 1280.0,
            mask.height as f32 / 720.0,
            "mask and frame must share one scale factor"
        );
    }

    #[test]
    fn a_broken_model_says_so() {
        assert!(matches!(
            MediaPipeSelfie::from_bytes(b"not an onnx file"),
            Err(Error::Model(_))
        ));
    }
}
