//! Where the alpha comes from.
//!
//! The frame loop does not care. Everything that produces a mask lives here, so
//! the engine binary and the window run exactly the same code: the synthetic
//! ellipse (the fallback, and what the device test uses), the circle, and the
//! segmentation model through [`ModelMask`].

use std::time::Instant;

use linucast_core::{Mask, RgbImage};

use crate::{centroid, Segmenter};

/// A source of masks for the compositor.
pub trait MaskSource {
    fn mask(&mut self, frame: &RgbImage, sequence: u64) -> Option<Mask>;
    fn center(&mut self) -> Option<(f32, f32)>;
    /// One line for the log and for the window, saying what is actually
    /// producing the mask.
    fn describe(&self) -> String {
        "none".to_string()
    }
}

/// No segmentation: the frame passes through untouched.
pub struct NoMask;

impl MaskSource for NoMask {
    fn mask(&mut self, _frame: &RgbImage, _sequence: u64) -> Option<Mask> {
        None
    }
    fn center(&mut self) -> Option<(f32, f32)> {
        None
    }
}

/// A static ellipse, used for the device test and for `--mask ellipse`. It makes
/// the compositor's work measurable: the middle stays sharp, the corners blur.
pub struct EllipseMask {
    width: u32,
    height: u32,
    mask: Option<Mask>,
    center: Option<(f32, f32)>,
}

impl EllipseMask {
    pub fn new(width: u32, height: u32) -> Self {
        Self {
            width,
            height,
            mask: None,
            center: None,
        }
    }
}

impl MaskSource for EllipseMask {
    fn mask(&mut self, frame: &RgbImage, _sequence: u64) -> Option<Mask> {
        if self.mask.is_none() {
            let m = Mask::ellipse(
                self.width,
                self.height,
                self.width as f32 * 0.5,
                self.height as f32 * 0.5,
                self.width as f32 * 0.30,
                self.height as f32 * 0.45,
            );
            self.center = Some((frame.width as f32 * 0.5, frame.height as f32 * 0.5));
            self.mask = Some(m);
        }
        self.mask.clone()
    }

    fn center(&mut self) -> Option<(f32, f32)> {
        self.center
    }

    fn describe(&self) -> String {
        "ellipse (synthetic)".to_string()
    }
}

/// A circle: the subject inside a clean round crop, everything outside it filled
/// the way the mode fills a background.
pub use linucast_core::mask::CircleMask;

impl MaskSource for CircleMask {
    fn mask(&mut self, _frame: &RgbImage, _sequence: u64) -> Option<Mask> {
        Some(self.build())
    }

    fn center(&mut self) -> Option<(f32, f32)> {
        Some(CircleMask::center(self))
    }

    fn describe(&self) -> String {
        "circle".to_string()
    }
}

/// A mask from a real model, refreshed every `stride` frames. Between model
/// runs the last mask is reused, which is the whole point of decoupling
/// inference from the frame path: the camera keeps flowing at its own rate.
pub struct ModelMask {
    segmenter: Box<dyn Segmenter>,
    stride: u64,
    last: Option<Mask>,
    center: Option<(f32, f32)>,
    failures: u32,
    pub infer_ms: f32,
}

impl ModelMask {
    pub fn new(segmenter: Box<dyn Segmenter>, stride: u64) -> Self {
        Self {
            segmenter,
            stride: stride.max(1),
            last: None,
            center: None,
            failures: 0,
            infer_ms: 0.0,
        }
    }

    pub fn failures(&self) -> u32 {
        self.failures
    }

    /// The model's own name, for the log line.
    pub fn model_name(&self) -> String {
        self.segmenter.name().to_string()
    }
}

impl MaskSource for ModelMask {
    fn mask(&mut self, frame: &RgbImage, sequence: u64) -> Option<Mask> {
        let due = sequence % self.stride == 0 || self.last.is_none();
        if due {
            let started = Instant::now();
            match self.segmenter.segment(frame) {
                Ok(m) => {
                    // The centroid comes back in mask pixels; the crop tracker
                    // wants camera pixels.
                    self.center = centroid(&m).map(|(x, y)| {
                        (
                            x * frame.width as f32 / m.width.max(1) as f32,
                            y * frame.height as f32 / m.height.max(1) as f32,
                        )
                    });
                    self.last = Some(m);
                    self.failures = 0;
                }
                Err(e) => {
                    self.failures += 1;
                    if self.failures <= 3 {
                        log::warn!("inference failed: {e}");
                    }
                }
            }
            self.infer_ms = started.elapsed().as_secs_f32() * 1000.0;
        }
        self.last.clone()
    }

    fn center(&mut self) -> Option<(f32, f32)> {
        self.center
    }

    fn describe(&self) -> String {
        format!(
            "model: {} every {} frame(s)",
            self.segmenter.name(),
            self.stride
        )
    }
}

/// The model, with the ellipse underneath it.
///
/// A model that fails to load, or stops answering, must not turn the effect
/// into a no-op: the ellipse keeps the picture usable and the failure is said
/// out loud once, rather than the frame silently losing its subject.
pub struct ModelWithEllipseFallback {
    model: ModelMask,
    ellipse: EllipseMask,
    using_ellipse: bool,
}

impl ModelWithEllipseFallback {
    pub fn new(model: ModelMask, width: u32, height: u32) -> Self {
        Self {
            model,
            ellipse: EllipseMask::new(width, height),
            using_ellipse: false,
        }
    }

    /// True while the ellipse is standing in for the model.
    pub fn fell_back(&self) -> bool {
        self.using_ellipse
    }
}

impl MaskSource for ModelWithEllipseFallback {
    fn mask(&mut self, frame: &RgbImage, sequence: u64) -> Option<Mask> {
        if let Some(m) = self.model.mask(frame, sequence) {
            self.using_ellipse = false;
            return Some(m);
        }
        if !self.using_ellipse {
            log::warn!("the segmentation model is not answering; using the ellipse instead");
            self.using_ellipse = true;
        }
        self.ellipse.mask(frame, sequence)
    }

    fn center(&mut self) -> Option<(f32, f32)> {
        if self.using_ellipse {
            self.ellipse.center()
        } else {
            self.model.center()
        }
    }

    fn describe(&self) -> String {
        if self.using_ellipse {
            format!("{} (not answering, ellipse in use)", self.model.describe())
        } else {
            self.model.describe()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Error, Result};

    struct Broken;

    impl Segmenter for Broken {
        fn input_size(&self) -> (u32, u32) {
            (256, 256)
        }
        fn segment(&mut self, _frame: &RgbImage) -> Result<Mask> {
            Err(Error::Model("no".into()))
        }
        fn name(&self) -> &str {
            "broken"
        }
    }

    #[test]
    fn a_broken_model_falls_back_to_the_ellipse() {
        let mut source = ModelWithEllipseFallback::new(ModelMask::new(Box::new(Broken), 2), 64, 36);
        let frame = RgbImage::filled(64, 36, [0, 0, 0]);
        let mask = source.mask(&frame, 0).expect("the ellipse answers");
        assert_eq!((mask.width, mask.height), (64, 36));
        assert!(source.fell_back());
        assert!(source.center().is_some());
    }

    #[test]
    fn the_centre_is_in_camera_pixels() {
        struct Right;
        impl Segmenter for Right {
            fn input_size(&self) -> (u32, u32) {
                (4, 4)
            }
            fn segment(&mut self, _frame: &RgbImage) -> Result<Mask> {
                // a 4x4 mask with only the last column set: centroid x = 3.5
                let mut m = Mask::new(4, 4);
                for y in 0..4 {
                    m.set(3, y, 255);
                }
                Ok(m)
            }
            fn name(&self) -> &str {
                "right"
            }
        }
        let mut source = ModelMask::new(Box::new(Right), 1);
        let frame = RgbImage::filled(40, 20, [0, 0, 0]);
        source.mask(&frame, 0).expect("a mask");
        let (x, y) = source.center().expect("a centre");
        // column 3 of 4 is 30 of 40 pixels
        assert!((x - 30.0).abs() < 0.6, "x {x}");
        // rows 0..3 average to 1.5 of 4, which is 7.5 of 20 pixels
        assert!((y - 7.5).abs() < 0.6, "y {y}");
    }
}
