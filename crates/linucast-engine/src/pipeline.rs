//! The frame loop, generic over the source and the sink so the same code runs
//! against a camera, the test pattern, a loopback device, a file or a PNG dump.

use std::time::{Duration, Instant};

use linucast_core::compositor::Compositor;
use linucast_core::pacing::{FrameClock, Tick};
use linucast_core::{Mask, PixelFormat, RgbImage};
use linucast_v4l2::{CaptureSource, FrameSink, WriteOutcome};

/// Where the alpha comes from. Stage one ships the synthetic provider; the
/// inference provider (ONNX or MediaPipe) plugs in here without touching the
/// loop.
pub trait MaskSource {
    fn mask(&mut self, frame: &RgbImage, sequence: u64) -> Option<Mask>;
    fn center(&mut self) -> Option<(f32, f32)>;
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
}

/// A circle: the subject inside a clean round crop, everything outside it filled
/// the way the mode fills a background. Unlike the ellipse - which exists to make
/// the compositor's work measurable in tests - this is a shape a person actually
/// asks for, so it is a perfect circle centred in the frame, with the feathered
/// edge coming from the compositor's own feather radius.
pub use linucast_core::mask::CircleMask;

impl MaskSource for CircleMask {
    fn mask(&mut self, _frame: &RgbImage, _sequence: u64) -> Option<Mask> {
        Some(self.build())
    }

    fn center(&mut self) -> Option<(f32, f32)> {
        Some(CircleMask::center(self))
    }
}

/// A mask from a real model, refreshed every `stride` frames. Between model
/// runs the last mask is reused, which is the whole point of decoupling
/// inference from the frame path: the camera keeps flowing at its own rate.
#[allow(dead_code)] // wired in once a backend is compiled in; see docs/inference.md
pub struct ModelMask {
    segmenter: Box<dyn linucast_infer::Segmenter>,
    stride: u64,
    last: Option<Mask>,
    center: Option<(f32, f32)>,
    failures: u32,
    pub infer_ms: f32,
}

#[allow(dead_code)]
impl ModelMask {
    pub fn new(segmenter: Box<dyn linucast_infer::Segmenter>, stride: u64) -> Self {
        Self {
            segmenter,
            stride: stride.max(1),
            last: None,
            center: None,
            failures: 0,
            infer_ms: 0.0,
        }
    }
}

impl MaskSource for ModelMask {
    fn mask(&mut self, frame: &RgbImage, sequence: u64) -> Option<Mask> {
        let due = sequence % self.stride == 0 || self.last.is_none();
        if due {
            let started = Instant::now();
            match self.segmenter.segment(frame) {
                Ok(m) => {
                    self.center = linucast_infer::centroid(&m);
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
}

#[derive(Clone, Debug)]
pub struct PipelineReport {
    pub frames_in: u64,
    pub frames_out: u64,
    pub dropped: u64,
    /// Frames the virtual camera had no room for, so they were thrown away.
    pub dropped_no_room: u64,
    /// Frame slots missed because the loop fell behind its clock.
    pub dropped_late: u64,
    pub errors: u64,
    pub elapsed: Duration,
    pub composite_ms_avg: f32,
    pub composite_ms_p95: f32,
    pub coverage_avg: f32,
}

impl PipelineReport {
    pub fn fps(&self) -> f32 {
        if self.elapsed.as_secs_f32() > 0.0 {
            self.frames_out as f32 / self.elapsed.as_secs_f32()
        } else {
            0.0
        }
    }

    pub fn summary(&self) -> String {
        format!(
            "frames in {} out {} dropped {} (no room {} / late {}) errors {} in {:.2}s ({:.1} fps) composite avg {:.2} ms p95 {:.2} ms coverage {:.0}%",
            self.frames_in,
            self.frames_out,
            self.dropped,
            self.dropped_no_room,
            self.dropped_late,
            self.errors,
            self.elapsed.as_secs_f32(),
            self.fps(),
            self.composite_ms_avg,
            self.composite_ms_p95,
            self.coverage_avg * 100.0
        )
    }

    pub fn json(&self) -> String {
        format!(
            "{{\"frames_in\":{},\"frames_out\":{},\"dropped\":{},\"dropped_no_room\":{},\"dropped_late\":{},\"errors\":{},\"seconds\":{:.3},\"fps\":{:.3},\"composite_ms_avg\":{:.3},\"composite_ms_p95\":{:.3},\"coverage\":{:.4}}}",
            self.frames_in,
            self.frames_out,
            self.dropped,
            self.dropped_no_room,
            self.dropped_late,
            self.errors,
            self.elapsed.as_secs_f32(),
            self.fps(),
            self.composite_ms_avg,
            self.composite_ms_p95,
            self.coverage_avg
        )
    }
}

pub struct PipelineOptions {
    /// Stop after this many output frames; 0 means run until the source ends.
    pub max_frames: u64,
    pub fps: u32,
    pub stats_every: Duration,
    pub capture_timeout: Duration,
}

impl Default for PipelineOptions {
    fn default() -> Self {
        Self {
            max_frames: 0,
            fps: 30,
            stats_every: Duration::from_secs(5),
            capture_timeout: Duration::from_millis(200),
        }
    }
}

/// Convert a composited RGB frame into whatever the sink negotiated.
pub fn frame_for_sink(img: &RgbImage, format: PixelFormat) -> Option<Vec<u8>> {
    linucast_core::color::to_sink_format(img, format)
}

pub fn run<S, K, M>(
    source: &mut S,
    sink: &mut K,
    compositor: &mut Compositor,
    masks: &mut M,
    opts: &PipelineOptions,
    mut on_frame: impl FnMut(&RgbImage, u64) -> std::io::Result<()>,
) -> anyhow::Result<PipelineReport>
where
    S: CaptureSource + ?Sized,
    K: FrameSink + ?Sized,
    M: MaskSource + ?Sized,
{
    let sink_fmt = sink.format();
    let mut clock = FrameClock::new(opts.fps, Instant::now());
    let started = Instant::now();
    let mut last_stats = started;
    let mut report = PipelineReport {
        frames_in: 0,
        frames_out: 0,
        dropped: 0,
        dropped_no_room: 0,
        dropped_late: 0,
        errors: 0,
        elapsed: Duration::ZERO,
        composite_ms_avg: 0.0,
        composite_ms_p95: 0.0,
        coverage_avg: 0.0,
    };
    let mut composite_samples: Vec<f32> = Vec::with_capacity(512);
    let mut coverage_sum = 0.0f64;
    let mut buf: Vec<u8> = Vec::new();
    let mut last_frame_at = Instant::now();

    loop {
        if opts.max_frames > 0 && report.frames_out >= opts.max_frames {
            break;
        }
        let meta = match source.next_frame(&mut buf, opts.capture_timeout)? {
            Some(m) => m,
            None => {
                if report.frames_in == 0 {
                    log::debug!("waiting for the first frame");
                }
                continue;
            }
        };
        report.frames_in += 1;
        if meta.error {
            report.errors += 1;
            log::warn!(
                "source reported a corrupt frame (sequence {})",
                meta.sequence
            );
            continue;
        }
        let fmt = source.format();
        let rgb = match fmt.to_rgb(&buf) {
            Some(img) => img,
            None => {
                anyhow::bail!(
                    "cannot convert {} frames yet; ask the camera for YUYV or NV12",
                    fmt.format.name()
                );
            }
        };

        let now = Instant::now();
        let dt = now
            .duration_since(last_frame_at)
            .as_secs_f32()
            .clamp(0.0, 0.5);
        last_frame_at = now;

        let mask = masks.mask(&rgb, report.frames_in);
        let center = masks.center();
        let bytes = {
            let out = compositor.process(&rgb, mask.as_ref(), center, dt);
            on_frame(out, report.frames_out)?;
            frame_for_sink(out, sink_fmt.format)
        };
        let coverage = compositor.coverage;
        coverage_sum += coverage as f64;

        if let Some(bytes) = bytes {
            match sink.write_frame(&bytes)? {
                WriteOutcome::Written => report.frames_out += 1,
                WriteOutcome::Dropped => {
                    report.dropped += 1;
                    report.dropped_no_room += 1;
                    report.frames_out += 1;
                    log::debug!(
                        "dropped: the virtual camera had no room for frame {}",
                        report.frames_in
                    );
                }
            }
        } else {
            anyhow::bail!(
                "the sink negotiated {}, which this build cannot write",
                sink_fmt.format.name()
            );
        }

        let ms = compositor.timing.total_ms();
        composite_samples.push(ms);
        if composite_samples.len() > 2048 {
            composite_samples.remove(0);
        }

        if now.duration_since(last_stats) >= opts.stats_every {
            last_stats = now;
            log::info!(
                "frames {} ({:.1} fps) composite {:.2} ms coverage {:.0}%",
                report.frames_out,
                report.frames_out as f32 / started.elapsed().as_secs_f32().max(1e-6),
                ms,
                compositor.coverage * 100.0
            );
        }

        match clock.poll(Instant::now()) {
            Tick::Wait(d) => std::thread::sleep(d),
            Tick::OnTime => {}
            Tick::Late { behind, skipped } => {
                log::debug!("behind by {:?}, skipped {skipped} frame slots", behind);
                report.dropped += skipped;
                report.dropped_late += skipped;
            }
        }
    }

    report.elapsed = started.elapsed();
    if !composite_samples.is_empty() {
        let sum: f32 = composite_samples.iter().sum();
        report.composite_ms_avg = sum / composite_samples.len() as f32;
        let mut sorted = composite_samples.clone();
        sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let idx = ((sorted.len() as f32 * 0.95) as usize).min(sorted.len() - 1);
        report.composite_ms_p95 = sorted[idx];
        report.coverage_avg = (coverage_sum / composite_samples.len() as f64) as f32;
    }
    Ok(report)
}
