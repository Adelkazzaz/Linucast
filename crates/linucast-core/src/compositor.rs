//! The frame compositor: crop and zoom, then blend the person over the effect.
//!
//! Everything here runs at output resolution, after the crop, so a zoomed view
//! costs the same as an unzoomed one and stays sharp.

use std::time::Instant;

use rayon::prelude::*;

use crate::color::RgbImage;
use crate::mask::{feather, threshold, Mask, TemporalSmoother};
use crate::tracker::{crop_rect, CropTracker, RectF};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum BackgroundMode {
    Blur,
    Remove,
    Replace,
}

impl BackgroundMode {
    pub fn parse(s: &str) -> Option<Self> {
        match s.to_ascii_lowercase().as_str() {
            "blur" => Some(BackgroundMode::Blur),
            "remove" | "none" => Some(BackgroundMode::Remove),
            "replace" | "image" => Some(BackgroundMode::Replace),
            _ => None,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            BackgroundMode::Blur => "blur",
            BackgroundMode::Remove => "remove",
            BackgroundMode::Replace => "replace",
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct CompositorConfig {
    pub mode: BackgroundMode,
    /// Blur radius driver, 1..64. Higher is smoother.
    pub blur_strength: u32,
    /// Alpha feather radius in output pixels. 0 disables feathering.
    pub feather_radius: u32,
    /// Mask threshold, 0..255.
    pub threshold: u8,
    /// Temporal alpha blend, 0..1. Higher follows the model faster.
    pub temporal_alpha: f32,
    /// 1.0 is the full frame, 2.0 is a 2x crop.
    pub zoom: f32,
    /// Build the alpha at 1/alpha_scale resolution and upsample it once.
    /// 2 halves the mask work with no visible difference; 1 disables it.
    pub alpha_scale: u32,
}

impl Default for CompositorConfig {
    fn default() -> Self {
        Self {
            mode: BackgroundMode::Blur,
            blur_strength: 25,
            feather_radius: 9,
            threshold: 153,
            temporal_alpha: 0.35,
            zoom: 1.0,
            alpha_scale: 2,
        }
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct CompositeTiming {
    pub sample_us: u64,
    pub mask_us: u64,
    pub effect_us: u64,
    pub blend_us: u64,
}

impl CompositeTiming {
    pub fn total_us(&self) -> u64 {
        self.sample_us + self.mask_us + self.effect_us + self.blend_us
    }

    pub fn total_ms(&self) -> f32 {
        self.total_us() as f32 / 1000.0
    }
}

pub struct Compositor {
    cfg: CompositorConfig,
    out_w: u32,
    out_h: u32,
    work: RgbImage,
    effect: Vec<u8>,
    alpha: Mask,
    smoother: TemporalSmoother,
    tracker: CropTracker,
    background: Option<RgbImage>,
    pub timing: CompositeTiming,
    /// Fraction of the output covered by the person, 0..1.
    pub coverage: f32,
    pub last_crop: RectF,
}

impl Compositor {
    pub fn new(cfg: CompositorConfig, out_w: u32, out_h: u32) -> Self {
        let out_w = out_w.max(2) & !1;
        let out_h = out_h.max(2) & !1;
        Self {
            cfg,
            out_w,
            out_h,
            work: RgbImage::new(out_w, out_h),
            effect: vec![0u8; (out_w as usize) * (out_h as usize) * 3],
            alpha: Mask::filled(out_w, out_h, 255),
            smoother: TemporalSmoother::new(cfg.temporal_alpha),
            tracker: CropTracker::new(),
            background: None,
            timing: CompositeTiming::default(),
            coverage: 1.0,
            last_crop: RectF::new(0.0, 0.0, out_w as f32, out_h as f32),
        }
    }

    pub fn config(&self) -> &CompositorConfig {
        &self.cfg
    }

    pub fn set_config(&mut self, cfg: CompositorConfig) {
        self.cfg = cfg;
        self.smoother.set_alpha(cfg.temporal_alpha);
    }

    pub fn output_size(&self) -> (u32, u32) {
        (self.out_w, self.out_h)
    }

    /// Store a background image, pre-scaled to the output size.
    pub fn set_background(&mut self, img: &RgbImage) {
        let mut scaled = RgbImage::new(self.out_w, self.out_h);
        let rect = RectF::new(0.0, 0.0, img.width as f32, img.height as f32);
        sample_rgb_region(img, rect, &mut scaled);
        self.background = Some(scaled);
    }

    pub fn has_background(&self) -> bool {
        self.background.is_some()
    }

    pub fn reset_tracking(&mut self) {
        self.tracker.reset();
    }

    /// One frame in, one frame out. `mask` is the model output at model
    /// resolution (or None when the model has not produced one yet), `center`
    /// is the face centre in camera pixels, `dt` is seconds since the last frame.
    pub fn process(
        &mut self,
        frame: &RgbImage,
        mask: Option<&Mask>,
        center: Option<(f32, f32)>,
        dt: f32,
    ) -> &RgbImage {
        // 1. crop and zoom
        let t0 = Instant::now();
        let (cx, cy) = self.tracker.update(center, dt);
        let rect = crop_rect(
            cx,
            cy,
            self.cfg.zoom,
            frame.width,
            frame.height,
            self.out_w,
            self.out_h,
        );
        self.last_crop = rect;
        sample_rgb_region(frame, rect, &mut self.work);
        let t1 = Instant::now();
        self.timing.sample_us = t1.duration_since(t0).as_micros() as u64;

        // 2. alpha
        let t2 = Instant::now();
        // No mask means nothing has been identified as the subject, so the whole
        // frame is background and the effect covers all of it. Passing the frame
        // through unchanged here made `--mask none --mode blur` a silent no-op,
        // which is not what the word "blur" means to anyone.
        let empty_mask;
        let mask = match mask {
            None => {
                empty_mask = Mask::new(frame.width, frame.height);
                &empty_mask
            }
            Some(m) => m,
        };
        let sx = mask.width as f32 / frame.width.max(1) as f32;
        let sy = mask.height as f32 / frame.height.max(1) as f32;
        // Work the alpha at a reduced resolution: it is smooth by nature, so a
        // bilinear upsample at the end is invisible and the threshold, the
        // feather and the temporal blend all cost 1/scale^2 of what they did.
        let scale = self.cfg.alpha_scale.max(1);
        let aw = (self.out_w / scale).max(8) & !1;
        let ah = (self.out_h / scale).max(8) & !1;
        let sampled =
            mask.sample_region(rect.x * sx, rect.y * sy, rect.w * sx, rect.h * sy, aw, ah);
        let hard = threshold(&sampled, self.cfg.threshold);
        let soft = if self.cfg.feather_radius > 0 {
            feather(&hard, (self.cfg.feather_radius / scale).max(1))
        } else {
            hard
        };
        let smoothed = self.smoother.blend(&soft).clone();
        if scale == 1 {
            self.alpha = smoothed;
        } else {
            self.alpha =
                smoothed.sample_region(0.0, 0.0, aw as f32, ah as f32, self.out_w, self.out_h);
        }
        let t3 = Instant::now();
        self.timing.mask_us = t3.duration_since(t2).as_micros() as u64;

        let person = self.alpha.data.iter().filter(|v| **v > 127).count();
        self.coverage = person as f32 / self.alpha.data.len().max(1) as f32;

        // Nothing to do when the whole frame is the person.
        if person == self.alpha.data.len() {
            self.timing.effect_us = 0;
            self.timing.blend_us = 0;
            return &self.work;
        }

        // 3. the effect image
        let t4 = Instant::now();
        match self.cfg.mode {
            BackgroundMode::Remove => {
                self.effect.iter_mut().for_each(|v| *v = 0);
            }
            BackgroundMode::Replace => match &self.background {
                Some(bg) => self.effect.copy_from_slice(&bg.data),
                None => self.effect.iter_mut().for_each(|v| *v = 0),
            },
            BackgroundMode::Blur => {
                self.effect = blur_rgb(&self.work, self.cfg.blur_strength);
            }
        }
        let t5 = Instant::now();
        self.timing.effect_us = t5.duration_since(t4).as_micros() as u64;

        // 4. blend, one row per worker
        let ow = self.out_w as usize;
        let row_bytes = ow * 3;
        self.work
            .data
            .par_chunks_mut(row_bytes)
            .enumerate()
            .for_each(|(y, row)| {
                let alpha_row = &self.alpha.data[y * ow..(y + 1) * ow];
                let effect_row = &self.effect[y * row_bytes..(y + 1) * row_bytes];
                for (x, a) in alpha_row.iter().enumerate() {
                    let a = *a as u32;
                    if a == 255 {
                        continue;
                    }
                    let inv = 255 - a;
                    let base = x * 3;
                    for c in 0..3 {
                        let fg = row[base + c] as u32;
                        let bg = effect_row[base + c] as u32;
                        row[base + c] = ((fg * a + bg * inv + 127) / 255) as u8;
                    }
                }
            });
        self.timing.blend_us = t5.elapsed().as_micros() as u64;
        &self.work
    }
}

/// Bilinear sample of a source rectangle into a destination image. Used both for
/// crop and zoom and for scaling a background image.
pub fn sample_rgb_region(src: &RgbImage, r: RectF, dst: &mut RgbImage) {
    let ow = dst.width as usize;
    let oh = dst.height as usize;
    if ow == 0 || oh == 0 || src.width == 0 || src.height == 0 {
        return;
    }
    let identity = r.x.abs() < 1e-3
        && r.y.abs() < 1e-3
        && (r.w - src.width as f32).abs() < 1e-3
        && (r.h - src.height as f32).abs() < 1e-3
        && src.width == dst.width
        && src.height == dst.height;
    if identity {
        dst.data.copy_from_slice(&src.data);
        return;
    }
    let sw = src.width as usize;
    let sh = src.height as usize;
    let sx = r.w / ow as f32;
    let sy = r.h / oh as f32;
    let max_x = (sw - 1) as f32;
    let max_y = (sh - 1) as f32;

    // The horizontal mapping is the same for every row, so compute it once and
    // keep the weights in 8-bit fixed point. The inner loop is then integer only.
    let mut x0 = vec![0usize; ow];
    let mut x1 = vec![0usize; ow];
    let mut wx = vec![0u32; ow];
    for ox in 0..ow {
        let fx = (r.x + (ox as f32 + 0.5) * sx - 0.5).clamp(0.0, max_x);
        let i0 = fx.floor() as usize;
        x0[ox] = i0 * 3;
        x1[ox] = (i0 + 1).min(sw - 1) * 3;
        wx[ox] = ((fx - i0 as f32) * 256.0).round().clamp(0.0, 256.0) as u32;
    }

    let row_bytes = ow * 3;
    dst.data
        .par_chunks_mut(row_bytes)
        .enumerate()
        .for_each(|(oy, row)| {
            let fy = (r.y + (oy as f32 + 0.5) * sy - 0.5).clamp(0.0, max_y);
            let y0 = fy.floor() as usize;
            let y1 = (y0 + 1).min(sh - 1);
            let wy = ((fy - y0 as f32) * 256.0).round().clamp(0.0, 256.0) as u32;
            let iwy = 256 - wy;
            let row_a = &src.data[y0 * sw * 3..(y0 + 1) * sw * 3];
            let row_b = &src.data[y1 * sw * 3..(y1 + 1) * sw * 3];
            for ox in 0..ow {
                let a0 = x0[ox];
                let a1 = x1[ox];
                let w = wx[ox];
                let iw = 256 - w;
                let o = ox * 3;
                for c in 0..3 {
                    let top = (row_a[a0 + c] as u32 * iw + row_a[a1 + c] as u32 * w + 128) >> 8;
                    let bot = (row_b[a0 + c] as u32 * iw + row_b[a1 + c] as u32 * w + 128) >> 8;
                    row[o + c] = ((top * iwy + bot * wy + 128) >> 8) as u8;
                }
            }
        });
}

#[inline]
fn cl(i: isize, n: usize) -> usize {
    i.clamp(0, n as isize - 1) as usize
}

/// In-place separable box blur over an interleaved buffer with `c` channels.
fn box_blur(buf: &mut [u8], w: usize, h: usize, c: usize, r: usize) {
    if r == 0 || w == 0 || h == 0 || c == 0 {
        return;
    }
    let win = (2 * r + 1) as u32;
    let mut tmp = vec![0u8; buf.len()];
    // horizontal
    for y in 0..h {
        for ch in 0..c {
            let mut sum: u32 = 0;
            for k in -(r as isize)..=(r as isize) {
                sum += buf[(y * w + cl(k, w)) * c + ch] as u32;
            }
            for x in 0..w {
                tmp[(y * w + x) * c + ch] = (sum / win) as u8;
                let out_i = cl(x as isize - r as isize, w);
                let in_i = cl(x as isize + r as isize + 1, w);
                sum = sum + buf[(y * w + in_i) * c + ch] as u32
                    - buf[(y * w + out_i) * c + ch] as u32;
            }
        }
    }
    // vertical
    for x in 0..w {
        for ch in 0..c {
            let mut sum: u32 = 0;
            for k in -(r as isize)..=(r as isize) {
                sum += tmp[(cl(k, h) * w + x) * c + ch] as u32;
            }
            for y in 0..h {
                buf[(y * w + x) * c + ch] = (sum / win) as u8;
                let out_i = cl(y as isize - r as isize, h);
                let in_i = cl(y as isize + r as isize + 1, h);
                sum = sum + tmp[(in_i * w + x) * c + ch] as u32
                    - tmp[(out_i * w + x) * c + ch] as u32;
            }
        }
    }
}

/// Blur the way a background blur should look: downsample, blur small, upsample.
/// A 51x51 Gaussian at full resolution was the most expensive thing in the old
/// frame path; this is a fraction of the cost and looks the same.
pub fn blur_rgb(img: &RgbImage, strength: u32) -> Vec<u8> {
    let ds = 4usize;
    let w = img.width as usize;
    let h = img.height as usize;
    let lw = (w / ds).max(1);
    let lh = (h / ds).max(1);
    let mut small = vec![0u8; lw * lh * 3];
    for ly in 0..lh {
        for lx in 0..lw {
            let mut sum = [0u32; 3];
            let mut n = 0u32;
            for y in (ly * ds)..((ly + 1) * ds).min(h) {
                for x in (lx * ds)..((lx + 1) * ds).min(w) {
                    let i = (y * w + x) * 3;
                    sum[0] += img.data[i] as u32;
                    sum[1] += img.data[i + 1] as u32;
                    sum[2] += img.data[i + 2] as u32;
                    n += 1;
                }
            }
            let n = n.max(1);
            let o = (ly * lw + lx) * 3;
            small[o] = (sum[0] / n) as u8;
            small[o + 1] = (sum[1] / n) as u8;
            small[o + 2] = (sum[2] / n) as u8;
        }
    }
    // The radius follows the frame's short side, so the same strength blurs the
    // same fraction of the picture at 480p and at 720p instead of half as much
    // at the larger size. 0.12 puts the default strength (25) at roughly a
    // twentieth of the short side, three passes deep: a background you can read
    // through but cannot recognise.
    let short = img.width.min(img.height) as f32;
    let r = ((strength as f32 / 64.0) * (short / ds as f32) * 0.12)
        .round()
        .clamp(1.0, 48.0) as usize;
    box_blur(&mut small, lw, lh, 3, r);
    box_blur(&mut small, lw, lh, 3, r);
    box_blur(&mut small, lw, lh, 3, r);

    let mut out = vec![0u8; w * h * 3];
    let mut x0 = vec![0usize; w];
    let mut x1 = vec![0usize; w];
    let mut wx = vec![0u32; w];
    for ox in 0..w {
        let fx = ((ox as f32 + 0.5) / ds as f32 - 0.5).clamp(0.0, (lw - 1) as f32);
        let i0 = fx.floor() as usize;
        x0[ox] = i0 * 3;
        x1[ox] = (i0 + 1).min(lw - 1) * 3;
        wx[ox] = ((fx - i0 as f32) * 256.0).round().clamp(0.0, 256.0) as u32;
    }
    out.par_chunks_mut(w * 3).enumerate().for_each(|(oy, row)| {
        let fy = ((oy as f32 + 0.5) / ds as f32 - 0.5).clamp(0.0, (lh - 1) as f32);
        let y0 = fy.floor() as usize;
        let y1 = (y0 + 1).min(lh - 1);
        let wy = ((fy - y0 as f32) * 256.0).round().clamp(0.0, 256.0) as u32;
        let iwy = 256 - wy;
        let row_a = &small[y0 * lw * 3..(y0 + 1) * lw * 3];
        let row_b = &small[y1 * lw * 3..(y1 + 1) * lw * 3];
        for ox in 0..w {
            let a0 = x0[ox];
            let a1 = x1[ox];
            let wgt = wx[ox];
            let iw = 256 - wgt;
            let o = ox * 3;
            for c in 0..3 {
                let top = (row_a[a0 + c] as u32 * iw + row_a[a1 + c] as u32 * wgt + 128) >> 8;
                let bot = (row_b[a0 + c] as u32 * iw + row_b[a1 + c] as u32 * wgt + 128) >> 8;
                row[o + c] = ((top * iwy + bot * wy + 128) >> 8) as u8;
            }
        }
    });
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn checkerboard(w: u32, h: u32, block: u32) -> RgbImage {
        let mut img = RgbImage::new(w, h);
        for y in 0..h {
            for x in 0..w {
                let on = ((x / block) + (y / block)) % 2 == 0;
                let v = if on { 240 } else { 15 };
                img.set_pixel(x, y, [v, v, v]);
            }
        }
        img
    }

    fn variance(img: &RgbImage) -> f32 {
        let n = (img.width * img.height) as f32;
        let mean: f32 = img.data.iter().step_by(3).map(|v| *v as f32).sum::<f32>() / n;
        img.data
            .iter()
            .step_by(3)
            .map(|v| {
                let d = *v as f32 - mean;
                d * d
            })
            .sum::<f32>()
            / n
    }

    #[test]
    fn no_mask_is_treated_as_no_subject() {
        // Deliberate change: with no mask the whole frame is background, so the
        // effect applies everywhere. This used to pass the frame through
        // untouched, which made `--mask none --mode blur` a silent no-op.
        let mut cfg = CompositorConfig::default();
        cfg.mode = BackgroundMode::Remove;
        let mut c = Compositor::new(cfg, 32, 16);
        let frame = checkerboard(32, 16, 4);
        let out = c.process(&frame, None, None, 1.0 / 30.0).clone();
        assert!(
            out.data.iter().all(|v| *v == 0),
            "expected the frame removed"
        );
        assert!(c.coverage < 0.01);
    }

    #[test]
    fn full_mask_passes_the_frame_through() {
        let mut c = Compositor::new(CompositorConfig::default(), 32, 16);
        let frame = checkerboard(32, 16, 4);
        let mask = Mask::filled(8, 4, 255);
        let out = c.process(&frame, Some(&mask), None, 1.0 / 30.0).clone();
        assert_eq!(out.data, frame.data);
        assert!((c.coverage - 1.0).abs() < 1e-6);
    }

    #[test]
    fn empty_mask_removes_everything() {
        let mut cfg = CompositorConfig::default();
        cfg.mode = BackgroundMode::Remove;
        let mut c = Compositor::new(cfg, 32, 16);
        let frame = checkerboard(32, 16, 4);
        let mask = Mask::filled(8, 4, 0);
        let out = c.process(&frame, Some(&mask), None, 1.0 / 30.0).clone();
        assert!(out.data.iter().all(|v| *v == 0), "expected black");
        assert!(c.coverage < 0.01);
    }

    #[test]
    fn empty_mask_replaces_with_background() {
        let mut cfg = CompositorConfig::default();
        cfg.mode = BackgroundMode::Replace;
        let mut c = Compositor::new(cfg, 32, 16);
        c.set_background(&RgbImage::filled(64, 32, [7, 200, 9]));
        let frame = checkerboard(32, 16, 4);
        let mask = Mask::filled(8, 4, 0);
        let out = c.process(&frame, Some(&mask), None, 1.0 / 30.0).clone();
        for px in out.data.chunks_exact(3) {
            assert_eq!(px, &[7, 200, 9]);
        }
    }

    #[test]
    fn empty_mask_blurs_and_kills_detail() {
        let mut cfg = CompositorConfig::default();
        cfg.mode = BackgroundMode::Blur;
        cfg.blur_strength = 30;
        cfg.feather_radius = 0;
        let mut c = Compositor::new(cfg, 64, 32);
        let frame = checkerboard(64, 32, 2);
        let before = variance(&frame);
        let mask = Mask::filled(16, 8, 0);
        let out = c.process(&frame, Some(&mask), None, 1.0 / 30.0).clone();
        let after = variance(&out);
        assert!(
            after < before * 0.2,
            "blur should flatten the checkerboard: {before} -> {after}"
        );
    }

    /// A black-left, white-right frame: the cleanest way to see how wide the
    /// blur smears an edge.
    fn step_edge(w: u32, h: u32) -> RgbImage {
        let mut img = RgbImage::new(w, h);
        for y in 0..h {
            for x in 0..w {
                let v = if x < w / 2 { 0u8 } else { 255u8 };
                let i = ((y * w + x) * 3) as usize;
                img.data[i] = v;
                img.data[i + 1] = v;
                img.data[i + 2] = v;
            }
        }
        img
    }

    /// Width in pixels of the 10%-to-90% transition across the middle row.
    fn edge_width(img: &RgbImage) -> f32 {
        let y = img.height / 2;
        let row: Vec<u8> = (0..img.width)
            .map(|x| img.data[((y * img.width + x) * 3) as usize])
            .collect();
        let lo = row.iter().position(|v| *v as f32 > 25.5).unwrap_or(0) as f32;
        let hi = row
            .iter()
            .rposition(|v| (*v as f32) < 229.5)
            .unwrap_or(row.len() - 1) as f32;
        (hi - lo).max(1.0)
    }

    #[test]
    fn no_mask_means_the_whole_frame_is_background() {
        let mut cfg = CompositorConfig::default();
        cfg.mode = BackgroundMode::Blur;
        cfg.blur_strength = 30;
        cfg.feather_radius = 0;
        let mut c = Compositor::new(cfg, 64, 32);
        let frame = checkerboard(64, 32, 2);
        let before = variance(&frame);
        let out = c.process(&frame, None, None, 1.0 / 30.0).clone();
        let after = variance(&out);
        assert!(
            after < before * 0.2,
            "no mask must blur the frame, not pass it through: {before} -> {after}"
        );
    }

    #[test]
    fn blur_strength_means_the_same_at_any_resolution() {
        let small = RgbImage::from_rgb(640, 480, blur_rgb(&step_edge(640, 480), 25));
        let large = RgbImage::from_rgb(1280, 720, blur_rgb(&step_edge(1280, 720), 25));
        let small_rel = edge_width(&small) / 480.0;
        let large_rel = edge_width(&large) / 720.0;
        println!(
            "edge width at strength 25: 640x480 {:.1} px ({:.2}% of the short side), \
             1280x720 {:.1} px ({:.2}% of the short side)",
            edge_width(&small),
            small_rel * 100.0,
            edge_width(&large),
            large_rel * 100.0
        );
        let spread = (small_rel - large_rel).abs() / small_rel.max(large_rel);
        assert!(
            spread < 0.25,
            "the same strength should blur the same fraction of the frame: \
             480p {small_rel:.4} vs 720p {large_rel:.4} of the short side"
        );
    }

    #[test]
    fn half_mask_keeps_one_side_and_removes_the_other() {
        let mut cfg = CompositorConfig::default();
        cfg.mode = BackgroundMode::Remove;
        cfg.feather_radius = 0;
        let mut c = Compositor::new(cfg, 32, 16);
        let frame = RgbImage::filled(32, 16, [180, 180, 180]);
        let mut mask = Mask::new(32, 16);
        for y in 0..16 {
            for x in 0..16 {
                mask.set(x, y, 255);
            }
        }
        let out = c.process(&frame, Some(&mask), None, 1.0 / 30.0).clone();
        assert_eq!(
            out.pixel(2, 8),
            [180, 180, 180],
            "person side should be untouched"
        );
        assert_eq!(
            out.pixel(29, 8),
            [0, 0, 0],
            "background side should be black"
        );
    }

    #[test]
    fn feathering_makes_a_soft_edge() {
        let mut cfg = CompositorConfig::default();
        cfg.mode = BackgroundMode::Remove;
        cfg.feather_radius = 8;
        let mut c = Compositor::new(cfg, 64, 16);
        let frame = RgbImage::filled(64, 16, [255, 255, 255]);
        let mut mask = Mask::new(64, 16);
        for y in 0..16 {
            for x in 0..32 {
                mask.set(x, y, 255);
            }
        }
        let out = c.process(&frame, Some(&mask), None, 1.0 / 30.0).clone();
        let row: Vec<u8> = (0..64).map(|x| out.pixel(x, 8)[0]).collect();
        let ramp = row.iter().filter(|v| **v > 10 && **v < 245).count();
        assert!(ramp >= 6, "expected a soft ramp, got {ramp} px: {row:?}");
    }

    #[test]
    fn zoom_samples_the_centre() {
        // horizontal gradient 0..255 across the width
        let mut frame = RgbImage::new(64, 32);
        for y in 0..32 {
            for x in 0..64 {
                let v = (x * 4) as u8;
                frame.set_pixel(x, y, [v, 0, 0]);
            }
        }
        let mut cfg = CompositorConfig::default();
        cfg.zoom = 2.0;
        let mut c = Compositor::new(cfg, 64, 32);
        // a mask that says the whole frame is the subject, so this test is about
        // where the crop samples, not about the effect
        let mask = Mask::filled(8, 4, 255);
        let out = c
            .process(&frame, Some(&mask), Some((32.0, 16.0)), 1.0 / 30.0)
            .clone();
        // zoom 2 about the centre: the crop is 32x16 starting at x=16, so the
        // output's left edge is frame x=15.75 (gradient 4/px) and the right edge
        // is frame x=47.75
        let first = out.pixel(0, 16)[0];
        let last = out.pixel(63, 16)[0];
        assert!((first as i32 - 63).abs() <= 6, "first {first}");
        assert!((last as i32 - 191).abs() <= 6, "last {last}");
        assert!(
            (c.last_crop.w - 32.0).abs() < 0.01,
            "crop {:?}",
            c.last_crop
        );
    }

    #[test]
    fn zoom_extremes_do_not_panic() {
        let frame = checkerboard(64, 32, 4);
        for zoom in [1.0, 1.2, 3.0, 40.0] {
            for center in [(0.0, 0.0), (64.0, 32.0), (-50.0, 900.0)] {
                let mut cfg = CompositorConfig::default();
                cfg.zoom = zoom;
                let mut c = Compositor::new(cfg, 32, 32);
                let out = c.process(&frame, None, Some(center), 1.0 / 30.0).clone();
                assert_eq!(out.width, 32);
                assert_eq!(out.height, 32);
            }
        }
    }

    #[test]
    fn small_mask_upsamples_to_output() {
        let mut cfg = CompositorConfig::default();
        cfg.mode = BackgroundMode::Remove;
        let mut c = Compositor::new(cfg, 64, 32);
        let frame = RgbImage::filled(128, 64, [255, 255, 255]);
        let mask = Mask::filled(32, 16, 0);
        let out = c.process(&frame, Some(&mask), None, 1.0 / 30.0).clone();
        assert!(out.data.iter().all(|v| *v == 0));
        assert!(c.coverage < 0.01);
    }

    #[test]
    fn timing_is_recorded() {
        let mut c = Compositor::new(CompositorConfig::default(), 64, 32);
        let frame = checkerboard(64, 32, 4);
        let mask = Mask::filled(16, 8, 0);
        c.process(&frame, Some(&mask), None, 1.0 / 30.0);
        // every stage ran; the numbers are wall clock so just check the sum is sane
        assert!(c.timing.total_us() < 1_000_000);
    }

    #[test]
    fn blur_preserves_size_and_reduces_detail() {
        let img = checkerboard(37, 21, 3);
        let before = variance(&img);
        let out = blur_rgb(&img, 25);
        assert_eq!(out.len(), img.data.len());
        let blurred = RgbImage::from_rgb(img.width, img.height, out);
        let after = variance(&blurred);
        assert!(
            after < before * 0.1,
            "variance should collapse: {before} -> {after}"
        );
        let mean_in: f32 = img.data.iter().step_by(3).map(|v| *v as f32).sum::<f32>()
            / (img.width * img.height) as f32;
        let mean_out: f32 = blurred
            .data
            .iter()
            .step_by(3)
            .map(|v| *v as f32)
            .sum::<f32>()
            / (img.width * img.height) as f32;
        assert!(
            (mean_in - mean_out).abs() < 6.0,
            "mean drifted {mean_in} -> {mean_out}"
        );
    }
}
