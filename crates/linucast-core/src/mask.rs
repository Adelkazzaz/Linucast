//! Segmentation masks: the alpha channel that decides what stays sharp.
//!
//! The model produces a small mask (typically 256x144 or 160x120). We sample it
//! into the output geometry, threshold it, feather it and blend it over time so
//! the edge does not crawl.

use rayon::prelude::*;

/// Single channel 8-bit mask. 255 means "person", 0 means "background".
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Mask {
    pub width: u32,
    pub height: u32,
    pub data: Vec<u8>,
}

impl Mask {
    pub fn new(width: u32, height: u32) -> Self {
        Self {
            width,
            height,
            data: vec![0u8; (width as usize) * (height as usize)],
        }
    }

    pub fn filled(width: u32, height: u32, value: u8) -> Self {
        Self {
            width,
            height,
            data: vec![value; (width as usize) * (height as usize)],
        }
    }

    pub fn from_data(width: u32, height: u32, data: Vec<u8>) -> Self {
        assert_eq!(
            data.len(),
            (width as usize) * (height as usize),
            "mask size"
        );
        Self {
            width,
            height,
            data,
        }
    }

    pub fn get(&self, x: u32, y: u32) -> u8 {
        self.data[(y as usize) * (self.width as usize) + (x as usize)]
    }

    pub fn set(&mut self, x: u32, y: u32, v: u8) {
        let i = (y as usize) * (self.width as usize) + (x as usize);
        self.data[i] = v;
    }

    /// Synthetic mask used by tests and by `--mask ellipse` demos: a filled
    /// ellipse with a soft border.
    pub fn ellipse(width: u32, height: u32, cx: f32, cy: f32, rx: f32, ry: f32) -> Self {
        let mut m = Self::new(width, height);
        for y in 0..height {
            for x in 0..width {
                let dx = (x as f32 + 0.5 - cx) / rx.max(0.5);
                let dy = (y as f32 + 0.5 - cy) / ry.max(0.5);
                let d = (dx * dx + dy * dy).sqrt();
                let edge = (1.0 - (d - 1.0).abs() * rx.max(ry) * 0.5).clamp(0.0, 1.0);
                let v = if d <= 1.0 { 255.0 } else { edge * 255.0 };
                m.set(x, y, v as u8);
            }
        }
        m
    }

    /// Sample an axis-aligned region of this mask with bilinear filtering.
    /// `x`, `y`, `w`, `h` are in mask pixel coordinates; the result has the
    /// requested output size.
    pub fn sample_region(&self, x: f32, y: f32, w: f32, h: f32, out_w: u32, out_h: u32) -> Mask {
        let mut out = Mask::new(out_w, out_h);
        if out_w == 0 || out_h == 0 || self.width == 0 || self.height == 0 {
            return out;
        }
        let ow = out_w as usize;
        let sw = self.width as usize;
        let sh = self.height as usize;
        let sx = w / out_w as f32;
        let sy = h / out_h as f32;
        let max_x = (sw - 1) as f32;
        let max_y = (sh - 1) as f32;

        // horizontal mapping is row independent: precompute it in fixed point
        let mut x0 = vec![0usize; ow];
        let mut x1 = vec![0usize; ow];
        let mut wx = vec![0u32; ow];
        for ox in 0..ow {
            let fx = (x + (ox as f32 + 0.5) * sx - 0.5).clamp(0.0, max_x);
            let i0 = fx.floor() as usize;
            x0[ox] = i0;
            x1[ox] = (i0 + 1).min(sw - 1);
            wx[ox] = ((fx - i0 as f32) * 256.0).round().clamp(0.0, 256.0) as u32;
        }
        out.data
            .par_chunks_mut(ow)
            .enumerate()
            .for_each(|(oy, row)| {
                let fy = (y + (oy as f32 + 0.5) * sy - 0.5).clamp(0.0, max_y);
                let y0 = fy.floor() as usize;
                let y1 = (y0 + 1).min(sh - 1);
                let wy = ((fy - y0 as f32) * 256.0).round().clamp(0.0, 256.0) as u32;
                let iwy = 256 - wy;
                let row_a = &self.data[y0 * sw..(y0 + 1) * sw];
                let row_b = &self.data[y1 * sw..(y1 + 1) * sw];
                for ox in 0..ow {
                    let a0 = x0[ox];
                    let a1 = x1[ox];
                    let wgt = wx[ox];
                    let iw = 256 - wgt;
                    let top = (row_a[a0] as u32 * iw + row_a[a1] as u32 * wgt + 128) >> 8;
                    let bot = (row_b[a0] as u32 * iw + row_b[a1] as u32 * wgt + 128) >> 8;
                    row[ox] = ((top * iwy + bot * wy + 128) >> 8) as u8;
                }
            });
        out
    }

    fn bilinear(&self, x: f32, y: f32) -> u8 {
        let x0 = x.floor() as u32;
        let y0 = y.floor() as u32;
        let x1 = (x0 + 1).min(self.width - 1);
        let y1 = (y0 + 1).min(self.height - 1);
        let fx = x - x0 as f32;
        let fy = y - y0 as f32;
        let p00 = self.get(x0, y0) as f32;
        let p10 = self.get(x1, y0) as f32;
        let p01 = self.get(x0, y1) as f32;
        let p11 = self.get(x1, y1) as f32;
        let top = p00 + (p10 - p00) * fx;
        let bot = p01 + (p11 - p01) * fx;
        (top + (bot - top) * fy).round().clamp(0.0, 255.0) as u8
    }

    pub fn mean(&self) -> f32 {
        if self.data.is_empty() {
            return 0.0;
        }
        let sum: u64 = self.data.iter().map(|v| *v as u64).sum();
        sum as f32 / self.data.len() as f32
    }

    pub fn mean_abs_diff(&self, other: &Mask) -> f32 {
        if self.width != other.width || self.height != other.height {
            return 255.0;
        }
        let mut sum: u64 = 0;
        for (a, b) in self.data.iter().zip(other.data.iter()) {
            sum += (*a as i32 - *b as i32).unsigned_abs() as u64;
        }
        sum as f32 / self.data.len().max(1) as f32
    }
}

/// Hard threshold: everything above `t` becomes 255, everything else 0.
pub fn threshold(src: &Mask, t: u8) -> Mask {
    let mut out = Mask::new(src.width, src.height);
    out.data
        .par_iter_mut()
        .zip(src.data.par_iter())
        .for_each(|(d, s)| *d = if *s >= t { 255 } else { 0 });
    out
}

#[inline]
fn cl(i: isize, n: usize) -> usize {
    i.clamp(0, n as isize - 1) as usize
}

fn blur_row(src: &[u8], dst: &mut [u8], r: usize) {
    let n = src.len();
    if n == 0 || r == 0 {
        dst[..n].copy_from_slice(&src[..n]);
        return;
    }
    let win = (2 * r + 1) as u32;
    let mut sum: u32 = 0;
    for k in -(r as isize)..=(r as isize) {
        sum += src[cl(k, n)] as u32;
    }
    for x in 0..n {
        dst[x] = (sum / win) as u8;
        let out_idx = cl(x as isize - r as isize, n);
        let in_idx = cl(x as isize + r as isize + 1, n);
        sum = sum + src[in_idx] as u32 - src[out_idx] as u32;
    }
}

/// Separable box blur with clamped edges. One pass.
pub fn box_blur(src: &Mask, radius: u32) -> Mask {
    let w = src.width as usize;
    let h = src.height as usize;
    if radius == 0 || w == 0 || h == 0 {
        return src.clone();
    }
    let r = radius as usize;
    let mut tmp = vec![0u8; w * h];
    tmp.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
        blur_row(&src.data[y * w..(y + 1) * w], row, r);
    });
    let mut out = vec![0u8; w * h];
    let mut col = vec![0u8; h];
    let mut col_out = vec![0u8; h];
    for x in 0..w {
        for y in 0..h {
            col[y] = tmp[y * w + x];
        }
        blur_row(&col, &mut col_out, r);
        for y in 0..h {
            out[y * w + x] = col_out[y];
        }
    }
    Mask::from_data(src.width, src.height, out)
}

/// Three box passes, which approximates a Gaussian well and is much cheaper
/// than a real one at this size.
pub fn feather(src: &Mask, radius: u32) -> Mask {
    if radius == 0 {
        return src.clone();
    }
    let r = ((radius as f32) / 2.0).round().max(1.0) as u32;
    let a = box_blur(src, r);
    let b = box_blur(&a, r);
    box_blur(&b, r)
}

/// Exponential blend of consecutive masks. Snaps when the scene changes so a
/// cut does not leave a ghost of the previous frame for a second.
pub struct TemporalSmoother {
    prev: Mask,
    alpha: f32,
    snap_threshold: f32,
    primed: bool,
}

impl TemporalSmoother {
    pub fn new(alpha: f32) -> Self {
        Self {
            prev: Mask::new(1, 1),
            alpha: alpha.clamp(0.0, 1.0),
            snap_threshold: 60.0,
            primed: false,
        }
    }

    pub fn with_snap_threshold(mut self, t: f32) -> Self {
        self.snap_threshold = t;
        self
    }

    pub fn set_alpha(&mut self, alpha: f32) {
        self.alpha = alpha.clamp(0.0, 1.0);
    }

    pub fn blend(&mut self, cur: &Mask) -> &Mask {
        let changed_shape = self.prev.width != cur.width || self.prev.height != cur.height;
        if !self.primed || changed_shape || self.prev.mean_abs_diff(cur) > self.snap_threshold {
            self.prev = cur.clone();
            self.primed = true;
            return &self.prev;
        }
        let a = self.alpha;
        for (p, c) in self.prev.data.iter_mut().zip(cur.data.iter()) {
            let v = (*p as f32) * (1.0 - a) + (*c as f32) * a;
            *p = v.round().clamp(0.0, 255.0) as u8;
        }
        &self.prev
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn threshold_is_hard() {
        let mut m = Mask::new(3, 1);
        m.data = vec![0, 100, 200];
        let t = threshold(&m, 153);
        assert_eq!(t.data, vec![0, 0, 255]);
    }

    #[test]
    fn ellipse_is_full_inside_and_empty_outside() {
        let m = Mask::ellipse(100, 100, 50.0, 50.0, 20.0, 20.0);
        assert_eq!(m.get(50, 50), 255);
        assert_eq!(m.get(0, 0), 0);
        assert_eq!(m.get(99, 99), 0);
        let mean = m.mean();
        let expected = std::f32::consts::PI * 20.0 * 20.0 / (100.0 * 100.0) * 255.0;
        assert!((mean - expected).abs() < 8.0, "mean {mean} vs {expected}");
    }

    #[test]
    fn box_blur_preserves_constant() {
        let m = Mask::filled(16, 8, 77);
        let b = box_blur(&m, 3);
        assert!(b.data.iter().all(|v| *v == 77));
    }

    #[test]
    fn box_blur_turns_step_into_ramp() {
        let mut m = Mask::new(32, 1);
        for x in 0..32 {
            m.data[x] = if x < 16 { 0 } else { 255 };
        }
        let b = box_blur(&m, 3);
        for x in 1..32 {
            assert!(b.data[x] >= b.data[x - 1], "not monotone at {x}");
        }
        assert!(
            b.data[12] < 20,
            "left of the edge should stay dark: {}",
            b.data[12]
        );
        assert!(
            b.data[20] > 235,
            "right of the edge should stay bright: {}",
            b.data[20]
        );
        let l = b.data[15] as i32;
        let r = b.data[16] as i32;
        assert!((l - (255 - r)).abs() <= 2, "asymmetric ramp {l} vs {r}");
    }

    #[test]
    fn feather_widens_the_ramp() {
        let mut m = Mask::new(64, 1);
        for x in 0..64 {
            m.data[x] = if x < 32 { 0 } else { 255 };
        }
        let one = box_blur(&m, 4);
        let three = feather(&m, 8);
        let span = |mm: &Mask| mm.data.iter().filter(|v| **v > 10 && **v < 245).count();
        assert!(
            span(&three) >= span(&one),
            "three passes should widen the ramp"
        );
        assert!(span(&three) > 10, "ramp should span more than a few pixels");
    }

    #[test]
    fn sample_region_identity() {
        let mut m = Mask::new(8, 8);
        for i in 0..64 {
            m.data[i] = (i * 4) as u8;
        }
        let s = m.sample_region(0.0, 0.0, 8.0, 8.0, 8, 8);
        for i in 0..64 {
            assert!(
                (s.data[i] as i32 - m.data[i] as i32).abs() <= 8,
                "pixel {i}"
            );
        }
    }

    #[test]
    fn sample_region_constant_stays_constant() {
        let m = Mask::filled(4, 4, 200);
        let s = m.sample_region(0.0, 0.0, 4.0, 4.0, 37, 21);
        assert!(s.data.iter().all(|v| *v == 200));
    }

    #[test]
    fn sample_region_half_window_is_centered() {
        let mut m = Mask::new(16, 16);
        for y in 0..16 {
            for x in 8..16 {
                m.set(x, y, 255);
            }
        }
        let right = m.sample_region(8.0, 0.0, 8.0, 16.0, 8, 8);
        assert!(
            right.data.iter().all(|v| *v > 200),
            "right half: {:?}",
            &right.data[..8]
        );
        let left = m.sample_region(0.0, 0.0, 8.0, 16.0, 8, 8);
        assert!(left.data.iter().all(|v| *v < 55));
    }

    #[test]
    fn temporal_smoother_snaps_on_first_frame() {
        let mut s = TemporalSmoother::new(0.3);
        let m = Mask::filled(4, 4, 200);
        assert_eq!(s.blend(&m).data[0], 200);
    }

    #[test]
    fn temporal_smoother_moves_gradually_then_converges() {
        let mut s = TemporalSmoother::new(0.25);
        let first = Mask::filled(4, 4, 200);
        s.blend(&first);
        let target = Mask::filled(4, 4, 255);
        let v1 = s.blend(&target).data[0];
        assert!(v1 > 200 && v1 < 235, "first step should be small, got {v1}");
        let mut last = v1;
        for _ in 0..40 {
            last = s.blend(&target).data[0];
        }
        assert!(last > 250, "should converge, got {last}");
    }

    #[test]
    fn temporal_smoother_snaps_on_scene_change() {
        let mut s = TemporalSmoother::new(0.1);
        let dark = Mask::filled(4, 4, 0);
        s.blend(&dark);
        let bright = Mask::filled(4, 4, 255);
        assert_eq!(
            s.blend(&bright).data[0],
            255,
            "a scene change should snap, not smear"
        );
    }
}

/// A circular crop: the subject inside a circle, everything outside faded by
/// the compositor's feather. Size is the diameter as a fraction of the frame's
/// short side. The mask is built once and reused until the size changes.
#[derive(Clone, Debug)]
pub struct CircleMask {
    width: u32,
    height: u32,
    size: f32,
    mask: Option<Mask>,
}

impl CircleMask {
    pub fn new(width: u32, height: u32, size: f32) -> Self {
        Self {
            width,
            height,
            size: size.clamp(0.2, 1.0),
            mask: None,
        }
    }

    /// Rebuild the mask, e.g. after the size changed in the interface.
    pub fn set_size(&mut self, size: f32) {
        let size = size.clamp(0.2, 1.0);
        if (size - self.size).abs() > f32::EPSILON {
            self.size = size;
            self.mask = None;
        }
    }

    pub fn size(&self) -> f32 {
        self.size
    }

    /// The centre of the circle in frame pixels, where the subject is tracked.
    pub fn center(&self) -> (f32, f32) {
        (self.width as f32 * 0.5, self.height as f32 * 0.5)
    }

    /// The mask itself, built on first use and kept until the size changes.
    pub fn build(&mut self) -> Mask {
        if self.mask.is_none() {
            let short = self.width.min(self.height) as f32;
            let radius = (short * 0.5 * self.size).max(1.0);
            self.mask = Some(Mask::ellipse(
                self.width,
                self.height,
                self.width as f32 * 0.5,
                self.height as f32 * 0.5,
                radius,
                radius,
            ));
        }
        self.mask.clone().expect("mask was just built")
    }
}

#[cfg(test)]
mod circle_tests {
    use super::*;

    #[test]
    fn the_centre_is_inside_and_the_corner_is_not() {
        let mut m = CircleMask::new(64, 48, 0.8);
        let mask = m.build();
        assert!(mask.get(32, 24) > 200);
        assert!(mask.get(0, 0) < 40);
    }

    #[test]
    fn the_size_is_clamped_and_the_centre_is_the_frame_centre() {
        let mut m = CircleMask::new(100, 60, 5.0);
        assert_eq!(m.size(), 1.0);
        m.set_size(0.1);
        assert_eq!(m.size(), 0.2);
        assert_eq!(m.center(), (50.0, 30.0));
    }
}
