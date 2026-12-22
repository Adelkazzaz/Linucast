//! Crop tracking.
//!
//! The old code smoothed the face centre with a plain exponential average, which
//! forces a choice between lag and jitter. A constant velocity Kalman filter
//! gives both: it predicts where the face is going and corrects with the
//! measurement, so the crop leads a moving face instead of trailing it.

/// Axis-aligned rectangle in float pixels.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct RectF {
    pub x: f32,
    pub y: f32,
    pub w: f32,
    pub h: f32,
}

impl RectF {
    pub fn new(x: f32, y: f32, w: f32, h: f32) -> Self {
        Self { x, y, w, h }
    }
}

/// 1-D constant velocity Kalman filter: state is (position, velocity).
#[derive(Clone, Copy, Debug)]
pub struct Kalman1D {
    pub x: f32,
    pub v: f32,
    p00: f32,
    p01: f32,
    p10: f32,
    p11: f32,
    q: f32,
    r: f32,
}

impl Kalman1D {
    /// `q` is process noise (how much the target can accelerate), `r` is
    /// measurement noise (how much the detector jitters), both in pixels.
    pub fn new(q: f32, r: f32, initial: f32) -> Self {
        Self {
            x: initial,
            v: 0.0,
            p00: 1.0,
            p01: 0.0,
            p10: 0.0,
            p11: 1.0,
            q: q.max(1e-6),
            r: r.max(1e-6),
        }
    }

    pub fn position(&self) -> f32 {
        self.x
    }

    pub fn velocity(&self) -> f32 {
        self.v
    }

    pub fn predict(&mut self, dt: f32) {
        if !dt.is_finite() {
            return;
        }
        let dt = dt.max(0.0);
        if dt == 0.0 {
            return;
        }
        // x = F x
        self.x += self.v * dt;
        // P = F P F^T + Q
        let p00 = self.p00 + dt * (self.p10 + self.p01) + dt * dt * self.p11;
        let p01 = self.p01 + dt * self.p11;
        let p10 = self.p10 + dt * self.p11;
        let p11 = self.p11;
        self.p00 = p00 + self.q * dt * dt * dt / 3.0;
        self.p01 = p01 + self.q * dt * dt / 2.0;
        self.p10 = p10 + self.q * dt * dt / 2.0;
        self.p11 = p11 + self.q * dt;
    }

    pub fn update(&mut self, z: f32) {
        if !z.is_finite() {
            return;
        }
        let s = self.p00 + self.r;
        if !s.is_finite() || s <= 0.0 {
            self.x = z;
            return;
        }
        let k0 = self.p00 / s;
        let k1 = self.p10 / s;
        let y = z - self.x;
        self.x += k0 * y;
        self.v += k1 * y;
        let p00 = (1.0 - k0) * self.p00;
        let p01 = (1.0 - k0) * self.p01;
        let p10 = self.p10 - k1 * self.p00;
        let p11 = self.p11 - k1 * self.p01;
        self.p00 = p00.max(1e-6);
        self.p01 = p01;
        self.p10 = p10;
        self.p11 = p11.max(1e-6);
        if !self.x.is_finite() {
            self.x = z;
            self.v = 0.0;
        }
    }
}

/// Keeps a stable crop centre for one face.
pub struct CropTracker {
    kx: Option<Kalman1D>,
    ky: Option<Kalman1D>,
    q: f32,
    r: f32,
    misses: u32,
}

impl Default for CropTracker {
    fn default() -> Self {
        Self::new()
    }
}

impl CropTracker {
    pub fn new() -> Self {
        Self {
            kx: None,
            ky: None,
            q: 220.0,
            r: 12.0,
            misses: 0,
        }
    }

    pub fn with_noise(q: f32, r: f32) -> Self {
        Self {
            kx: None,
            ky: None,
            q,
            r,
            misses: 0,
        }
    }

    /// `target` is the detected centre in frame pixels, or None when the
    /// detector found nothing this frame. The filter coasts through misses.
    pub fn update(&mut self, target: Option<(f32, f32)>, dt: f32) -> (f32, f32) {
        let (kx, ky) = match (&mut self.kx, &mut self.ky) {
            (Some(kx), Some(ky)) => (kx, ky),
            _ => {
                let (cx, cy) = target.unwrap_or((0.0, 0.0));
                self.kx = Some(Kalman1D::new(self.q, self.r, cx));
                self.ky = Some(Kalman1D::new(self.q, self.r, cy));
                self.misses = 0;
                return (cx, cy);
            }
        };
        kx.predict(dt);
        ky.predict(dt);
        match target {
            Some((cx, cy)) => {
                kx.update(cx);
                ky.update(cy);
                self.misses = 0;
            }
            None => {
                self.misses = self.misses.saturating_add(1);
                if self.misses > 60 {
                    // too long without a detection: stop coasting, hold position
                    kx.v = 0.0;
                    ky.v = 0.0;
                }
            }
        }
        (kx.position(), ky.position())
    }

    pub fn misses(&self) -> u32 {
        self.misses
    }

    pub fn reset(&mut self) {
        self.kx = None;
        self.ky = None;
        self.misses = 0;
    }
}

/// The source rectangle to sample for a given zoom and centre, clamped so it
/// always stays inside the frame and always matches the output aspect ratio.
pub fn crop_rect(
    cx: f32,
    cy: f32,
    zoom: f32,
    frame_w: u32,
    frame_h: u32,
    out_w: u32,
    out_h: u32,
) -> RectF {
    let fw = frame_w.max(1) as f32;
    let fh = frame_h.max(1) as f32;
    let zoom = if zoom.is_finite() { zoom.max(1.0) } else { 1.0 };
    let out_aspect = (out_w.max(1) as f32) / (out_h.max(1) as f32);

    let mut crop_h = fh / zoom;
    let mut crop_w = crop_h * out_aspect;
    if crop_w > fw {
        crop_w = fw;
        crop_h = crop_w / out_aspect;
    }
    if crop_h > fh {
        crop_h = fh;
        crop_w = crop_h * out_aspect;
    }
    let cx = if cx.is_finite() { cx } else { fw / 2.0 };
    let cy = if cy.is_finite() { cy } else { fh / 2.0 };
    let x = (cx - crop_w / 2.0).clamp(0.0, (fw - crop_w).max(0.0));
    let y = (cy - crop_h / 2.0).clamp(0.0, (fh - crop_h).max(0.0));
    RectF::new(x, y, crop_w, crop_h)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn crop_rect_zoom_one_is_full_frame_same_aspect() {
        let r = crop_rect(640.0, 360.0, 1.0, 1280, 720, 1280, 720);
        assert_eq!(r, RectF::new(0.0, 0.0, 1280.0, 720.0));
    }

    #[test]
    fn crop_rect_zoom_two_is_half() {
        let r = crop_rect(640.0, 360.0, 2.0, 1280, 720, 1280, 720);
        assert!((r.w - 640.0).abs() < 0.01, "w={}", r.w);
        assert!((r.h - 360.0).abs() < 0.01, "h={}", r.h);
        assert!((r.x - 320.0).abs() < 0.01, "x={}", r.x);
        assert!((r.y - 180.0).abs() < 0.01, "y={}", r.y);
    }

    #[test]
    fn crop_rect_clamps_at_the_edges() {
        let r = crop_rect(0.0, 0.0, 2.0, 1280, 720, 1280, 720);
        assert_eq!(r.x, 0.0);
        assert_eq!(r.y, 0.0);
        let r = crop_rect(5000.0, 5000.0, 2.0, 1280, 720, 1280, 720);
        assert!((r.x + r.w - 1280.0).abs() < 0.01);
        assert!((r.y + r.h - 720.0).abs() < 0.01);
    }

    #[test]
    fn crop_rect_handles_aspect_mismatch() {
        // 4:3 camera into 16:9 output: crop the full width, shorter height
        let r = crop_rect(320.0, 240.0, 1.0, 640, 480, 1280, 720);
        assert!((r.w - 640.0).abs() < 0.01);
        assert!((r.h - 360.0).abs() < 0.01);
        assert!(r.y >= 0.0 && r.y + r.h <= 480.0);
        // and the other way round
        let r = crop_rect(640.0, 360.0, 1.0, 1280, 720, 640, 480);
        assert!((r.h - 720.0).abs() < 0.01);
        assert!((r.w - 960.0).abs() < 0.01);
    }

    #[test]
    fn crop_rect_survives_nonsense() {
        let r = crop_rect(f32::NAN, f32::INFINITY, f32::NAN, 0, 0, 0, 0);
        assert!(r.w.is_finite() && r.h.is_finite());
        let r = crop_rect(10.0, 10.0, 0.0, 640, 480, 640, 480);
        assert_eq!(r.w, 640.0);
    }

    #[test]
    fn kalman_converges_on_constant_measurement() {
        let mut k = Kalman1D::new(100.0, 10.0, 0.0);
        for _ in 0..60 {
            k.predict(1.0 / 30.0);
            k.update(100.0);
        }
        assert!((k.position() - 100.0).abs() < 0.5, "pos={}", k.position());
        assert!(k.velocity().abs() < 5.0, "vel={}", k.velocity());
    }

    #[test]
    fn kalman_leads_a_moving_target() {
        // target moves 10 px per frame; after settling the filter should carry
        // a velocity estimate close to 300 px/s and predict ahead of a lagged
        // measurement.
        let mut k = Kalman1D::new(500.0, 4.0, 0.0);
        let dt = 1.0 / 30.0;
        let mut z = 0.0;
        for _ in 0..120 {
            k.predict(dt);
            z += 10.0;
            k.update(z);
        }
        let v = k.velocity();
        assert!(
            (v - 300.0).abs() < 60.0,
            "velocity {v} should be near 300 px/s"
        );
    }

    #[test]
    fn kalman_step_response_does_not_explode() {
        let mut k = Kalman1D::new(100.0, 10.0, 0.0);
        for _ in 0..10 {
            k.predict(1.0 / 30.0);
            k.update(0.0);
        }
        let mut max = 0.0f32;
        for _ in 0..30 {
            k.predict(1.0 / 30.0);
            k.update(200.0);
            max = max.max(k.position());
        }
        // an aggressive filter (q=100, r=10) overshoots a step; it must not run away
        assert!(max < 260.0, "overshoot {max}");
        assert!(k.position() > 190.0);
    }

    #[test]
    fn kalman_survives_zero_dt_and_garbage() {
        let mut k = Kalman1D::new(100.0, 10.0, 5.0);
        k.predict(0.0);
        assert_eq!(k.position(), 5.0);
        k.update(f32::NAN);
        assert!(k.position().is_finite(), "position went non-finite");
        k.predict(f32::INFINITY);
        assert!(
            k.position().is_finite(),
            "position went non-finite after inf dt"
        );
    }

    #[test]
    fn tracker_holds_through_misses() {
        let mut t = CropTracker::new();
        for _ in 0..10 {
            t.update(Some((100.0, 100.0)), 1.0 / 30.0);
        }
        let (x, y) = t.update(None, 1.0 / 30.0);
        assert!((x - 100.0).abs() < 5.0, "x={x}");
        assert!((y - 100.0).abs() < 5.0, "y={y}");
        assert_eq!(t.misses(), 1);
    }

    #[test]
    fn tracker_first_frame_has_no_lag() {
        let mut t = CropTracker::new();
        let (x, y) = t.update(Some((300.0, 200.0)), 1.0 / 30.0);
        assert_eq!((x, y), (300.0, 200.0));
    }
}
