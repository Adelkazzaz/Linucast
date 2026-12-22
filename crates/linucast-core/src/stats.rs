//! Frame rate and timing counters.

use std::time::Instant;

/// Instantaneous rate with exponential smoothing, so the number a user sees
/// does not flicker.
pub struct RateMeter {
    last: Option<Instant>,
    ema: f32,
    alpha: f32,
    pub count: u64,
}

impl RateMeter {
    pub fn new() -> Self {
        Self {
            last: None,
            ema: 0.0,
            alpha: 0.15,
            count: 0,
        }
    }

    pub fn tick(&mut self, now: Instant) -> f32 {
        self.count += 1;
        match self.last {
            None => {
                self.last = Some(now);
                self.ema
            }
            Some(prev) => {
                let dt = now.saturating_duration_since(prev).as_secs_f32();
                self.last = Some(now);
                if dt > 0.0 {
                    let inst = 1.0 / dt;
                    self.ema = if self.ema == 0.0 {
                        inst
                    } else {
                        self.ema * (1.0 - self.alpha) + inst * self.alpha
                    };
                }
                self.ema
            }
        }
    }

    pub fn value(&self) -> f32 {
        self.ema
    }
}

impl Default for RateMeter {
    fn default() -> Self {
        Self::new()
    }
}

#[derive(Clone, Debug, Default)]
pub struct Stats {
    pub frames_in: u64,
    pub frames_out: u64,
    pub dropped: u64,
    pub capture_fps: f32,
    pub out_fps: f32,
    pub composite_ms: f32,
    pub mask_pct: f32,
}

impl Stats {
    pub fn summary(&self) -> String {
        format!(
            "in {} ({:.1} fps) out {} ({:.1} fps) dropped {} composite {:.2} ms mask {:.0}%",
            self.frames_in,
            self.capture_fps,
            self.frames_out,
            self.out_fps,
            self.dropped,
            self.composite_ms,
            self.mask_pct
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    #[test]
    fn rate_meter_converges_to_thirty() {
        let t0 = Instant::now();
        let mut m = RateMeter::new();
        for i in 0..120 {
            m.tick(t0 + Duration::from_nanos(33_333_333 * i));
        }
        assert!((m.value() - 30.0).abs() < 1.0, "got {}", m.value());
        assert_eq!(m.count, 120);
    }

    #[test]
    fn rate_meter_handles_single_tick() {
        let mut m = RateMeter::new();
        assert_eq!(m.tick(Instant::now()), 0.0);
    }

    #[test]
    fn stats_summary_mentions_the_numbers() {
        let s = Stats {
            frames_in: 10,
            frames_out: 9,
            dropped: 1,
            capture_fps: 29.9,
            out_fps: 29.5,
            composite_ms: 1.25,
            mask_pct: 42.0,
        };
        let text = s.summary();
        assert!(text.contains("in 10"));
        assert!(text.contains("dropped 1"));
        assert!(text.contains("1.25"));
    }
}
