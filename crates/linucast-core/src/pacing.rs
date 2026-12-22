//! Frame pacing.
//!
//! The old loop slept `1000/fps` after a blocking read, so it could never reach
//! its target rate. This clock keeps an absolute deadline and resynchronises
//! instead of trying to catch up with a burst.

use std::time::{Duration, Instant};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Tick {
    /// Not due yet; sleep for the duration.
    Wait(Duration),
    /// Due now, and the schedule advanced by one interval.
    OnTime,
    /// Due, but we are more than a frame behind. The schedule resynced and
    /// `behind` frames were skipped.
    Late { behind: Duration, skipped: u64 },
}

pub struct FrameClock {
    interval: Duration,
    next: Instant,
    pub dropped: u64,
    pub late_events: u64,
}

impl FrameClock {
    pub fn new(fps: u32, now: Instant) -> Self {
        let fps = fps.max(1);
        Self {
            interval: Duration::from_nanos(1_000_000_000 / fps as u64),
            next: now,
            dropped: 0,
            late_events: 0,
        }
    }

    pub fn interval(&self) -> Duration {
        self.interval
    }

    pub fn deadline(&self) -> Instant {
        self.next
    }

    pub fn poll(&mut self, now: Instant) -> Tick {
        if now < self.next {
            return Tick::Wait(self.next - now);
        }
        let behind = now - self.next;
        if behind >= self.interval {
            let skipped = (behind.as_nanos() / self.interval.as_nanos()) as u64;
            self.dropped += skipped;
            self.late_events += 1;
            self.next = now + self.interval;
            return Tick::Late { behind, skipped };
        }
        self.next += self.interval;
        Tick::OnTime
    }

    pub fn resync(&mut self, now: Instant) {
        self.next = now + self.interval;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn interval_is_one_over_fps() {
        let t0 = Instant::now();
        let c = FrameClock::new(30, t0);
        assert_eq!(c.interval(), Duration::from_nanos(33_333_333));
        let c = FrameClock::new(60, t0);
        assert_eq!(c.interval(), Duration::from_nanos(16_666_666));
    }

    #[test]
    fn first_tick_is_due_immediately() {
        let t0 = Instant::now();
        let mut c = FrameClock::new(30, t0);
        assert_eq!(c.poll(t0), Tick::OnTime);
        match c.poll(t0 + Duration::from_millis(10)) {
            Tick::Wait(d) => assert!((d.as_millis() as i64 - 23).abs() <= 1, "wait {d:?}"),
            other => panic!("expected Wait, got {other:?}"),
        }
    }

    #[test]
    fn thirty_fps_steps() {
        let t0 = Instant::now();
        let mut c = FrameClock::new(30, t0);
        let mut now = t0;
        let mut ons = 0;
        assert_eq!(c.poll(t0), Tick::OnTime);
        for _ in 0..30 {
            now += Duration::from_nanos(33_333_333);
            if matches!(c.poll(now), Tick::OnTime) {
                ons += 1;
            }
        }
        assert!(ons >= 29, "expected ~30 on-time ticks, got {ons}");
        assert_eq!(c.dropped, 0);
    }

    #[test]
    fn a_stall_drops_frames_without_a_burst() {
        let t0 = Instant::now();
        let mut c = FrameClock::new(30, t0);
        c.poll(t0);
        let stall = t0 + Duration::from_millis(500);
        match c.poll(stall) {
            Tick::Late { skipped, .. } => assert!(skipped >= 13, "skipped {skipped}"),
            other => panic!("expected Late, got {other:?}"),
        }
        assert!(c.dropped >= 13);
        // after a late tick the next frame is a full interval away, not immediate
        match c.poll(stall + Duration::from_millis(1)) {
            Tick::Wait(d) => assert!(d.as_millis() >= 30, "wait {d:?}"),
            other => panic!("expected Wait after late, got {other:?}"),
        }
    }

    #[test]
    fn on_time_ticks_advance_by_exactly_one_interval() {
        let t0 = Instant::now();
        let mut c = FrameClock::new(30, t0);
        c.poll(t0);
        let d1 = c.deadline();
        c.poll(d1);
        assert_eq!(c.deadline() - d1, c.interval());
        assert_eq!(c.dropped, 0);
    }
}
