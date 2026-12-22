//! Device-free core for Linucast: pixel formats, mask handling, compositing,
//! crop tracking and frame pacing. Nothing in this crate touches a device, so
//! all of it is unit testable without a camera or a kernel module.

pub mod color;
pub mod compositor;
pub mod config;
pub mod mask;
pub mod pacing;
pub mod stats;
pub mod tracker;

pub use color::{nv12_to_rgb, rgb_to_yuyv, yuyv_to_rgb, PixelFormat, RgbImage};
pub use compositor::{BackgroundMode, CompositeTiming, Compositor, CompositorConfig};
pub use config::Config;
pub use mask::Mask;
pub use pacing::{FrameClock, Tick};
pub use stats::{RateMeter, Stats};
pub use tracker::{crop_rect, CropTracker, RectF};
