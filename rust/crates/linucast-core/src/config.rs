//! Runtime configuration shared by the CLI and the pipeline.

use crate::compositor::BackgroundMode;

#[derive(Clone, Debug)]
pub struct Config {
    pub mode: BackgroundMode,
    pub blur_strength: u32,
    pub feather: u32,
    pub threshold: u8,
    pub temporal_alpha: f32,
    pub zoom: f32,
    pub fps: u32,
    pub width: u32,
    pub height: u32,
    pub background_image: Option<String>,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            mode: BackgroundMode::Blur,
            blur_strength: 25,
            feather: 9,
            threshold: 153, // 0.6 * 255, the old default
            temporal_alpha: 0.35,
            zoom: 1.0,
            fps: 30,
            width: 1280,
            height: 720,
            background_image: None,
        }
    }
}

pub fn parse_resolution(s: &str) -> Result<(u32, u32), String> {
    let (w, h) = s
        .split_once(['x', 'X'])
        .ok_or_else(|| format!("resolution must look like 1280x720, got {s:?}"))?;
    let w: u32 = w
        .trim()
        .parse()
        .map_err(|_| format!("bad width in {s:?}"))?;
    let h: u32 = h
        .trim()
        .parse()
        .map_err(|_| format!("bad height in {s:?}"))?;
    if w == 0 || h == 0 {
        return Err(format!("resolution must be positive, got {s:?}"));
    }
    if w > 8192 || h > 8192 {
        return Err(format!("resolution too large, got {s:?}"));
    }
    // even dimensions keep YUYV and NV12 happy
    Ok((w & !1, h & !1))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_common_resolutions() {
        assert_eq!(parse_resolution("1280x720"), Ok((1280, 720)));
        assert_eq!(parse_resolution("640X480"), Ok((640, 480)));
        assert_eq!(parse_resolution(" 640 x 480 "), Ok((640, 480)));
    }

    #[test]
    fn rounds_odd_dimensions_down() {
        assert_eq!(parse_resolution("641x481"), Ok((640, 480)));
    }

    #[test]
    fn rejects_garbage() {
        assert!(parse_resolution("1280").is_err());
        assert!(parse_resolution("axb").is_err());
        assert!(parse_resolution("0x480").is_err());
        assert!(parse_resolution("99999x480").is_err());
    }

    #[test]
    fn defaults_match_the_old_app() {
        let c = Config::default();
        assert_eq!(c.fps, 30);
        assert_eq!(c.threshold, 153);
        assert_eq!(c.mode, BackgroundMode::Blur);
    }
}
