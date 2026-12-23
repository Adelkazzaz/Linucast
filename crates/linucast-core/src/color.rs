//! Pixel formats and the conversions the pipeline needs.
//!
//! Cameras hand us YUYV or NV12; the loopback and the compositor work in RGB24.
//! The YUV maths is BT.601 limited range with integer coefficients, which is
//! what UVC cameras and consumers expect by default.

/// Four-character code as the little-endian u32 the kernel uses.
pub const fn fourcc(s: &[u8; 4]) -> u32 {
    (s[0] as u32) | ((s[1] as u32) << 8) | ((s[2] as u32) << 16) | ((s[3] as u32) << 24)
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum PixelFormat {
    Yuyv,
    Nv12,
    Rgb24,
    Bgr24,
    Gray8,
    Mjpeg,
}

impl PixelFormat {
    pub fn fourcc(self) -> u32 {
        match self {
            PixelFormat::Yuyv => fourcc(b"YUYV"),
            PixelFormat::Nv12 => fourcc(b"NV12"),
            PixelFormat::Rgb24 => fourcc(b"RGB3"),
            PixelFormat::Bgr24 => fourcc(b"BGR3"),
            PixelFormat::Gray8 => fourcc(b"GREY"),
            PixelFormat::Mjpeg => fourcc(b"MJPG"),
        }
    }

    pub fn from_fourcc(code: u32) -> Option<Self> {
        [
            PixelFormat::Yuyv,
            PixelFormat::Nv12,
            PixelFormat::Rgb24,
            PixelFormat::Bgr24,
            PixelFormat::Gray8,
            PixelFormat::Mjpeg,
        ]
        .into_iter()
        .find(|f| f.fourcc() == code)
    }

    pub fn name(self) -> &'static str {
        match self {
            PixelFormat::Yuyv => "YUYV",
            PixelFormat::Nv12 => "NV12",
            PixelFormat::Rgb24 => "RGB3",
            PixelFormat::Bgr24 => "BGR3",
            PixelFormat::Gray8 => "GREY",
            PixelFormat::Mjpeg => "MJPG",
        }
    }

    /// Bytes per pixel for the packed formats we handle directly.
    pub fn bytes_per_pixel(self) -> Option<usize> {
        match self {
            PixelFormat::Yuyv => Some(2),
            PixelFormat::Rgb24 | PixelFormat::Bgr24 => Some(3),
            PixelFormat::Gray8 => Some(1),
            PixelFormat::Nv12 => None,
            PixelFormat::Mjpeg => None,
        }
    }
}

/// Tightly packed RGB24 image, row stride = width * 3.
#[derive(Clone, PartialEq, Eq)]
pub struct RgbImage {
    pub width: u32,
    pub height: u32,
    pub data: Vec<u8>,
}

impl std::fmt::Debug for RgbImage {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RgbImage")
            .field("width", &self.width)
            .field("height", &self.height)
            .field("bytes", &self.data.len())
            .finish()
    }
}

impl RgbImage {
    pub fn new(width: u32, height: u32) -> Self {
        Self {
            width,
            height,
            data: vec![0u8; (width as usize) * (height as usize) * 3],
        }
    }

    pub fn filled(width: u32, height: u32, rgb: [u8; 3]) -> Self {
        let mut img = Self::new(width, height);
        for px in img.data.chunks_exact_mut(3) {
            px.copy_from_slice(&rgb);
        }
        img
    }

    pub fn from_rgb(width: u32, height: u32, data: Vec<u8>) -> Self {
        assert_eq!(
            data.len(),
            (width as usize) * (height as usize) * 3,
            "rgb buffer size"
        );
        Self {
            width,
            height,
            data,
        }
    }

    pub fn stride(&self) -> usize {
        self.width as usize * 3
    }

    pub fn pixel(&self, x: u32, y: u32) -> [u8; 3] {
        let i = (y as usize) * self.stride() + (x as usize) * 3;
        [self.data[i], self.data[i + 1], self.data[i + 2]]
    }

    pub fn set_pixel(&mut self, x: u32, y: u32, rgb: [u8; 3]) {
        let i = (y as usize) * self.stride() + (x as usize) * 3;
        self.data[i..i + 3].copy_from_slice(&rgb);
    }

    /// Mean absolute difference of the three channels, 0..255. Used to detect a
    /// scene change so temporal smoothing can snap instead of smearing.
    pub fn mean_abs_diff(&self, other: &RgbImage) -> f32 {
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

#[inline]
fn clamp_u8(v: i32) -> u8 {
    v.clamp(0, 255) as u8
}

#[inline]
fn yuv_px(y: u8, u: u8, v: u8) -> [u8; 3] {
    let c = y as i32 - 16;
    let d = u as i32 - 128;
    let e = v as i32 - 128;
    if c < 0 {
        return [0, 0, 0];
    }
    let r = (298 * c + 409 * e + 128) >> 8;
    let g = (298 * c - 100 * d - 208 * e + 128) >> 8;
    let b = (298 * c + 516 * d + 128) >> 8;
    [clamp_u8(r), clamp_u8(g), clamp_u8(b)]
}

/// Convert a YUYV (YUY2) buffer into RGB24.
pub fn yuyv_to_rgb(src: &[u8], stride: usize, width: u32, height: u32) -> RgbImage {
    let w = width as usize;
    let h = height as usize;
    assert!(stride >= w * 2, "yuyv stride too small");
    assert!(
        src.len() >= stride * h,
        "yuyv buffer too small: {} < {}",
        src.len(),
        stride * h
    );
    let mut out = RgbImage::new(width, height);
    for y in 0..h {
        let row = &src[y * stride..y * stride + w * 2];
        let dst = &mut out.data[y * w * 3..(y + 1) * w * 3];
        let mut x = 0;
        while x + 1 < w {
            let i = x * 2;
            let y0 = row[i];
            let u = row[i + 1];
            let y1 = row[i + 2];
            let v = row[i + 3];
            let p0 = yuv_px(y0, u, v);
            let p1 = yuv_px(y1, u, v);
            dst[x * 3..x * 3 + 3].copy_from_slice(&p0);
            dst[x * 3 + 3..x * 3 + 6].copy_from_slice(&p1);
            x += 2;
        }
    }
    out
}

/// Convert an NV12 (semi-planar YUV420) buffer into RGB24.
pub fn nv12_to_rgb(src: &[u8], y_stride: usize, width: u32, height: u32) -> RgbImage {
    let w = width as usize;
    let h = height as usize;
    let y_size = y_stride * h;
    assert!(src.len() >= y_size, "nv12 luma too small");
    let uv = &src[y_size..];
    let uv_stride = y_stride;
    let mut out = RgbImage::new(width, height);
    for y in 0..h {
        let yrow = &src[y * y_stride..y * y_stride + w];
        let uvrow = &uv[(y / 2) * uv_stride..];
        let dst = &mut out.data[y * w * 3..(y + 1) * w * 3];
        for x in 0..w {
            let u = uvrow[(x / 2) * 2];
            let v = uvrow[(x / 2) * 2 + 1];
            let p = yuv_px(yrow[x], u, v);
            dst[x * 3..x * 3 + 3].copy_from_slice(&p);
        }
    }
    out
}

/// Convert a grayscale buffer into RGB24.
pub fn gray8_to_rgb(src: &[u8], stride: usize, width: u32, height: u32) -> RgbImage {
    let w = width as usize;
    let mut out = RgbImage::new(width, height);
    for y in 0..height as usize {
        for x in 0..w {
            let g = src[y * stride + x];
            let i = (y * w + x) * 3;
            out.data[i] = g;
            out.data[i + 1] = g;
            out.data[i + 2] = g;
        }
    }
    out
}

/// Convert RGB24 into YUYV, which is what the loopback and its consumers want.
/// Convert a composited RGB frame into the pixel format a sink negotiated.
/// `None` means this build cannot write that format.
pub fn to_sink_format(img: &RgbImage, format: PixelFormat) -> Option<Vec<u8>> {
    match format {
        PixelFormat::Rgb24 => Some(img.data.clone()),
        PixelFormat::Yuyv => Some(rgb_to_yuyv(img)),
        PixelFormat::Bgr24 => {
            let mut out = img.data.clone();
            for px in out.chunks_exact_mut(3) {
                px.swap(0, 2);
            }
            Some(out)
        }
        PixelFormat::Gray8 => Some(
            img.data
                .chunks_exact(3)
                .map(|px| ((px[0] as u16 * 77 + px[1] as u16 * 150 + px[2] as u16 * 29) >> 8) as u8)
                .collect(),
        ),
        PixelFormat::Nv12 | PixelFormat::Mjpeg => None,
    }
}

pub fn rgb_to_yuyv(img: &RgbImage) -> Vec<u8> {
    let w = img.width as usize;
    let h = img.height as usize;
    let mut out = vec![0u8; w * h * 2];
    for y in 0..h {
        let src = &img.data[y * w * 3..(y + 1) * w * 3];
        let dst = &mut out[y * w * 2..(y + 1) * w * 2];
        let mut x = 0;
        while x + 1 < w {
            let (y0, u0, v0) = rgb_px_to_yuv(&src[x * 3..x * 3 + 3]);
            let (y1, u1, v1) = rgb_px_to_yuv(&src[x * 3 + 3..x * 3 + 6]);
            dst[x * 2] = y0;
            dst[x * 2 + 1] = ((u0 as u16 + u1 as u16) / 2) as u8;
            dst[x * 2 + 2] = y1;
            dst[x * 2 + 3] = ((v0 as u16 + v1 as u16) / 2) as u8;
            x += 2;
        }
        if x < w {
            // odd width: repeat the last luma and keep neutral chroma
            let (y0, u0, v0) = rgb_px_to_yuv(&src[x * 3..x * 3 + 3]);
            dst[x * 2] = y0;
            dst[x * 2 + 1] = u0;
            dst[x * 2 + 2] = y0;
            dst[x * 2 + 3] = v0;
        }
    }
    out
}

#[inline]
fn rgb_px_to_yuv(px: &[u8]) -> (u8, u8, u8) {
    let r = px[0] as i32;
    let g = px[1] as i32;
    let b = px[2] as i32;
    let y = ((66 * r + 129 * g + 25 * b + 128) >> 8) + 16;
    let u = ((-38 * r - 74 * g + 112 * b + 128) >> 8) + 128;
    let v = ((112 * r - 94 * g - 18 * b + 128) >> 8) + 128;
    (clamp_u8(y), clamp_u8(u), clamp_u8(v))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fourcc_matches_kernel_values() {
        assert_eq!(PixelFormat::Yuyv.fourcc(), 0x5659_5559);
        assert_eq!(PixelFormat::Nv12.fourcc(), 0x3231_564e);
        assert_eq!(PixelFormat::Mjpeg.fourcc(), 0x4750_4a4d);
        assert_eq!(PixelFormat::Rgb24.fourcc(), 0x3342_4752);
        assert_eq!(PixelFormat::Bgr24.fourcc(), 0x3352_4742);
        assert_eq!(PixelFormat::Gray8.fourcc(), 0x5945_5247);
    }

    #[test]
    fn fourcc_roundtrip() {
        for f in [
            PixelFormat::Yuyv,
            PixelFormat::Nv12,
            PixelFormat::Rgb24,
            PixelFormat::Bgr24,
            PixelFormat::Gray8,
            PixelFormat::Mjpeg,
        ] {
            assert_eq!(PixelFormat::from_fourcc(f.fourcc()), Some(f));
        }
        assert_eq!(PixelFormat::from_fourcc(0xdead_beef), None);
    }

    #[test]
    fn yuyv_known_colors() {
        // Limited-range white and black, plus neutral chroma.
        let white = [235u8, 128, 235, 128];
        let img = yuyv_to_rgb(&white, 4, 2, 1);
        assert_eq!(img.pixel(0, 0), [255, 255, 255]);
        assert_eq!(img.pixel(1, 0), [255, 255, 255]);
        let black = [16u8, 128, 16, 128];
        let img = yuyv_to_rgb(&black, 4, 2, 1);
        assert_eq!(img.pixel(0, 0), [0, 0, 0]);
    }

    #[test]
    fn yuyv_roundtrip_is_close() {
        let img = RgbImage::filled(4, 2, [200, 40, 60]);
        let yuyv = rgb_to_yuyv(&img);
        let back = yuyv_to_rgb(&yuyv, 4 * 2, 4, 2);
        for y in 0..2 {
            for x in 0..4 {
                let a = img.pixel(x, y);
                let b = back.pixel(x, y);
                for c in 0..3 {
                    let d = (a[c] as i32 - b[c] as i32).abs();
                    assert!(d <= 4, "channel {c} drifted by {d}: {:?} vs {:?}", a, b);
                }
            }
        }
    }

    #[test]
    fn yuyv_respects_stride_padding() {
        // 2 pixels wide, stride 8 bytes (4 bytes of padding per row).
        let mut buf = vec![0u8; 16];
        buf[0..4].copy_from_slice(&[235, 128, 235, 128]);
        buf[8..12].copy_from_slice(&[16, 128, 16, 128]);
        let img = yuyv_to_rgb(&buf, 8, 2, 2);
        assert_eq!(img.pixel(0, 0), [255, 255, 255]);
        assert_eq!(img.pixel(0, 1), [0, 0, 0]);
    }

    #[test]
    fn nv12_known_colors() {
        // 2x2 luma plus one UV pair.
        let mut buf = vec![235u8; 4];
        buf.extend_from_slice(&[128, 128]);
        let img = nv12_to_rgb(&buf, 2, 2, 2);
        assert_eq!(img.pixel(0, 0), [255, 255, 255]);
        assert_eq!(img.pixel(1, 1), [255, 255, 255]);
    }

    #[test]
    fn rgb_to_yuyv_neutral_gray_is_16_to_235() {
        let img = RgbImage::filled(2, 1, [0, 0, 0]);
        let yuyv = rgb_to_yuyv(&img);
        assert_eq!(yuyv[0], 16);
        assert_eq!(yuyv[1], 128);
        assert_eq!(yuyv[3], 128);
        let img = RgbImage::filled(2, 1, [255, 255, 255]);
        let yuyv = rgb_to_yuyv(&img);
        assert_eq!(yuyv[0], 235);
    }

    #[test]
    fn mean_abs_diff_identical_is_zero() {
        let a = RgbImage::filled(4, 4, [10, 20, 30]);
        assert_eq!(a.mean_abs_diff(&a), 0.0);
        let b = RgbImage::filled(4, 4, [20, 20, 30]);
        assert!((a.mean_abs_diff(&b) - 10.0 / 3.0).abs() < 1e-4);
    }
}
