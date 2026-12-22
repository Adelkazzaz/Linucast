//! PNG output, for looking at what the engine produced without a camera.

use std::io::BufWriter;
use std::path::{Path, PathBuf};

use linucast_core::{PixelFormat, RgbImage};
use linucast_v4l2::{CaptureFormat, Error, FrameSink, Result, WriteOutcome};

pub struct PngSink {
    dir: PathBuf,
    fmt: CaptureFormat,
    pub frames: u64,
    every: u64,
}

impl PngSink {
    pub fn new(dir: &Path, width: u32, height: u32, every: u64) -> Result<Self> {
        std::fs::create_dir_all(dir).map_err(|e| Error::Io(format!("create png dir: {e}")))?;
        Ok(Self {
            dir: dir.to_path_buf(),
            fmt: CaptureFormat {
                width,
                height,
                format: PixelFormat::Rgb24,
                stride: width as usize * 3,
                size_image: width as usize * height as usize * 3,
            },
            frames: 0,
            every: every.max(1),
        })
    }

    pub fn write_png(path: &Path, img: &RgbImage) -> std::io::Result<()> {
        let file = std::fs::File::create(path)?;
        let w = BufWriter::new(file);
        let mut enc = png::Encoder::new(w, img.width, img.height);
        enc.set_color(png::ColorType::Rgb);
        enc.set_depth(png::BitDepth::Eight);
        let mut writer = enc.write_header()?;
        writer.write_image_data(&img.data)?;
        Ok(())
    }
}

impl FrameSink for PngSink {
    fn format(&self) -> CaptureFormat {
        self.fmt
    }

    fn write_frame(&mut self, data: &[u8]) -> Result<WriteOutcome> {
        if self.frames % self.every == 0 {
            let img = RgbImage::from_rgb(self.fmt.width, self.fmt.height, data.to_vec());
            let path = self.dir.join(format!("frame_{:05}.png", self.frames));
            Self::write_png(&path, &img).map_err(|e| Error::Io(format!("write png: {e}")))?;
        }
        self.frames += 1;
        Ok(WriteOutcome::Written)
    }
}
