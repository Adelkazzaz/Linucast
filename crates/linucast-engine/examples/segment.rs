//! Run the segmentation model on a PNG and write what it found.
//!
//!   cargo run -p linucast-engine --example segment -- photo.png out/
//!
//! Writes `mask.png` (the model's own output, upscaled for the eye) and
//! `cutout.png` (the picture with the background dropped). This is the quickest
//! way to see whether the model is doing anything sensible on a real frame,
//! without a camera and without the virtual camera.

use std::path::Path;

use linucast_core::RgbImage;

fn load_png(path: &str) -> anyhow::Result<RgbImage> {
    let file = std::fs::File::open(path)?;
    let decoder = png::Decoder::new(std::io::BufReader::new(file));
    let mut reader = decoder.read_info()?;
    let mut buf = vec![0; reader.output_buffer_size()];
    let info = reader.next_frame(&mut buf)?;
    let data = match info.color_type {
        png::ColorType::Rgb => buf[..info.buffer_size()].to_vec(),
        png::ColorType::Rgba => buf[..info.buffer_size()]
            .chunks_exact(4)
            .flat_map(|p| [p[0], p[1], p[2]])
            .collect(),
        other => anyhow::bail!("unsupported colour type {other:?}"),
    };
    Ok(RgbImage::from_rgb(info.width, info.height, data))
}

fn save_png(path: &Path, img: &RgbImage) -> anyhow::Result<()> {
    let file = std::fs::File::create(path)?;
    let mut encoder = png::Encoder::new(std::io::BufWriter::new(file), img.width, img.height);
    encoder.set_color(png::ColorType::Rgb);
    encoder.set_depth(png::BitDepth::Eight);
    let mut writer = encoder.write_header()?;
    writer.write_image_data(&img.data)?;
    Ok(())
}

fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let input = args.get(1).map(String::as_str).unwrap_or("photo.png");
    let out = Path::new(args.get(2).map(String::as_str).unwrap_or("out"));
    std::fs::create_dir_all(out)?;

    let frame = load_png(input)?;
    let mut segmenter = linucast_infer::embedded_segmenter()?;
    let started = std::time::Instant::now();
    let mask = segmenter.segment(&frame)?;
    let elapsed = started.elapsed().as_secs_f32() * 1000.0;
    println!(
        "{}: {}x{} -> mask {}x{} in {:.1} ms",
        input, frame.width, frame.height, mask.width, mask.height, elapsed
    );

    let mut mask_data = vec![0u8; (frame.width * frame.height * 3) as usize];
    let mut cutout_data = vec![0u8; (frame.width * frame.height * 3) as usize];
    let mut covered = 0u64;
    for y in 0..frame.height {
        for x in 0..frame.width {
            let mx = (x as f32 * mask.width as f32 / frame.width as f32) as u32;
            let my = (y as f32 * mask.height as f32 / frame.height as f32) as u32;
            let a = mask.get(mx.min(mask.width - 1), my.min(mask.height - 1));
            let i = ((y * frame.width + x) * 3) as usize;
            mask_data[i] = a;
            mask_data[i + 1] = a;
            mask_data[i + 2] = a;
            if a > 127 {
                covered += 1;
                let px = frame.pixel(x, y);
                cutout_data[i..i + 3].copy_from_slice(&px);
            }
        }
    }
    let share = covered as f32 / (frame.width * frame.height) as f32 * 100.0;
    println!("mask covers {share:.1}% of the frame");
    save_png(
        &out.join("mask.png"),
        &RgbImage::from_rgb(frame.width, frame.height, mask_data),
    )?;
    save_png(
        &out.join("cutout.png"),
        &RgbImage::from_rgb(frame.width, frame.height, cutout_data),
    )?;
    println!(
        "wrote {}/mask.png and {}/cutout.png",
        out.display(),
        out.display()
    );
    Ok(())
}
