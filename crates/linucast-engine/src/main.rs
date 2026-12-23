//! linucast-engine: capture, composite, output.
//!
//! Stage one of the Rust rewrite. It owns the frame path end to end: a V4L2
//! camera (or the synthetic test pattern) in, the compositor in the middle, a
//! v4l2loopback device (or a file, or a PNG dump) out.

mod diag;
mod pipeline;
mod png_sink;

use std::path::Path;
use std::time::{Duration, Instant};

use clap::Parser;

use linucast_core::color::RgbImage;
use linucast_core::compositor::{BackgroundMode, Compositor, CompositorConfig};
use linucast_core::config::{parse_resolution, Config};
use linucast_v4l2::{CaptureSource, FileSink, MemorySink, TestPattern, V4l2Capture, V4l2Output};

use pipeline::{CircleMask, EllipseMask, MaskSource, ModelMask, NoMask, PipelineOptions};

#[derive(Parser, Debug)]
#[command(
    name = "linucast-engine",
    version,
    about = "Linucast video engine: camera in, AI effects out, virtual camera out"
)]
struct Args {
    /// Camera device, or a path to a v4l2 device
    #[arg(long, default_value = "/dev/video0")]
    input: String,

    /// Virtual camera device created by v4l2loopback
    #[arg(long, default_value = "/dev/video10")]
    output: String,

    /// Output resolution, WxH
    #[arg(long, default_value = "1280x720")]
    resolution: String,

    /// Target frame rate
    #[arg(long, default_value_t = 30)]
    fps: u32,

    /// Background effect: blur, remove, replace
    #[arg(long, default_value = "blur")]
    mode: String,

    /// Blur strength, 1..64
    #[arg(long, default_value_t = 25)]
    blur: u32,

    /// Alpha feather radius in output pixels, 0 disables it
    #[arg(long, default_value_t = 9)]
    feather: u32,

    /// Mask threshold, 0..255
    #[arg(long, default_value_t = 153)]
    threshold: u8,

    /// Crop zoom, 1.0 is the full frame
    #[arg(long, default_value_t = 1.0)]
    zoom: f32,

    /// Background image for --mode replace
    #[arg(long)]
    background: Option<String>,

    /// Frame source: auto, test, v4l2
    #[arg(long, default_value = "auto")]
    source: String,

    /// Frame sink: auto, v4l2, png, file, none
    #[arg(long, default_value = "auto")]
    sink: String,

    /// Directory for --sink png
    #[arg(long)]
    png_dir: Option<String>,

    /// Write every Nth frame as PNG (default 1)
    #[arg(long, default_value_t = 1)]
    png_every: u64,

    /// File for --sink file (raw RGB frames)
    #[arg(long)]
    sink_file: Option<String>,

    /// Stop after this many frames, 0 runs forever
    #[arg(long, default_value_t = 0)]
    frames: u64,

    /// A different ONNX segmentation model for --mask model (default: the one in the package)
    #[arg(long)]
    model: Option<String>,

    /// Run the model every N frames and reuse the last mask in between
    #[arg(long, default_value_t = 2)]
    model_stride: u64,

    /// Probability threshold for the model's mask
    #[arg(long, default_value_t = 0.5)]
    model_threshold: f32,

    /// Mask source: none, circle, ellipse, model
    #[arg(long, default_value = "none")]
    mask: String,

    /// Circle diameter as a fraction of the frame's short side, 0.2 to 1.0
    #[arg(long, default_value_t = 1.0)]
    mask_size: f32,

    /// Print the negotiated formats and exit
    #[arg(long)]
    dump_format: bool,

    /// Run the compositor over N synthetic frames and report timings, no devices
    #[arg(long, default_value_t = 0)]
    bench: u64,

    /// Build the alpha at 1/N resolution (1 disables, 2 is the default)
    #[arg(long, default_value_t = 2)]
    alpha_scale: u32,

    /// Seconds between progress lines
    #[arg(long, default_value_t = 5)]
    stats_every: u64,

    /// More detail in the log: -v for progress, -vv for every ioctl
    #[arg(short = 'v', long, action = clap::ArgAction::Count)]
    verbose: u8,

    /// Write the log to this file instead of stderr
    #[arg(long)]
    log_file: Option<String>,

    /// Print a pasteable report about this machine and exit
    #[arg(long)]
    diagnose: bool,
}

fn main() {
    let args = Args::parse();
    init_logging(&args);
    if args.diagnose {
        print!("{}", diag::report(&args.input, &args.output));
        return;
    }
    for line in diag::environment_lines(&args.input, &args.output) {
        log::info!("env: {line}");
    }
    if let Err(e) = run(args) {
        log::error!("{e:#}");
        std::process::exit(1);
    }
}

/// Quiet by default: a normal run prints its summary and any warning, nothing
/// else. `-v` adds progress, `-vv` adds every ioctl, and RUST_LOG still wins.
fn init_logging(args: &Args) {
    let default = match args.verbose {
        0 => "warn",
        1 => "info",
        2 => "debug",
        _ => "trace",
    };
    let mut builder =
        env_logger::Builder::from_env(env_logger::Env::default().default_filter_or(default));
    builder.format_timestamp_millis();
    if let Some(path) = &args.log_file {
        match std::fs::File::create(path) {
            Ok(f) => {
                builder.target(env_logger::Target::Pipe(Box::new(f)));
            }
            Err(e) => {
                eprintln!("cannot write the log to {path}: {e}; logging to stderr instead");
            }
        }
    }
    builder.init();
}

fn compositor_config(args: &Args, cfg: &Config) -> anyhow::Result<CompositorConfig> {
    let mode = BackgroundMode::parse(&args.mode).ok_or_else(|| {
        anyhow::anyhow!(
            "unknown --mode {:?}; use blur, remove or replace",
            args.mode
        )
    })?;
    Ok(CompositorConfig {
        mode,
        blur_strength: args.blur.clamp(1, 64),
        feather_radius: args.feather.min(64),
        threshold: args.threshold,
        temporal_alpha: cfg.temporal_alpha,
        zoom: args.zoom.clamp(1.0, 8.0),
        alpha_scale: args.alpha_scale.clamp(1, 4),
    })
}

fn run(args: Args) -> anyhow::Result<()> {
    let (w, h) = parse_resolution(&args.resolution).map_err(anyhow::Error::msg)?;
    let cfg = Config::default();
    let comp_cfg = compositor_config(&args, &cfg)?;

    if args.bench > 0 {
        return bench(&args, comp_cfg, w, h);
    }

    let mut compositor = Compositor::new(comp_cfg, w, h);
    if let Some(path) = &args.background {
        let img = load_rgb_image(path)?;
        compositor.set_background(&img);
        log::info!("background image loaded from {path}");
    }
    if comp_cfg.mode == BackgroundMode::Replace && !compositor.has_background() {
        log::warn!("--mode replace without --background falls back to black");
    }

    // source
    let mut source: Box<dyn CaptureSource> = match args.source.as_str() {
        "test" => {
            log::info!("using the synthetic test pattern");
            Box::new(TestPattern::new(w, h))
        }
        "v4l2" => Box::new(V4l2Capture::open(&args.input, w, h, args.fps)?),
        "auto" => {
            if Path::new(&args.input).exists() {
                Box::new(V4l2Capture::open(&args.input, w, h, args.fps)?)
            } else {
                log::warn!(
                    "{} does not exist, falling back to the synthetic test pattern",
                    args.input
                );
                Box::new(TestPattern::new(w, h))
            }
        }
        other => anyhow::bail!("unknown --source {other:?}; use auto, test or v4l2"),
    };

    if args.dump_format {
        let f = source.format();
        println!(
            "source: {}x{} {} stride {} size {}",
            f.width,
            f.height,
            f.format.name(),
            f.stride,
            f.size_image
        );
        if let Ok(list) = linucast_v4l2::list_formats(&args.input) {
            for (code, name) in list {
                println!(
                    "  format 0x{code:08x} {}",
                    linucast_core::PixelFormat::from_fourcc(code)
                        .map(|f| f.name().to_string())
                        .unwrap_or(name)
                );
            }
        }
        return Ok(());
    }

    let mut masks: Box<dyn MaskSource> = match args.mask.as_str() {
        "none" => Box::new(NoMask),
        "ellipse" => Box::new(EllipseMask::new(64, 36)),
        "circle" => Box::new(CircleMask::new(w, h, args.mask_size)),
        "model" => {
            // The model that ships in the package is the default: nothing is
            // downloaded and no file has to be found. --model overrides it.
            let segmenter = match args.model.as_deref() {
                Some(path) => linucast_infer::segmenter_from_path(Path::new(path))?,
                None => linucast_infer::embedded_segmenter()?,
            };
            log::info!("mask source: {}", segmenter.name());
            Box::new(ModelMask::new(segmenter, args.model_stride))
        }
        other => anyhow::bail!("unknown --mask {other:?}; use none, circle, ellipse or model"),
    };

    let opts = PipelineOptions {
        max_frames: args.frames,
        fps: args.fps,
        stats_every: Duration::from_secs(args.stats_every.max(1)),
        capture_timeout: Duration::from_millis(200),
    };

    let png_dir = args.png_dir.clone();
    let report = match args.sink.as_str() {
        "png" => {
            let dir = png_dir
                .clone()
                .ok_or_else(|| anyhow::anyhow!("--sink png needs --png-dir"))?;
            let mut sink = png_sink::PngSink::new(Path::new(&dir), w, h, args.png_every)?;
            pipeline::run(
                source.as_mut(),
                &mut sink,
                &mut compositor,
                masks.as_mut(),
                &opts,
                |_, _| Ok(()),
            )?
        }
        "file" => {
            let path = args
                .sink_file
                .clone()
                .ok_or_else(|| anyhow::anyhow!("--sink file needs --sink-file"))?;
            let mut sink = FileSink::create(Path::new(&path), w, h)?;
            pipeline::run(
                source.as_mut(),
                &mut sink,
                &mut compositor,
                masks.as_mut(),
                &opts,
                |_, _| Ok(()),
            )?
        }
        "v4l2" => {
            let mut sink = V4l2Output::open(&args.output, w, h, args.fps)?;
            log::info!(
                "writing {}x{} {} to {}",
                sink.format().width,
                sink.format().height,
                sink.format().format.name(),
                args.output
            );
            pipeline::run(
                source.as_mut(),
                &mut sink,
                &mut compositor,
                masks.as_mut(),
                &opts,
                |_, _| Ok(()),
            )?
        }
        "none" => {
            let mut sink = MemorySink::new(w, h);
            pipeline::run(
                source.as_mut(),
                &mut sink,
                &mut compositor,
                masks.as_mut(),
                &opts,
                |_, _| Ok(()),
            )?
        }
        "auto" => {
            if Path::new(&args.output).exists() {
                let mut sink = V4l2Output::open(&args.output, w, h, args.fps)?;
                pipeline::run(
                    source.as_mut(),
                    &mut sink,
                    &mut compositor,
                    masks.as_mut(),
                    &opts,
                    |_, _| Ok(()),
                )?
            } else {
                log::warn!(
                    "{} does not exist, so no virtual camera; compositing only",
                    args.output
                );
                let mut sink = MemorySink::new(w, h);
                pipeline::run(
                    source.as_mut(),
                    &mut sink,
                    &mut compositor,
                    masks.as_mut(),
                    &opts,
                    |_, _| Ok(()),
                )?
            }
        }
        other => anyhow::bail!("unknown --sink {other:?}; use auto, v4l2, png, file or none"),
    };

    println!("{}", report.summary());
    println!("REPORT {}", report.json());
    Ok(())
}

fn bench(args: &Args, cfg: CompositorConfig, w: u32, h: u32) -> anyhow::Result<()> {
    let mut comp = Compositor::new(cfg, w, h);
    let mut src = TestPattern::new(w, h);
    let mut buf = Vec::new();
    let mut mask = EllipseMask::new(64, 36);
    let mut samples = Vec::with_capacity(args.bench as usize);
    let started = Instant::now();
    for i in 0..args.bench {
        let meta = match src.next_frame(&mut buf, Duration::from_millis(50))? {
            Some(m) => m,
            None => break,
        };
        let fmt = src.format();
        let rgb = fmt
            .to_rgb(&buf)
            .ok_or_else(|| anyhow::anyhow!("test pattern produced an unconvertible frame"))?;
        let m = mask.mask(&rgb, meta.sequence as u64);
        let t = Instant::now();
        let _ = comp.process(&rgb, m.as_ref(), mask.center(), 1.0 / args.fps as f32);
        samples.push(t.elapsed().as_secs_f64() * 1000.0);
        if i == 0 {
            // warm up caches before measuring
            samples.clear();
        }
    }
    let elapsed = started.elapsed();
    if samples.is_empty() {
        anyhow::bail!("bench produced no frames");
    }
    let threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);
    samples.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let avg = samples.iter().sum::<f64>() / samples.len() as f64;
    let p50 = samples[samples.len() / 2];
    let p95 = samples[((samples.len() as f64 * 0.95) as usize).min(samples.len() - 1)];
    let max = samples[samples.len() - 1];
    let t = comp.timing;
    println!(
        "bench {} frames at {}x{} {} ({} thread{}): avg {:.2} ms p50 {:.2} ms p95 {:.2} ms max {:.2} ms ({:.0} fps ceiling)",
        samples.len(),
        w,
        h,
        comp.config().mode.as_str(),
        threads,
        if threads == 1 { "" } else { "s" },
        avg,
        p50,
        p95,
        max,
        1000.0 / avg.max(1e-6)
    );
    println!(
        "  last frame stages: crop/sample {:.2} ms, mask {:.2} ms, effect {:.2} ms, blend {:.2} ms (total {:.2} ms) in {:.2}s wall",
        t.sample_us as f64 / 1000.0,
        t.mask_us as f64 / 1000.0,
        t.effect_us as f64 / 1000.0,
        t.blend_us as f64 / 1000.0,
        t.total_ms(),
        elapsed.as_secs_f64()
    );
    Ok(())
}

/// Minimal image loader: PNG via the png crate, anything else rejected clearly.
fn load_rgb_image(path: &str) -> anyhow::Result<RgbImage> {
    let file = std::fs::File::open(path).map_err(|e| anyhow::anyhow!("open {path}: {e}"))?;
    let decoder = png::Decoder::new(std::io::BufReader::new(file));
    let mut reader = decoder
        .read_info()
        .map_err(|e| anyhow::anyhow!("{path} is not a readable PNG: {e}"))?;
    let mut buf = vec![0; reader.output_buffer_size()];
    let info = reader
        .next_frame(&mut buf)
        .map_err(|e| anyhow::anyhow!("decode {path}: {e}"))?;
    // 16-bit PNGs are common (screenshots and gradients from image editors);
    // take the high byte of each sample rather than tripling the buffer size.
    let raw: Vec<u8> = if info.bit_depth == png::BitDepth::Sixteen {
        buf[..info.buffer_size()]
            .chunks_exact(2)
            .map(|c| c[0])
            .collect()
    } else {
        buf[..info.buffer_size()].to_vec()
    };
    let data = match info.color_type {
        png::ColorType::Rgb => raw,
        png::ColorType::Rgba => raw
            .chunks_exact(4)
            .flat_map(|px| [px[0], px[1], px[2]])
            .collect(),
        other => anyhow::bail!("{path}: unsupported PNG colour type {other:?}, use RGB or RGBA"),
    };
    Ok(RgbImage::from_rgb(info.width, info.height, data))
}
