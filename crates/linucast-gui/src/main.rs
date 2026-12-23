//! The Linucast window.
//!
//! One column, dark, quiet. The preview is the point: you can see the effect
//! before you turn it on for anyone else. The engine runs on its own thread and
//! feeds the window a downscaled copy, so the window never slows the frames
//! going to the virtual camera.

use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, Sender, SyncSender, TryRecvError};
use std::sync::Arc;
use std::time::{Duration, Instant};

use clap::Parser;
use eframe::egui;

use linucast_core::color::to_sink_format;
use linucast_core::compositor::{BackgroundMode, Compositor, CompositorConfig};
use linucast_core::RgbImage;
use linucast_infer::mask_source::{
    CircleMask, EllipseMask, MaskSource, ModelMask, ModelWithEllipseFallback,
};
use linucast_v4l2::{CaptureSource, TestPattern, V4l2Capture, V4l2Output};

const TEST_PATTERN: &str = "Test pattern (no camera)";
const PREVIEW_WIDTH: u32 = 400;

#[derive(Parser, Debug)]
#[command(name = "linucast-gui", version, about = "The Linucast window")]
struct Args {
    /// Camera to start with
    #[arg(long)]
    input: Option<String>,

    /// Virtual camera to write to
    #[arg(long, default_value = "/dev/video10")]
    output: String,

    /// Effect to start with: blur, remove, replace, circle
    #[arg(long, default_value = "blur")]
    choice: String,

    /// Replacement image for the replace effect
    #[arg(long)]
    background: Option<String>,

    /// Output size, WxH
    #[arg(long, default_value = "1280x720")]
    resolution: String,

    /// Start with the virtual camera on
    #[arg(long)]
    on: bool,

    /// Stop a running instance and exit
    #[arg(long)]
    stop: bool,

    /// Start with the window hidden, the state closing it leaves: the camera
    /// runs and the virtual camera keeps feeding whatever is using it
    #[arg(long)]
    hidden: bool,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Choice {
    Blur,
    Remove,
    Replace,
    Circle,
}

impl Choice {
    fn label(self) -> &'static str {
        match self {
            Choice::Blur => "Blur",
            Choice::Remove => "Remove",
            Choice::Replace => "Replace",
            Choice::Circle => "Circle",
        }
    }

    fn mode(self) -> BackgroundMode {
        match self {
            Choice::Blur | Choice::Circle => BackgroundMode::Blur,
            Choice::Remove => BackgroundMode::Remove,
            Choice::Replace => BackgroundMode::Replace,
        }
    }

    fn parse(s: &str) -> Choice {
        match s.to_ascii_lowercase().as_str() {
            "remove" => Choice::Remove,
            "replace" => Choice::Replace,
            "circle" => Choice::Circle,
            _ => Choice::Blur,
        }
    }
}

#[derive(Clone, Debug)]
struct Settings {
    input: String,
    output: String,
    choice: Choice,
    blur: u32,
    feather: u32,
    zoom: f32,
    circle_size: f32,
    background: Option<String>,
    width: u32,
    height: u32,
    fps: u32,
    /// Segment the person with the model instead of the synthetic ellipse.
    person: bool,
    /// Follow the subject with a crop, instead of a centred full frame.
    auto_frame: bool,
}

struct Preview {
    before: RgbImage,
    after: RgbImage,
    fps: f32,
}

enum Msg {
    Preview(Box<Preview>),
    Error(String),
    /// The virtual camera is not there, but the preview still works.
    Note(String),
    /// The person mask could not start; the effect is running on the ellipse.
    Model(String),
}

struct Engine {
    stop: Arc<AtomicBool>,
    /// Previews, at most one waiting: the window shows the latest frame and
    /// drops the rest, so a hidden or slow window can never make the frame path
    /// wait. This is what keeps the virtual camera's rate the same whether the
    /// window is open or closed.
    previews: Receiver<Box<Preview>>,
    /// Errors and notes. Never dropped: they are what the window exists to say.
    messages: Receiver<Msg>,
}

impl Drop for Engine {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
    }
}

fn start_engine(settings: Settings) -> Engine {
    let stop = Arc::new(AtomicBool::new(false));
    let (preview_tx, previews) = std::sync::mpsc::sync_channel(1);
    let (messages_tx, messages) = std::sync::mpsc::channel();
    let flag = stop.clone();
    std::thread::spawn(move || engine_loop(settings, preview_tx, messages_tx, flag));
    Engine {
        stop,
        previews,
        messages,
    }
}

/// A quiet on/off button: filled when it is on, plain when it is off.
fn toggle(label: &str, on: bool) -> egui::Button<'static> {
    egui::Button::new(egui::RichText::new(label).size(12.5))
        .rounding(egui::Rounding::same(9.0))
        .min_size(egui::vec2(0.0, 26.0))
        .fill(if on {
            egui::Color32::from_rgb(38, 92, 132)
        } else {
            egui::Color32::from_rgb(32, 32, 36)
        })
}

/// Turn a device error into a sentence a person can act on.
fn plain_words(message: &str, what: &str) -> String {
    let m = message.to_ascii_lowercase();
    if m.contains("no such file") {
        format!("{what} is not there. Check it is plugged in, or pick another device.")
    } else if m.contains("permission denied") {
        format!("{what} cannot be opened by this user. Add your user to the video group, then sign in again.")
    } else if m.contains("busy") {
        format!("{what} is being used by another program. Close it and try again.")
    } else if m.contains("does not offer a video output") {
        "The virtual camera is not available. Load the v4l2loopback module, or close whatever is using it.".to_string()
    } else if m.contains("not a capture device") {
        format!("{what} is not a camera. Pick another device.")
    } else {
        format!("{what}: {message}")
    }
}

/// What to say when the virtual camera will not open. The advice differs from a
/// camera's: a loopback device is created by a kernel module, not plugged in.
fn virtual_camera_words(path: &str, message: &str) -> String {
    let m = message.to_ascii_lowercase();
    if m.contains("no such file") {
        format!(
            "The virtual camera {path} is not there. Load the v4l2loopback module, or choose another device."
        )
    } else if m.contains("does not offer a video output") || m.contains("busy") {
        format!(
            "The virtual camera {path} is in use by something else. Close it and turn the virtual camera on again."
        )
    } else if m.contains("permission denied") {
        format!("The virtual camera {path} cannot be opened by this user. Add your user to the video group.")
    } else {
        format!("The virtual camera {path}: {message}")
    }
}

fn engine_loop(
    settings: Settings,
    preview_tx: SyncSender<Box<Preview>>,
    tx: Sender<Msg>,
    stop: Arc<AtomicBool>,
) {
    let (w, h) = (settings.width, settings.height);
    let cfg = CompositorConfig {
        mode: settings.choice.mode(),
        blur_strength: settings.blur.clamp(1, 64),
        feather_radius: settings.feather.min(64),
        threshold: 153,
        temporal_alpha: 0.35,
        zoom: settings.zoom.clamp(1.0, 8.0),
        alpha_scale: 2,
    };
    let mut comp = Compositor::new(cfg, w, h);
    if let Some(path) = &settings.background {
        match load_png(path) {
            Ok(img) => comp.set_background(&img),
            Err(e) => {
                let _ = tx.send(Msg::Error(format!(
                    "The replacement image could not be read: {e}"
                )));
                return;
            }
        }
    }

    let mut source: Box<dyn CaptureSource> = if settings.input == TEST_PATTERN {
        Box::new(TestPattern::new(w, h))
    } else {
        match V4l2Capture::open(&settings.input, w, h, settings.fps) {
            Ok(c) => Box::new(c),
            Err(e) => {
                let _ = tx.send(Msg::Error(plain_words(&e.to_string(), "The camera")));
                return;
            }
        }
    };

    let mut sink = match V4l2Output::open(&settings.output, w, h, settings.fps) {
        Ok(s) => Some(s),
        Err(e) => {
            let _ = tx.send(Msg::Note(virtual_camera_words(
                &settings.output,
                &e.to_string(),
            )));
            None
        }
    };

    let mut circle: Option<CircleMask> = None;
    let mut ellipse = EllipseMask::new(w, h);
    // The person mask is the model that ships in the package, with the ellipse
    // underneath it: a model that will not start must not leave the picture
    // without a subject.
    let mut person: Option<ModelWithEllipseFallback> = if settings.person {
        match linucast_infer::embedded_segmenter() {
            Ok(segmenter) => Some(ModelWithEllipseFallback::new(
                ModelMask::new(segmenter, 2),
                w,
                h,
            )),
            Err(e) => {
                let _ = tx.send(Msg::Model(format!(
                    "The person mask could not start, so the ellipse is doing the work: {e}"
                )));
                None
            }
        }
    } else {
        None
    };
    let mut buf = Vec::new();
    let mut frame_no = 0u64;
    let mut last = Instant::now();
    let mut frames = 0u32;
    let mut rate = 0f32;
    let mut rate_from = Instant::now();
    let mut stats_from = Instant::now();
    let mut written = 0u32;
    let mut dropped = 0u32;
    let mut spent_total = 0.0f32;
    // Where the milliseconds go, per stage. The frame rate alone says the window
    // path is slower than the engine; these say which part is paying for it.
    let mut mask_ms = 0.0f32;
    let mut composite_ms = 0.0f32;
    let mut preview_ms = 0.0f32;
    let mut sink_ms = 0.0f32;
    let frame_time = Duration::from_secs_f32(1.0 / settings.fps.max(1) as f32);

    while !stop.load(Ordering::Relaxed) {
        let meta = match source.next_frame(&mut buf, Duration::from_millis(100)) {
            Ok(Some(m)) => m,
            Ok(None) => continue,
            Err(e) => {
                let _ = tx.send(Msg::Error(plain_words(&e.to_string(), "The camera")));
                return;
            }
        };
        let _ = meta;
        let fmt = source.format();
        let rgb = match fmt.to_rgb(&buf) {
            Some(r) => r,
            None => continue,
        };
        let dt = last.elapsed().as_secs_f32().clamp(1e-3, 0.5);
        last = Instant::now();
        // The subject comes from the same mask sources the engine uses: the
        // model when Person is on, the ellipse when it is not (or when the
        // model will not start), and the circle when Circle is chosen.
        let centred = Some((w as f32 * 0.5, h as f32 * 0.5));
        let (mask, center) = if settings.choice == Choice::Circle {
            let c = circle.get_or_insert_with(|| CircleMask::new(w, h, settings.circle_size));
            c.set_size(settings.circle_size);
            (Some(c.build()), c.center())
        } else {
            let source: &mut dyn MaskSource = match person.as_mut() {
                Some(p) => p,
                None => &mut ellipse,
            };
            let mask_started = Instant::now();
            let mask = source.mask(&rgb, frame_no);
            mask_ms += mask_started.elapsed().as_secs_f32() * 1000.0;
            // Auto-frame is the crop following the person, which only means
            // anything once the mask knows where the person is.
            let center = if settings.auto_frame {
                source.center()
            } else {
                centred
            };
            (mask, center)
        };
        let composite_started = Instant::now();
        let after = comp.process(&rgb, mask.as_ref(), center, dt);
        composite_ms += composite_started.elapsed().as_secs_f32() * 1000.0;
        let sink_started = Instant::now();
        if let Some(sink) = sink.as_mut() {
            if let Some(bytes) = to_sink_format(after, sink.format().format) {
                if sink.write_frame(&bytes).is_err() {
                    dropped += 1;
                }
            }
        }
        sink_ms += sink_started.elapsed().as_secs_f32() * 1000.0;
        spent_total += last.elapsed().as_secs_f32() * 1000.0;
        let preview_started = Instant::now();
        let preview = Preview {
            before: downscale(&rgb, PREVIEW_WIDTH),
            after: downscale(after, PREVIEW_WIDTH),
            fps: rate,
        };
        // try_send, never send: a window that is hidden or busy drops the frame
        // instead of slowing the camera down.
        let preview_boxed = Box::new(preview);
        preview_ms += preview_started.elapsed().as_secs_f32() * 1000.0;
        match preview_tx.try_send(preview_boxed) {
            Ok(()) => {}
            Err(std::sync::mpsc::TrySendError::Full(_)) => {}
            Err(std::sync::mpsc::TrySendError::Disconnected(_)) => return,
        }
        frame_no += 1;
        frames += 1;
        written += 1;
        if rate_from.elapsed() >= Duration::from_secs(1) {
            rate = frames as f32 / rate_from.elapsed().as_secs_f32();
            frames = 0;
            rate_from = Instant::now();
        }
        // One line every five seconds, the same as the engine's: the frame rate
        // into the virtual camera is the number that has to hold with the
        // window open and with it closed, so it is printed either way.
        if stats_from.elapsed() >= Duration::from_secs(5) {
            let n = written.max(1) as f32;
            eprintln!(
                "linucast: {:.1} fps, {} frames written to {}, {} dropped, {:.1} ms per frame \
                 (mask {:.1}, composite {:.1}, sink {:.1}, preview {:.1}, other {:.1})",
                written as f32 / stats_from.elapsed().as_secs_f32(),
                written,
                settings.output,
                dropped,
                spent_total / n,
                mask_ms / n,
                composite_ms / n,
                sink_ms / n,
                preview_ms / n,
                (spent_total - mask_ms - composite_ms - sink_ms - preview_ms) / n
            );
            written = 0;
            dropped = 0;
            spent_total = 0.0;
            mask_ms = 0.0;
            composite_ms = 0.0;
            sink_ms = 0.0;
            preview_ms = 0.0;
            stats_from = Instant::now();
        }
        // keep to the target rate; the test pattern is otherwise instant
        let spent = last.elapsed();
        if spent < frame_time {
            std::thread::sleep(frame_time - spent);
        }
    }
}

fn downscale(img: &RgbImage, target_w: u32) -> RgbImage {
    if img.width <= target_w || img.width == 0 || img.height == 0 {
        return RgbImage::from_rgb(img.width, img.height, img.data.clone());
    }
    let scale = img.width as f32 / target_w as f32;
    let target_h = ((img.height as f32 / scale) as u32).max(1);
    let mut data = Vec::with_capacity((target_w * target_h * 3) as usize);
    for y in 0..target_h {
        let sy = ((y as f32 * scale) as u32).min(img.height - 1);
        for x in 0..target_w {
            let sx = ((x as f32 * scale) as u32).min(img.width - 1);
            let i = ((sy * img.width + sx) * 3) as usize;
            data.extend_from_slice(&img.data[i..i + 3]);
        }
    }
    RgbImage::from_rgb(target_w, target_h, data)
}

fn load_png(path: &str) -> anyhow::Result<RgbImage> {
    let file = std::fs::File::open(path).map_err(|e| anyhow::anyhow!("open {path}: {e}"))?;
    let decoder = png::Decoder::new(std::io::BufReader::new(file));
    let mut reader = decoder
        .read_info()
        .map_err(|e| anyhow::anyhow!("{path} is not a readable PNG: {e}"))?;
    let mut buf = vec![0; reader.output_buffer_size()];
    let info = reader
        .next_frame(&mut buf)
        .map_err(|e| anyhow::anyhow!("decode {path}: {e}"))?;
    // 16-bit PNGs are common; keep the high byte of each sample.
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
        other => anyhow::bail!("{path}: unsupported PNG colour type {other:?}"),
    };
    Ok(RgbImage::from_rgb(info.width, info.height, data))
}

/// Every video node on the machine, with the ones that are clearly virtual
/// cameras still in the list: which node is which is the driver's business.
fn video_nodes() -> Vec<String> {
    let mut nodes = Vec::new();
    if let Ok(rd) = std::fs::read_dir("/dev") {
        for e in rd.flatten() {
            let name = e.file_name().to_string_lossy().to_string();
            if name.starts_with("video") {
                nodes.push(format!("/dev/{name}"));
            }
        }
    }
    nodes.sort_by_key(|p| {
        p.trim_start_matches("/dev/video")
            .parse::<u32>()
            .unwrap_or(u32::MAX)
    });
    nodes
}

struct App {
    settings: Settings,
    running: bool,
    engine: Option<Engine>,
    before: Option<egui::TextureHandle>,
    after: Option<egui::TextureHandle>,
    error: Option<String>,
    note: Option<String>,
    fps: f32,
    /// False once the engine reports that the virtual camera is not there, so
    /// the header and the switch cannot disagree with the banner.
    virtual_camera_ok: bool,
    /// Set when the person mask could not start and the ellipse is standing in.
    model_note: Option<String>,
    preview_size: egui::Vec2,
    /// Set by the control socket: show the window again, or quit for real.
    show: Arc<AtomicBool>,
    quit: Arc<AtomicBool>,
    /// True once a real quit is under way, so the close handler stops turning
    /// the close into a hide.
    quitting: bool,
    /// Set by --hidden: hide the window on the first frame, exactly as closing
    /// it does.
    hide_on_start: bool,
}

impl App {
    fn new(cc: &eframe::CreationContext<'_>, args: Args) -> Self {
        cc.egui_ctx.set_visuals(egui::Visuals::dark());
        let nodes = video_nodes();
        let input = args.input.unwrap_or_else(|| {
            nodes
                .iter()
                .find(|p| *p != "/dev/video10")
                .cloned()
                .unwrap_or_else(|| TEST_PATTERN.to_string())
        });
        let (width, height) =
            linucast_core::config::parse_resolution(&args.resolution).unwrap_or((1280, 720));
        let settings = Settings {
            input,
            output: args.output,
            choice: Choice::parse(&args.choice),
            blur: 25,
            feather: 9,
            zoom: 1.0,
            circle_size: 0.9,
            background: args.background,
            width,
            height,
            fps: 30,
            person: true,
            auto_frame: false,
        };
        let mut app = Self {
            settings,
            running: false,
            engine: None,
            before: None,
            after: None,
            error: None,
            note: None,
            fps: 0.0,
            virtual_camera_ok: true,
            model_note: None,
            preview_size: egui::vec2(400.0, 225.0),
            show: Arc::new(AtomicBool::new(false)),
            quit: Arc::new(AtomicBool::new(false)),
            quitting: false,
            hide_on_start: args.hidden,
        };
        listen(app.show.clone(), app.quit.clone(), cc.egui_ctx.clone());
        if args.on {
            app.start();
        }
        app
    }

    fn start(&mut self) {
        self.error = None;
        self.note = None;
        self.engine = Some(start_engine(self.settings.clone()));
        self.running = true;
        self.virtual_camera_ok = true;
    }

    fn stop(&mut self) {
        self.engine = None;
        self.running = false;
        self.fps = 0.0;
    }

    fn restart(&mut self) {
        if self.running {
            self.engine = None;
            self.engine = Some(start_engine(self.settings.clone()));
        }
    }

    fn poll(&mut self, ctx: &egui::Context) {
        let mut latest: Option<Box<Preview>> = None;
        let mut error = None;
        let mut note = None;
        let mut model = None;
        if let Some(engine) = &self.engine {
            // Keep the newest preview and throw the rest away.
            loop {
                match engine.previews.try_recv() {
                    Ok(p) => latest = Some(p),
                    Err(TryRecvError::Empty) => break,
                    Err(TryRecvError::Disconnected) => break,
                }
            }
            loop {
                match engine.messages.try_recv() {
                    Ok(Msg::Preview(p)) => latest = Some(p),
                    Ok(Msg::Error(e)) => {
                        error = Some(e);
                        break;
                    }
                    Ok(Msg::Note(n)) => note = Some(n),
                    Ok(Msg::Model(m)) => model = Some(m),
                    Err(TryRecvError::Empty) => break,
                    Err(TryRecvError::Disconnected) => break,
                }
            }
        }
        if let Some(p) = latest {
            self.fps = p.fps;
            let img = egui::ColorImage::from_rgb(
                [p.before.width as usize, p.before.height as usize],
                &p.before.data,
            );
            match &mut self.before {
                Some(t) => t.set(img, egui::TextureOptions::LINEAR),
                None => {
                    self.before =
                        Some(ctx.load_texture("before", img, egui::TextureOptions::LINEAR))
                }
            }
            let img = egui::ColorImage::from_rgb(
                [p.after.width as usize, p.after.height as usize],
                &p.after.data,
            );
            match &mut self.after {
                Some(t) => t.set(img, egui::TextureOptions::LINEAR),
                None => {
                    self.after = Some(ctx.load_texture("after", img, egui::TextureOptions::LINEAR))
                }
            }
            self.preview_size =
                egui::vec2(p.after.width as f32 * 0.55, p.after.height as f32 * 0.55);
        }
        if let Some(e) = error {
            self.error = Some(e);
            self.running = false;
            self.engine = None;
        }
        if let Some(m) = model {
            self.model_note = Some(m);
        }
        if let Some(n) = note {
            self.virtual_camera_ok = false;
            self.note = Some(n);
        }
    }
}

impl eframe::App for App {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        if self.quit.swap(false, Ordering::Relaxed) {
            self.quitting = true;
            let _ = std::fs::remove_file(control_path());
            ctx.send_viewport_cmd(egui::ViewportCommand::Close);
        }
        if ctx.input(|i| i.viewport().close_requested()) && !self.quitting {
            // Closing hides the window; the camera keeps running and the virtual
            // camera keeps feeding whatever is using it. `linucast` brings the
            // window back, `linucast --stop` ends it.
            ctx.send_viewport_cmd(egui::ViewportCommand::CancelClose);
            ctx.send_viewport_cmd(egui::ViewportCommand::Visible(false));
        }
        if self.hide_on_start {
            self.hide_on_start = false;
            ctx.send_viewport_cmd(egui::ViewportCommand::CancelClose);
            ctx.send_viewport_cmd(egui::ViewportCommand::Visible(false));
        }
        if self.show.swap(false, Ordering::Relaxed) {
            ctx.send_viewport_cmd(egui::ViewportCommand::Visible(true));
            ctx.send_viewport_cmd(egui::ViewportCommand::Focus);
        }
        self.poll(ctx);
        if self.running {
            ctx.request_repaint_after(Duration::from_millis(33));
        }

        egui::CentralPanel::default().show(ctx, |ui| {
            ui.add_space(8.0);

            // The preview is the window. Everything else is a small row of
            // buttons underneath it.
            let width = ui.available_width();
            let height = (ui.available_height() - 92.0).max(160.0);
            let size = egui::vec2(width, height.min(width * 0.5625));
            match &self.after {
                Some(texture) => {
                    ui.add(
                        egui::Image::new(egui::load::SizedTexture::new(texture.id(), size))
                            .rounding(egui::Rounding::same(10.0)),
                    );
                }
                None => {
                    let (rect, _) = ui.allocate_exact_size(size, egui::Sense::hover());
                    ui.painter().rect_filled(
                        rect,
                        egui::Rounding::same(10.0),
                        egui::Color32::from_rgb(22, 22, 24),
                    );
                    ui.painter().text(
                        rect.center(),
                        egui::Align2::CENTER_CENTER,
                        if self.running {
                            "starting..."
                        } else {
                            "the camera is off"
                        },
                        egui::FontId::proportional(14.0),
                        egui::Color32::from_gray(110),
                    );
                }
            }

            ui.add_space(12.0);

            let mut changed = false;
            ui.horizontal(|ui| {
                let nodes = video_nodes();
                let camera_label = if self.settings.input == TEST_PATTERN {
                    "No camera".to_string()
                } else {
                    self.settings.input.clone()
                };
                egui::ComboBox::from_id_salt("camera")
                    .width(180.0)
                    .selected_text(camera_label)
                    .show_ui(ui, |ui| {
                        for node in &nodes {
                            if ui
                                .selectable_value(&mut self.settings.input, node.clone(), node)
                                .changed()
                            {
                                changed = true;
                            }
                        }
                        if ui
                            .selectable_value(
                                &mut self.settings.input,
                                TEST_PATTERN.to_string(),
                                TEST_PATTERN,
                            )
                            .changed()
                        {
                            changed = true;
                        }
                    });

                ui.add_space(6.0);
                for choice in [
                    Choice::Blur,
                    Choice::Remove,
                    Choice::Replace,
                    Choice::Circle,
                ] {
                    let picked = self.settings.choice == choice;
                    let button = egui::Button::new(choice.label())
                        .rounding(egui::Rounding::same(9.0))
                        .min_size(egui::vec2(72.0, 30.0))
                        .fill(if picked {
                            egui::Color32::from_rgb(38, 92, 132)
                        } else {
                            egui::Color32::from_rgb(38, 38, 42)
                        });
                    if ui.add(button).clicked() && !picked {
                        self.settings.choice = choice;
                        changed = true;
                    }
                }

                ui.add_space(6.0);
                // Person: segment the person with the model that ships in the
                // package. Auto-frame: follow them with the crop. Both are the
                // same switches the command line has, and both take effect at
                // once rather than at the next start.
                if ui
                    .add(toggle("Person", self.settings.person))
                    .on_hover_text(
                        "Blur, remove or replace the background around you, not around a shape",
                    )
                    .clicked()
                {
                    self.settings.person = !self.settings.person;
                    changed = true;
                }
                if ui
                    .add(toggle("Auto-frame", self.settings.auto_frame))
                    .on_hover_text("Crop in and follow your face")
                    .clicked()
                {
                    self.settings.auto_frame = !self.settings.auto_frame;
                    changed = true;
                }

                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    let label = if self.running { "Stop" } else { "Start" };
                    let button = egui::Button::new(egui::RichText::new(label).strong())
                        .rounding(egui::Rounding::same(9.0))
                        .min_size(egui::vec2(92.0, 30.0))
                        .fill(if self.running {
                            egui::Color32::from_rgb(120, 52, 52)
                        } else {
                            egui::Color32::from_rgb(46, 104, 62)
                        });
                    if ui.add(button).clicked() {
                        if self.running {
                            self.stop();
                        } else {
                            self.start();
                        }
                    }
                });
            });

            ui.add_space(8.0);
            if let Some(e) = self.error.clone() {
                ui.label(
                    egui::RichText::new(e)
                        .color(egui::Color32::from_rgb(235, 150, 150))
                        .size(12.5),
                );
            } else if !self.virtual_camera_ok {
                ui.label(
                    egui::RichText::new(
                        self.note
                            .clone()
                            .unwrap_or_else(|| "The virtual camera is not available.".into()),
                    )
                    .color(egui::Color32::from_rgb(210, 180, 120))
                    .size(12.5),
                );
            } else if let Some(m) = self.model_note.clone() {
                ui.label(
                    egui::RichText::new(m)
                        .color(egui::Color32::from_rgb(210, 180, 120))
                        .size(12.5),
                );
            } else if self.running && self.fps >= 5.0 {
                ui.label(
                    egui::RichText::new(format!(
                        "Running. Close this window and the camera keeps working; \
                         run linucast to open it again, linucast --stop to end it."
                    ))
                    .color(egui::Color32::from_rgb(150, 190, 160))
                    .size(12.5),
                );
            } else {
                ui.label(
                    egui::RichText::new("Press Start to send your camera to the virtual camera.")
                        .weak()
                        .size(12.5),
                );
            }

            if changed {
                self.restart();
            }
        });
    }
}

/// File picker without pulling in a toolkit: the `zenity`/`kdialog` on the
/// machine if there is one, otherwise the field can be typed in the CLI.
fn rfd_pick() -> Option<String> {
    for (program, args) in [
        (
            "zenity",
            vec!["--file-selection", "--title=Replacement image"],
        ),
        ("kdialog", vec!["--getopenfilename", ".", "*.png"]),
    ] {
        if let Ok(out) = std::process::Command::new(program).args(&args).output() {
            if out.status.success() {
                let path = String::from_utf8_lossy(&out.stdout).trim().to_string();
                if !path.is_empty() && Path::new(&path).exists() {
                    return Some(path);
                }
            }
        }
    }
    None
}

/// Where a running instance listens for "show" and "stop".
///
/// There is one process, and it owns the camera. Closing the window hides it and
/// leaves the process running, so a way back is needed: running `linucast` again
/// asks the running instance to show its window, and `linucast --stop` asks it
/// to quit. A socket is the smallest thing that does that without pulling in a
/// desktop-specific tray library.
fn control_path() -> std::path::PathBuf {
    let uid = std::process::Command::new("id")
        .arg("-u")
        .output()
        .ok()
        .and_then(|o| {
            String::from_utf8_lossy(&o.stdout)
                .trim()
                .parse::<u32>()
                .ok()
        })
        .unwrap_or(0);
    let dir = std::env::var("XDG_RUNTIME_DIR").unwrap_or_else(|_| "/tmp".to_string());
    std::path::PathBuf::from(dir).join(format!("linucast-{uid}.sock"))
}

/// Send one command to a running instance. `false` means nothing is listening.
fn send_command(command: &str) -> bool {
    use std::io::Write;
    let path = control_path();
    if !path.exists() {
        return false;
    }
    match std::os::unix::net::UnixStream::connect(&path) {
        Ok(mut stream) => {
            let _ = stream.write_all(format!("{command}\n").as_bytes());
            let _ = stream.flush();
            true
        }
        Err(_) => false,
    }
}

/// Listen for commands for as long as the process lives.
fn listen(show: Arc<AtomicBool>, quit: Arc<AtomicBool>, ctx: egui::Context) {
    use std::io::{BufRead, BufReader};
    let path = control_path();
    let _ = std::fs::remove_file(&path);
    let listener = match std::os::unix::net::UnixListener::bind(&path) {
        Ok(l) => l,
        Err(e) => {
            eprintln!("cannot listen on {}: {e}", path.display());
            return;
        }
    };
    std::thread::spawn(move || {
        for stream in listener.incoming().flatten() {
            let mut line = String::new();
            if BufReader::new(stream).read_line(&mut line).is_err() {
                continue;
            }
            match line.trim() {
                "show" => {
                    show.store(true, Ordering::Relaxed);
                    ctx.request_repaint();
                }
                "stop" => {
                    quit.store(true, Ordering::Relaxed);
                    ctx.request_repaint();
                }
                _ => {}
            }
        }
    });
}

fn main() -> eframe::Result<()> {
    let args = Args::parse();
    if args.stop {
        if send_command("stop") {
            println!("linucast: asked the running instance to stop");
        } else {
            println!("linucast: nothing is running");
        }
        return Ok(());
    }
    if send_command("show") {
        // One process owns the camera; a second window would fight it.
        println!("linucast: already running, showing its window");
        return Ok(());
    }
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_inner_size([960.0, 636.0])
            .with_min_inner_size([720.0, 520.0])
            .with_title("Linucast"),
        ..Default::default()
    };
    eframe::run_native(
        "Linucast",
        options,
        Box::new(move |cc| Ok(Box::new(App::new(cc, args)))),
    )
}
