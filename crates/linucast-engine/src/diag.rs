//! Environment facts and the `--diagnose` report.
//!
//! Nothing here changes the frame path. It reads the kernel, the module, the
//! packages and the device nodes, then runs a short self test so a bug report
//! carries facts instead of a description of a symptom.

use std::process::Command;

use linucast_v4l2::CaptureSource;

fn read_trim(path: &str) -> Option<String> {
    std::fs::read_to_string(path)
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
}

fn cmd(program: &str, args: &[&str]) -> Option<String> {
    let out = Command::new(program).args(args).output().ok()?;
    if !out.status.success() {
        return None;
    }
    let s = String::from_utf8_lossy(&out.stdout).trim().to_string();
    if s.is_empty() {
        None
    } else {
        Some(s)
    }
}

/// Package version of a Debian or RPM package, whichever answers.
fn package_version(name: &str) -> Option<String> {
    cmd("dpkg-query", &["-W", "-f=${Version}", name])
        .or_else(|| cmd("rpm", &["-q", "--qf", "%{VERSION}-%{RELEASE}", name]))
}

fn kernel() -> String {
    read_trim("/proc/sys/kernel/osrelease").unwrap_or_else(|| "unknown".into())
}

fn module_version() -> Option<String> {
    read_trim("/sys/module/v4l2loopback/version")
}

fn module_loaded() -> bool {
    std::path::Path::new("/sys/module/v4l2loopback").is_dir()
}

fn in_video_group() -> Option<bool> {
    let groups = cmd("id", &["-nG"])?;
    Some(groups.split_whitespace().any(|g| g == "video"))
}

/// `Some(devices)` parameter of the loaded module, which is how many virtual
/// cameras it was asked for.
fn module_devices_param() -> Option<String> {
    read_trim("/sys/module/v4l2loopback/parameters/devices")
}

fn node_name(path: &str) -> Option<String> {
    let name = std::path::Path::new(path)
        .file_name()?
        .to_str()?
        .to_string();
    if !name.starts_with("video") {
        return None;
    }
    read_trim(&format!("/sys/class/video4linux/{name}/name"))
}

/// One line per environment fact worth having in a bug report.
pub fn environment_lines(input: &str, output: &str) -> Vec<String> {
    let mut v = vec![format!("kernel {}", kernel())];
    match module_version() {
        Some(ver) => v.push(format!("v4l2loopback module {ver}")),
        None => v.push("v4l2loopback module not loaded".into()),
    }
    for pkg in [
        "v4l2loopback-dkms",
        "v4l2loopback-utils",
        "v4l2loopback-modules",
    ] {
        if let Some(ver) = package_version(pkg) {
            v.push(format!("{pkg} package {ver}"));
        }
    }
    if let Some(p) = module_devices_param() {
        v.push(format!("module devices parameter {p}"));
    }
    v.push(format!("input {input}"));
    v.push(format!("output {output}"));
    match in_video_group() {
        Some(true) => v.push("user is in the video group".into()),
        Some(false) => v.push("user is NOT in the video group".into()),
        None => {}
    }
    v
}

fn device_section() -> String {
    let mut out = String::new();
    let mut nodes: Vec<String> = Vec::new();
    if let Ok(rd) = std::fs::read_dir("/dev") {
        for e in rd.flatten() {
            let name = e.file_name().to_string_lossy().to_string();
            if name.starts_with("video") {
                nodes.push(format!("/dev/{name}"));
            }
        }
    }
    nodes.sort();
    if nodes.is_empty() {
        out.push_str("  no /dev/video* nodes at all\n");
        return out;
    }
    for path in nodes {
        let meta = match std::fs::metadata(&path) {
            Ok(m) => m,
            Err(e) => {
                out.push_str(&format!("  {path}: {e}\n"));
                continue;
            }
        };
        use std::os::unix::fs::MetadataExt;
        let name = node_name(&path).unwrap_or_else(|| "?".into());
        let group = cmd("getent", &["group", &meta.gid().to_string()])
            .and_then(|s| s.split(':').next().map(|g| g.to_string()))
            .unwrap_or_else(|| meta.gid().to_string());
        let open = match std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open(&path)
        {
            Ok(_) => "read-write".to_string(),
            Err(e) => format!("open failed: {e}"),
        };
        out.push_str(&format!(
            "  {path}  \"{name}\"  mode {:04o} {}:{}  {}\n",
            meta.mode() & 0o7777,
            meta.uid(),
            group,
            open
        ));
        if let Ok(list) = linucast_v4l2::list_formats(&path) {
            for (code, label) in list {
                out.push_str(&format!("      format 0x{code:08x} {label}\n"));
            }
        }
    }
    out
}

fn input_section(input: &str) -> String {
    let mut out = String::new();
    match linucast_v4l2::V4l2Capture::open(input, 1280, 720, 30) {
        Ok(cap) => {
            let f = cap.format();
            out.push_str(&format!(
                "  opened {} (\"{}\"): {}x{} {} stride {}\n",
                input,
                cap.card(),
                f.width,
                f.height,
                f.format.name(),
                f.stride
            ));
        }
        Err(e) => out.push_str(&format!("  {e}\n")),
    }
    out
}

fn self_test() -> String {
    use linucast_core::compositor::{BackgroundMode, Compositor, CompositorConfig};
    let cfg = CompositorConfig {
        mode: BackgroundMode::Blur,
        blur_strength: 25,
        feather_radius: 9,
        threshold: 153,
        temporal_alpha: 0.5,
        zoom: 1.0,
        alpha_scale: 2,
    };
    let (w, h) = (1280u32, 720u32);
    let mut comp = Compositor::new(cfg, w, h);
    let mut src = linucast_v4l2::TestPattern::new(w, h);
    let mut buf = Vec::new();
    let mut times = Vec::new();
    for _ in 0..12 {
        let meta = match src.next_frame(&mut buf, std::time::Duration::from_millis(50)) {
            Ok(Some(m)) => m,
            _ => return "  synthetic source produced no frame\n".into(),
        };
        let rgb = match src.format().to_rgb(&buf) {
            Some(r) => r,
            None => return "  synthetic frame could not be converted\n".into(),
        };
        let t = std::time::Instant::now();
        let _ = comp.process(
            &rgb,
            None::<&linucast_core::mask::Mask>,
            Some((0.5, 0.5)),
            1.0 / 30.0,
        );
        times.push(t.elapsed().as_secs_f64() * 1000.0);
        let _ = meta;
    }
    times.remove(0);
    let avg = times.iter().sum::<f64>() / times.len() as f64;
    let max = times.iter().cloned().fold(0.0, f64::max);
    format!("  12 synthetic frames at {w}x{h} blur: avg {avg:.2} ms max {max:.2} ms\n")
}

/// The whole report, one command, pasteable as-is.
pub fn report(input: &str, output: &str) -> String {
    let mut s = String::new();
    s.push_str("linucast diagnose\n");
    s.push_str(&format!("version      {}\n", env!("CARGO_PKG_VERSION")));
    s.push_str(&format!("kernel       {}\n", kernel()));
    match (module_loaded(), module_version()) {
        (true, Some(v)) => s.push_str(&format!("module       v4l2loopback {v} (loaded)\n")),
        (true, None) => s.push_str("module       v4l2loopback loaded, version not readable\n"),
        (false, _) => s.push_str("module       v4l2loopback NOT loaded\n"),
    }
    if let Some(p) = module_devices_param() {
        s.push_str(&format!("module param devices {p}\n"));
    }
    let mut pkgs = Vec::new();
    for pkg in [
        "v4l2loopback-dkms",
        "v4l2loopback-utils",
        "v4l2loopback-modules",
    ] {
        if let Some(v) = package_version(pkg) {
            pkgs.push(format!("{pkg} {v}"));
        }
    }
    s.push_str(&format!(
        "package      {}\n",
        if pkgs.is_empty() {
            "not installed by a package manager".to_string()
        } else {
            pkgs.join(", ")
        }
    ));
    match in_video_group() {
        Some(true) => s.push_str("video group  yes\n"),
        Some(false) => s.push_str("video group  NO - the user cannot open a camera without root\n"),
        None => s.push_str("video group  unknown\n"),
    }
    s.push_str(&format!("input        {input}\n"));
    s.push_str(&format!("output       {output}\n"));
    s.push_str("\ndevices\n");
    s.push_str(&device_section());
    s.push_str("\ninput device\n");
    s.push_str(&input_section(input));
    s.push_str("\nself test: does the compositor run at all (synthetic frames, no devices)\n");
    s.push_str(&self_test());
    s
}
