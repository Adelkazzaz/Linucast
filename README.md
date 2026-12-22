# Linucast

An AI virtual camera for Linux. Your webcam, with the background blurred,
removed or replaced, and optional face-tracking auto-framing, published to a
virtual camera that Zoom, Meet, Teams, Discord and OBS can select.

One Rust binary. No Python, no OpenCV, no C++ toolchain, no pybind11.

![Linucast](assets/Linucast-cover.png)

## Install

Ubuntu and Debian, from the package:

```sh
sudo apt install ./linucast_0.2.0_amd64.deb
```

Or from the APT repository, so `apt upgrade` keeps it current:

```sh
curl -fsSL https://adelkazzaz.github.io/Linucast/apt/linucast-archive-keyring.asc \
  | sudo gpg --dearmor -o /usr/share/keyrings/linucast.gpg
echo "deb [signed-by=/usr/share/keyrings/linucast.gpg] https://adelkazzaz.github.io/Linucast/apt stable main" \
  | sudo tee /etc/apt/sources.list.d/linucast.list
sudo apt update && sudo apt install linucast
```

From source, which needs only cargo:

```sh
cargo build --release && sudo install -m755 target/release/linucast-engine /usr/local/bin/
```

## Use

```sh
sudo modprobe v4l2loopback video_nr=10 card_label=LinucastCam exclusive_caps=1
linucast-engine --input /dev/video0 --output /dev/video10 --mode blur
```

Then pick **LinucastCam** as the camera in your meeting app.

```sh
linucast-engine --mode replace --background ~/wallpaper.png   # replace the background
linucast-engine --mode remove                                 # black background
linucast-engine --zoom 1.8                                    # crop in, tracked with a Kalman filter
man linucast-engine                                           # every option
```

If the camera does not appear in your meeting app, add yourself to the `video`
group (`sudo usermod -aG video $USER`, then log out and back in) and check that
`/dev/video10` exists.

## Try it without a camera or a kernel module

The engine generates its own test pattern, so the whole pipeline runs anywhere:

```sh
linucast-engine --source test --sink png --png-dir /tmp/frames --frames 30 --mask ellipse
linucast-engine --bench 300 --resolution 1280x720 --mode blur
```

## Requirements

- Linux with V4L2, x86_64 (arm64 builds but is untested)
- `v4l2loopback` kernel module for the virtual camera: `v4l2loopback-dkms` on
  Debian and Ubuntu, `akmod-v4l2loopback` from RPM Fusion on Fedora
- glibc 2.28 or newer

## Status

Working and verified:

- V4L2 capture with format negotiation (YUYV, NV12, RGB24, BGR24, GREY)
- the compositor: subpixel crop and zoom, feathered alpha, temporal mask
  smoothing, blur, remove, replace
- the virtual camera path, end to end: the CI device job loads
  `v4l2loopback`, runs the engine into `/dev/video10`, reads the frames back
  with ffmpeg as an independent consumer, and checks that the centre of the
  frame is sharp while the corners are blurred
- 77 unit tests, including the V4L2 struct layouts and ioctl numbers checked
  against the kernel headers

Not done yet, and not claimed:

- **macOS**. A virtual camera there means a CoreMediaIO Camera Extension, which
  is different code, needs signing and notarisation, and needs a real Mac to
  test. Separate phase, after Linux.
- **arm64**. It builds; it has never run.
- **the model**. The mask source today is `none` or a synthetic ellipse.
  `crates/linucast-infer` holds the letterbox, normalisation and
  logits-to-mask code with tests, and the runtime choice is open; see
  [docs/inference.md](docs/inference.md).
- **Fedora and Arch packages**. Only the `.deb` and the APT repository exist.

Performance, release build on one shared vCPU: 720p blur 14.4 ms, 720p remove
7.1 ms, 640x480 blur 4.7 ms. The compositor is parallelised with rayon, so a
normal multi-core machine should be faster than that.

## Layout

```
Cargo.toml             workspace
crates/linucast-core   device-free: pixels, masks, compositor, tracker, pacing
crates/linucast-v4l2   V4L2 capture and v4l2loopback output
crates/linucast-infer  model plumbing: letterbox, normalise, logits to mask
crates/linucast-engine the binary
ci/device-test.sh      end-to-end loopback test, run by CI on PRs and tags
packaging/debian       .deb
packaging/apt          signed APT repository builder
docs/                  inference and distribution notes
```

## Development

```sh
cargo test --workspace          # 77 tests, no devices needed
cargo fmt --all -- --check
cargo clippy --workspace --all-targets
cargo run -p linucast-engine -- --source test --sink png --png-dir /tmp/frames --frames 10
```

CI runs the fast job (format, clippy, tests) on every push, and the loopback
device job on pull requests and tags, because that one has to install a kernel
module.

## The old implementation

Everything before the Rust rewrite, the Python app with the C++ core, is
preserved at the tag
[`legacy-v1.1`](https://github.com/Adelkazzaz/Linucast/tree/legacy-v1.1):

```sh
git checkout legacy-v1.1
```

It is not built, tested or packaged any more.

## Licence

Apache-2.0. See [LICENSE](LICENSE).
