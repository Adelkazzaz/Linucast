# Linucast

An AI virtual camera for Linux. Your webcam, with the background blurred,
removed or replaced, and optional face-tracking auto-framing, published to a
virtual camera that Zoom, Meet, Teams, Discord and OBS can select.

One Rust binary. No Python, no OpenCV, no C++ toolchain, no pybind11.

![Linucast](assets/Linucast-cover.png)

## Install

One command, on Ubuntu or Debian:

```sh
curl -fsSL https://adelkazzaz.github.io/Linucast/install.sh | sudo bash
```

It adds the signed repository, runs `apt update`, and installs the package.

Or do the same by hand:

```sh
curl -fsSL https://adelkazzaz.github.io/Linucast/apt/linucast-archive-keyring.asc \
  | sudo gpg --dearmor -o /usr/share/keyrings/linucast.gpg
echo "deb [signed-by=/usr/share/keyrings/linucast.gpg] https://adelkazzaz.github.io/Linucast/apt stable main" \
  | sudo tee /etc/apt/sources.list.d/linucast.list
sudo apt update && sudo apt install linucast
```

Or take the package on its own, without a repository:

```sh
wget https://github.com/Adelkazzaz/Linucast/releases/download/v0.2.2/linucast_0.2.2_amd64.deb
sudo apt install ./linucast_0.2.2_amd64.deb
```

From source, which needs only cargo:

```sh
cargo build --release && sudo install -m755 target/release/linucast-engine /usr/local/bin/
```

## The window

Run `linucast` with no arguments and the window opens: your camera on the left of
nothing else, the effect applied live, and one row of buttons underneath.

- pick the camera from the ones connected
- pick the effect: Blur, Remove, Replace or Circle
- Start, and your camera appears as a virtual camera in every other program
- **close the window and it keeps running.** The camera stays on, the effect
  stays on, and whatever is using the virtual camera never notices
- `linucast` again brings the window back, in the state you left it
- `linucast --stop` stops for real, releases the camera and exits

Under the preview: the camera, the four effects, **Person**, **Auto-frame**,
and Start or Stop. Person is on by default and blurs around *you*; Auto-frame
crops in and follows you. Turning Person off falls back to the synthetic ellipse.

There is no tray icon. The window is the only thing to open, and closing it is
how you forget about it; `linucast` is how you come back. Everything the window
can do is also a flag, so nothing depends on the window being open:

```
linucast --mode remove            # headless, no window, background dropped
linucast --mask circle --mode blur --mask-size 0.8
```

Circle is an option you turn on. The default is the full frame.

## The person mask

Blur, Remove and Replace work on a mask of you, not on a shape in the middle of
the frame. The model is MediaPipe Selfie Segmentation on ONNX Runtime, and it is
compiled into the binary: 462 KB of weights, no model file to find, and nothing
downloaded at any point.

- **Person** is on by default in the window; turn it off and the effect uses the
  synthetic ellipse, which is faster and looks worse
- **Auto-frame** crops in and follows the centre of the mask
- both are flags too: `--mask model` and `--zoom`, for example
  `linucast-engine --mask model --zoom 1.4 --mode blur`
- a model that will not start, or stops answering, leaves the ellipse doing the
  work and says so; the effect never silently becomes a no-op
- `--model <path>` runs a different ONNX file with the same interface, without
  rebuilding; `--model-stride` sets how often it runs (default every 2 frames)

Why this one, measured on one shared vCPU with the same frames and the same
preprocessing: MediaPipe 5.9 ms median and 0.5 MB, PP-HumanSeg 13.6 ms and
6.2 MB (it also left background behind), MODNet 406 ms and 25.9 MB. All three
are Apache-2.0, so the licence eliminated none of them. Where the file came
from, with its revision and SHA-256, is in
[crates/linucast-infer/models/PROVENANCE.md](crates/linucast-infer/models/PROVENANCE.md).

## Use

Type the name of the program and it runs:

```sh
linucast
```

That is the whole thing. It reads `/dev/video0`, blurs the background, and
writes 1280x720 at 30 fps to `/dev/video10`, which meeting apps see as a camera.
It runs until you press **Ctrl-C**.

What it needs first: the loopback module, once per boot, and your user in the
`video` group (the package's post-install script does both where it can):

```sh
sudo modprobe v4l2loopback video_nr=10 card_label=LinucastCam exclusive_caps=1
```

### The common cases

```sh
linucast                              # blur, the default
linucast --mode remove                # drop the background to black
linucast --mode replace --background ~/wallpaper.png
linucast --zoom 1.8                   # crop in; the crop follows your face
linucast --blur 45                    # a stronger blur
linucast --output /dev/video2         # a different virtual camera node
linucast --input /dev/video4          # a different physical camera
linucast --resolution 1920x1080 --fps 60
linucast --help                       # every option, from the engine itself
```

Anything you pass replaces the default for that option, so
`linucast --mode remove` is remove, not blur-then-remove.

### Is it working?

```sh
v4l2-ctl --list-devices               # which nodes exist, and their names
ls -l /dev/video*                     # what the loopback module created
v4l2-ctl -d /dev/video10 --all | head # what the virtual camera advertises
```

While `linucast` is running it prints a line every five seconds with the frame
rate and the compositor time, which is the quickest sign that frames are moving.

### Using it in a meeting app

Start `linucast` in a terminal, leave it running, then pick the camera in the
app: **LinucastCam** in Zoom's video settings, in Meet's settings under Video,
in Teams under Devices, or as a source in OBS. If the camera is listed but shows
black, the module is loaded but nothing is writing to it - check that
`linucast` is still running. If it is not listed at all, the module is not
loaded, or you are not in the `video` group.

Stop it with **Ctrl-C** in the terminal it runs in.

### The manual form

`linucast` is a small wrapper around the engine. The long form does the same
thing with every option spelled out, and is what you want if you are writing a
unit file or a script:

```sh
linucast-engine --input /dev/video0 --output /dev/video10 \
  --resolution 1280x720 --fps 30 --mode blur --mask ellipse --feather 9
```

`man linucast-engine` documents every flag.

### Defaults

| Option | Default | Meaning |
| --- | --- | --- |
| `--input` | `/dev/video0` | the camera to read from |
| `--output` | `/dev/video10` | the loopback node to write to |
| `--resolution` | `1280x720` | output size, `WxH` |
| `--fps` | `30` | target frame rate |
| `--mode` | `blur` | `blur`, `remove` or `replace` |
| `--mask` | `model` under `linucast`, `none` under `linucast-engine` | `none`, `ellipse`, `circle` or `model` |
| `--mask-size` | `1.0` | circle diameter as a fraction of the frame's short side, 0.2 to 1.0 |
| `--blur` | `25` | blur strength, 1 to 64 |
| `--feather` | `9` | alpha feather in output pixels, 0 disables |
| `--threshold` | `153` | mask threshold, 0 to 255 |
| `--zoom` | `1.0` | crop zoom, 1.0 is the full frame |
| `--background` | none | PNG for `--mode replace`; without it, black |
| `--alpha-scale` | `2` | build the alpha at 1/N resolution |
| `--source` | `auto` | `auto`, `test` or `v4l2` |
| `--sink` | `auto` | `auto`, `v4l2`, `png`, `file` or `none` |
| `--frames` | `0` | stop after N frames; 0 runs until Ctrl-C |
| `--stats-every` | `5` | seconds between progress lines |
| `--model`, `--model-stride` | the model in the package, `2` | for `--mask model`: a different ONNX file, and how often to run it |
| `--png-dir`, `--png-every`, `--sink-file` | none, `1`, none | for `--sink png` and `--sink file` |
| `--dump-format` | off | print the negotiated formats and exit |
| `-v`, `--verbose` | off | `-v` adds progress to the log, `-vv` adds every ioctl |
| `--log-file` | stderr | write the log to a file instead |
| `--diagnose` | off | print one pasteable report about this machine and exit |
| `--bench` | `0` | composite N synthetic frames and report timings, no devices |

## When something goes wrong

A normal run is quiet: one summary line at the end, and warnings when something
is actually wrong. When you need to see more, turn the log up:

```
linucast-engine -v                 # what it is doing
linucast-engine -vv                # every ioctl, with its result and errno
linucast-engine -vv --log-file /tmp/linucast.log
```

The log records the device lifecycle: the node it opened, the format it
negotiated, how many buffers the driver granted, each queue and dequeue with its
errno, the first frame in and the first frame out, and every dropped frame with
the reason. At start-up it records the kernel, the loaded module version, the
package version, the device nodes and whether you are in the `video` group.

If you are reporting a problem, one command collects everything a maintainer
needs:

```
linucast-engine --diagnose
```

That prints the same environment facts plus the devices present, their
permissions and formats, the result of opening the input camera, and a short
self test of the compositor. Paste it into the issue along with a `-vv` log of a
run that went wrong.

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
- the package carries ONNX Runtime in `/usr/lib/linucast`, which is what the
  person mask runs on; nothing else has to be installed for it. That library is
  most of the package: the `.deb` is 14.7 MB, measured from the package the CI
  builds. The exact byte count moves by a few hundred between builds because the
  changelog inside carries a timestamp: 14,677,526 bytes on the run of 8e6f526

## Offline

The program makes no network calls: no telemetry, no update check, no crash
reporting, and nothing leaves the machine. Everything it needs at runtime is in
the package. The one caveat is the install itself: `apt install ./linucast.deb`
fetches the package's dependencies if they are missing, so a machine with no
network at all needs those present already.

## Recording

Recording is not part of this build, deliberately. The old Python version had a
record button; it is left out here on purpose, not forgotten, so that it is not
re-opened as a missing feature. `linucast` shows the effect and sends it to the
virtual camera; capturing it is the job of the program you are already in.

## Status

Working and verified:

- V4L2 capture with format negotiation (YUYV, NV12, RGB24, BGR24, GREY)
- the compositor: subpixel crop and zoom, feathered alpha, temporal mask
  smoothing, blur, remove, replace
- the virtual camera path, end to end: the CI device job loads
  `v4l2loopback`, runs the engine into `/dev/video10`, reads the frames back
  with ffmpeg as an independent consumer, and checks that the centre of the
  frame is sharp while the corners are blurred
- the person mask: MediaPipe Selfie Segmentation on ONNX Runtime, weights
  compiled in, 5.9 ms median per frame at 256x256 on one shared vCPU, with the
  ellipse as the fallback. A test asserts the model's mask is not the ellipse
- 89 unit tests, including the V4L2 struct layouts and ioctl numbers checked
  against the kernel headers, and the model's own input and output

Not done yet, and not claimed:

- **macOS**. A virtual camera there means a CoreMediaIO Camera Extension, which
  is different code, needs signing and notarisation, and needs a real Mac to
  test. Separate phase, after Linux.
- **arm64**. It builds; it has never run.
- **Fedora and Arch packages**. Only the `.deb` and the APT repository exist.

## Frame rate

The engine holds the rate it is asked for, and the window does not cost the
virtual camera anything measurable. Measured on a CI runner with ffmpeg reading
the loopback device for ten seconds, `--fps 30`:

| configuration | frames ffmpeg read | frames per second | the app's own line |
| --- | --- | --- | --- |
| engine, no window | 300 | 30.0 | 30.0 |
| window open | 238 | 23.8 | 23.7 |
| window closed | 239 | 23.9 | 23.8 |

Open and closed are the same number, which is what issue #7 asked for: the
preview is not in the camera's path, and the window drops a frame rather than
slowing the writer when it is busy. The absolute figure sits below 30 because
the compositor takes 26 ms a frame on a shared runner, where the engine path
holds 30.0. Two other runs of the same three configurations read 16.6 / 17.0 and
25.1 / 25.3, so the open-versus-closed comparison is stable while the absolute
number follows the machine. Before the pacing fix the same engine command
delivered 59.9, because the frame clock was polled after the work and let a fast
frame start the next one immediately.

What a frame costs, release build, 1280x720 blur, on **one shared vCPU**: 21.4 ms
with the ellipse mask, 21.9 ms with the person mask. The window's own five-second
line breaks a frame into stages, and on the runner above they were mask 2.0 ms,
composite 26.2 ms, sink 2.5 ms and preview 0.4 ms: the compositor is the cost,
and the model is not. The compositor is parallelised with rayon, so on a desktop
with four to sixteen cores it is well inside a 30 fps frame and the window holds
the rate; **that is reasoned from the parallel design, not measured on a
desktop, and this project does not present it as measured.**

One thing worth knowing when you measure this yourself: `v4l2loopback` repeats
the last frame for a consumer that asks for more than the writer supplies, so
the frame count a program reads back can exceed what was written. The writer's
own line is the rate; the reader's count is what a viewer sees, duplicates
included.

Performance, release build on one shared vCPU: 720p blur 21.4 ms, 640x480 blur
7.1 ms. The compositor is parallelised with rayon, so a normal multi-core
machine should be faster than that.

## Layout

```
Cargo.toml             workspace
crates/linucast-core   device-free: pixels, masks, compositor, tracker, pacing
crates/linucast-v4l2   V4L2 capture and v4l2loopback output
crates/linucast-infer  the model, ONNX Runtime, and the mask sources the
                       engine and the window both use
crates/linucast-engine the binary
ci/device-test.sh      end-to-end loopback test, run by CI on PRs and tags
packaging/debian       .deb
packaging/apt          signed APT repository builder
docs/                  inference and distribution notes
```

## Development

The segmentation model links against ONNX Runtime, which the build fetches once,
pinned by version and hash:

```sh
lib=$(ci/fetch-ort.sh .ort)
export ORT_LIB_LOCATION="$PWD/$lib" ORT_PREFER_DYNAMIC_LINK=1
```

```sh
cargo test --workspace          # 89 tests, no devices needed
cargo fmt --all -- --check
cargo clippy --workspace --all-targets
cargo run -p linucast-engine -- --source test --sink png --png-dir /tmp/frames --frames 10
```

CI runs the fast job (format, clippy, tests) on every push, the loopback device
job on pull requests, tags and `main`, and two measurement jobs: the virtual
camera's frame rate read back with ffmpeg with the window open and closed, and an
install on a clean base with the network cut. Both of those need root and a
kernel module, which is why they live in CI rather than in `cargo test`.

## The old implementation

Everything before the Rust rewrite, the Python app with the C++ core, is
preserved at the tag
[`legacy-v1.1`](https://github.com/Adelkazzaz/Linucast/tree/legacy-v1.1):

```sh
git checkout legacy-v1.1
```

It is not built, tested or packaged any more.

## Licence

Apache-2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE).

## Credits

Linucast is Adel Kazzaz's work, from the first commit in July 2025 to now, under
the Apache License 2.0. What it carries from other people is named in
[NOTICE](NOTICE):

- **MediaPipe Selfie Segmentation**, Google, Apache-2.0. The weights are
  compiled into the binary; the exact revision and hash are in
  [PROVENANCE.md](crates/linucast-infer/models/PROVENANCE.md).
- **ONNX Runtime**, Microsoft, MIT. The package carries it in
  `/usr/lib/linucast`.

The Python version this replaced also used OpenCV, InsightFace and MODNet. None
of them are part of the Rust build.
