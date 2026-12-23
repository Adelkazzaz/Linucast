//! V4L2 capture and v4l2loopback output, plus device-free stand-ins so the whole
//! pipeline can be exercised without a camera.
//!
//! The device code is deliberately small and mirrors the ioctl sequence that
//! known-good v4l2loopback writers use: QUERYCAP, S_FMT, REQBUFS, QUERYBUF,
//! mmap, STREAMON, then DQBUF/QBUF per frame.

pub mod abi;

use std::ffi::CString;
use std::io;
use std::os::unix::io::RawFd;
use std::path::Path;
use std::time::{Duration, Instant};

use linucast_core::color::{gray8_to_rgb, nv12_to_rgb, rgb_to_yuyv, yuyv_to_rgb};
use linucast_core::{PixelFormat, RgbImage};

use abi::*;

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("{0}")]
    Io(String),
    #[error("{0}")]
    Device(String),
    #[error("{0}")]
    Unsupported(String),
}

impl Error {
    fn io(ctx: &str, e: io::Error) -> Self {
        Error::Io(format!("{ctx}: {e}"))
    }
}

pub type Result<T> = std::result::Result<T, Error>;

#[derive(Clone, Copy, Debug)]
pub struct CaptureFormat {
    pub width: u32,
    pub height: u32,
    pub format: PixelFormat,
    pub stride: usize,
    pub size_image: usize,
}

impl CaptureFormat {
    pub fn to_rgb(&self, data: &[u8]) -> Option<RgbImage> {
        match self.format {
            PixelFormat::Yuyv => Some(yuyv_to_rgb(data, self.stride, self.width, self.height)),
            PixelFormat::Nv12 => Some(nv12_to_rgb(data, self.stride, self.width, self.height)),
            PixelFormat::Rgb24 => {
                let need = (self.width as usize) * (self.height as usize) * 3;
                if data.len() < need {
                    return None;
                }
                Some(RgbImage::from_rgb(
                    self.width,
                    self.height,
                    data[..need].to_vec(),
                ))
            }
            PixelFormat::Bgr24 => {
                let need = (self.width as usize) * (self.height as usize) * 3;
                if data.len() < need {
                    return None;
                }
                let mut img = RgbImage::from_rgb(self.width, self.height, data[..need].to_vec());
                for px in img.data.chunks_exact_mut(3) {
                    px.swap(0, 2);
                }
                Some(img)
            }
            PixelFormat::Gray8 => Some(gray8_to_rgb(data, self.stride, self.width, self.height)),
            PixelFormat::Mjpeg => None,
        }
    }

    /// Bytes per pixel of the plane whose stride `bytesperline` describes.
    /// NV12's luma plane is one byte per pixel even though the frame is 1.5.
    pub fn plane_bpp(&self) -> usize {
        match self.format {
            PixelFormat::Yuyv => 2,
            PixelFormat::Nv12 => 1,
            PixelFormat::Rgb24 | PixelFormat::Bgr24 => 3,
            PixelFormat::Gray8 => 1,
            PixelFormat::Mjpeg => 1,
        }
    }

    /// Bytes a full frame occupies, for a sink that needs to size its buffers.
    pub fn frame_bytes(&self) -> usize {
        match self.format {
            PixelFormat::Yuyv => self.stride * self.height as usize,
            PixelFormat::Nv12 => self.stride * self.height as usize * 3 / 2,
            PixelFormat::Rgb24 | PixelFormat::Bgr24 => self.stride * self.height as usize,
            PixelFormat::Gray8 => self.stride * self.height as usize,
            PixelFormat::Mjpeg => self.size_image.max(self.stride * self.height as usize),
        }
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct FrameMeta {
    pub sequence: u32,
    pub timestamp_ns: u64,
    pub bytes: usize,
    pub error: bool,
}

/// A source of frames. `next_frame` returns `Ok(None)` when nothing is ready.
pub trait CaptureSource {
    fn format(&self) -> CaptureFormat;
    fn next_frame(&mut self, out: &mut Vec<u8>, timeout: Duration) -> Result<Option<FrameMeta>>;
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum WriteOutcome {
    Written,
    /// The device had no free buffer, usually because nothing is reading yet.
    Dropped,
}

/// A destination for frames.
pub trait FrameSink {
    fn format(&self) -> CaptureFormat;
    fn write_frame(&mut self, data: &[u8]) -> Result<WriteOutcome>;
}

// --- ioctl plumbing --------------------------------------------------------

unsafe fn xioctl<T>(fd: RawFd, req: libc::c_ulong, arg: *mut T) -> io::Result<()> {
    loop {
        let r = libc::ioctl(fd, req as _, arg);
        if r >= 0 {
            return Ok(());
        }
        let e = io::Error::last_os_error();
        if e.raw_os_error() == Some(libc::EINTR) {
            continue;
        }
        return Err(e);
    }
}

/// Log a failed ioctl with the request name and the errno, so a log file says
/// which call the kernel refused instead of only that the device was unhappy.
fn log_ioctl_error(req: &str, e: &io::Error) {
    log::debug!(
        "ioctl {req} failed: {e} (errno {})",
        e.raw_os_error().unwrap_or(0)
    );
}

fn open_device(path: &str) -> Result<RawFd> {
    let c = CString::new(path).map_err(|_| Error::Device(format!("bad device path {path:?}")))?;
    let fd = unsafe {
        libc::open(
            c.as_ptr(),
            libc::O_RDWR | libc::O_NONBLOCK | libc::O_CLOEXEC,
        )
    };
    if fd < 0 {
        let e = io::Error::last_os_error();
        let hint = match e.raw_os_error() {
            Some(libc::ENOENT) => {
                " (device does not exist: is v4l2loopback loaded, or the camera plugged in?)"
            }
            Some(libc::EACCES) => " (permission denied: add your user to the video group)",
            Some(libc::EBUSY) => " (device busy: another process holds it)",
            _ => "",
        };
        return Err(Error::Device(format!("cannot open {path}: {e}{hint}")));
    }
    Ok(fd)
}

fn query_caps(fd: RawFd) -> Result<(u32, u32, String)> {
    let mut cap = v4l2_capability::zeroed();
    unsafe { xioctl(fd, VIDIOC_QUERYCAP, &mut cap) }
        .map_err(|e| Error::io("VIDIOC_QUERYCAP", e))?;
    let card = String::from_utf8_lossy(&cap.card)
        .trim_end_matches('\0')
        .to_string();
    Ok((cap.capabilities, cap.device_caps, card))
}

/// The capabilities that matter: `device_caps` when the device advertises it.
fn effective_caps(capabilities: u32, device_caps: u32) -> u32 {
    if capabilities & V4L2_CAP_DEVICE_CAPS != 0 {
        device_caps
    } else {
        capabilities
    }
}

pub fn list_formats(path: &str) -> Result<Vec<(u32, String)>> {
    let fd = open_device(path)?;
    let mut out = Vec::new();
    for index in 0..32 {
        let mut desc = v4l2_fmtdesc::zeroed();
        desc.index = index;
        desc.type_ = V4L2_BUF_TYPE_VIDEO_CAPTURE;
        match unsafe { xioctl(fd, VIDIOC_ENUM_FMT, &mut desc) } {
            Ok(()) => {
                let name = String::from_utf8_lossy(&desc.description)
                    .trim_end_matches('\0')
                    .to_string();
                out.push((desc.pixelformat, name));
            }
            Err(_) => break,
        }
    }
    unsafe { libc::close(fd) };
    Ok(out)
}

fn set_pix_format(
    fd: RawFd,
    buf_type: u32,
    want_w: u32,
    want_h: u32,
    prefer: &[PixelFormat],
) -> Result<CaptureFormat> {
    let mut last_err: Option<Error> = None;
    for cand in prefer {
        let mut f = v4l2_format::zeroed();
        f.type_ = buf_type;
        f.pix.width = want_w;
        f.pix.height = want_h;
        f.pix.pixelformat = cand.fourcc();
        f.pix.field = V4L2_FIELD_NONE;
        match unsafe { xioctl(fd, VIDIOC_S_FMT, &mut f) } {
            Ok(()) => {}
            Err(e) => {
                last_err = Some(Error::io(&format!("VIDIOC_S_FMT {}", cand.name()), e));
                continue;
            }
        }
        if f.pix.pixelformat != cand.fourcc() {
            // driver substituted a different format; keep trying the rest
            continue;
        }
        let bpp = match cand {
            PixelFormat::Yuyv => 2,
            PixelFormat::Nv12 => 1,
            PixelFormat::Rgb24 | PixelFormat::Bgr24 => 3,
            PixelFormat::Gray8 => 1,
            PixelFormat::Mjpeg => 1,
        };
        let stride = if f.pix.bytesperline as usize >= f.pix.width as usize * bpp {
            f.pix.bytesperline as usize
        } else {
            f.pix.width as usize * bpp
        };
        let size_image = if f.pix.sizeimage as usize >= stride * f.pix.height as usize {
            f.pix.sizeimage as usize
        } else {
            stride * f.pix.height as usize
        };
        return Ok(CaptureFormat {
            width: f.pix.width,
            height: f.pix.height,
            format: *cand,
            stride,
            size_image,
        });
    }
    Err(last_err.unwrap_or_else(|| {
        Error::Unsupported(format!(
            "device accepted none of the formats {:?}",
            prefer.iter().map(|p| p.name()).collect::<Vec<_>>()
        ))
    }))
}

fn set_fps(fd: RawFd, buf_type: u32, fps: u32) -> Result<()> {
    if fps == 0 {
        return Ok(());
    }
    let mut parm = v4l2_streamparm::zeroed();
    parm.type_ = buf_type;
    parm.timeperframe.numerator = 1;
    parm.timeperframe.denominator = fps;
    unsafe { xioctl(fd, VIDIOC_S_PARM, &mut parm) }.map_err(|e| Error::io("VIDIOC_S_PARM", e))
}

struct MmapBuf {
    ptr: *mut u8,
    len: usize,
}

impl MmapBuf {
    fn as_slice(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }
    fn as_mut_slice(&mut self) -> &mut [u8] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
    }
}

impl Drop for MmapBuf {
    fn drop(&mut self) {
        unsafe {
            libc::munmap(self.ptr as *mut libc::c_void, self.len);
        }
    }
}

// SAFETY: the mapped region is owned by this struct and the device, and only
// touched from the thread that owns the capture/sink object.
unsafe impl Send for MmapBuf {}

fn request_and_map(fd: RawFd, buf_type: u32, count: u32) -> Result<Vec<MmapBuf>> {
    let mut req = v4l2_requestbuffers::default();
    req.count = count;
    req.type_ = buf_type;
    req.memory = V4L2_MEMORY_MMAP;
    unsafe { xioctl(fd, VIDIOC_REQBUFS, &mut req) }.map_err(|e| {
        log_ioctl_error("VIDIOC_REQBUFS", &e);
        Error::io("VIDIOC_REQBUFS", e)
    })?;
    log::debug!(
        "{buf_type:#x}: asked for {count} buffers, driver granted {}",
        req.count
    );
    if req.count == 0 {
        return Err(Error::Device("driver allocated zero buffers".into()));
    }
    let mut bufs = Vec::with_capacity(req.count as usize);
    for index in 0..req.count {
        let mut b = v4l2_buffer::default();
        b.index = index;
        b.type_ = buf_type;
        b.memory = V4L2_MEMORY_MMAP;
        unsafe { xioctl(fd, VIDIOC_QUERYBUF, &mut b) }.map_err(|e| {
            log_ioctl_error("VIDIOC_QUERYBUF", &e);
            Error::io("VIDIOC_QUERYBUF", e)
        })?;
        log::trace!("buffer {index} mapped: {} bytes", b.length);
        let len = b.length as usize;
        let ptr = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                len,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_SHARED,
                fd,
                b.m[0] as libc::off_t,
            )
        };
        if ptr == libc::MAP_FAILED {
            return Err(Error::io("mmap", io::Error::last_os_error()));
        }
        bufs.push(MmapBuf {
            ptr: ptr as *mut u8,
            len,
        });
    }
    Ok(bufs)
}

fn qbuf(fd: RawFd, buf_type: u32, index: u32, bytesused: u32) -> io::Result<()> {
    let mut b = v4l2_buffer::default();
    b.index = index;
    b.type_ = buf_type;
    b.memory = V4L2_MEMORY_MMAP;
    b.bytesused = bytesused;
    b.field = V4L2_FIELD_NONE;
    unsafe { xioctl(fd, VIDIOC_QBUF, &mut b) }
}

fn dqbuf(fd: RawFd, buf_type: u32) -> io::Result<v4l2_buffer> {
    let mut b = v4l2_buffer::default();
    b.type_ = buf_type;
    b.memory = V4L2_MEMORY_MMAP;
    unsafe { xioctl(fd, VIDIOC_DQBUF, &mut b) }?;
    Ok(b)
}

/// True when a dequeue simply found no buffer to hand over.
///
/// v4l2loopback's `vidioc_dqbuf` answers `-EFAULT` for an output device whose
/// queue of writable buffers is empty (`if (!bufd) return -EFAULT;` on the
/// `outbufs_list` path), and that list only refills once something has the
/// camera open. So while nothing consumes the virtual camera - the normal
/// state before Zoom or ffmpeg attaches - every dequeue comes back EFAULT. It
/// means "nothing to write into yet", exactly like EAGAIN, and must not stop
/// the engine.
/// How long one frame waits for the virtual camera to have room for it before
/// it is dropped: long enough to cover the gap between the engine starting and
/// a consumer opening the device, short enough that a pipeline with no consumer
/// keeps running at its normal pace.
const WAIT_FOR_CONSUMER: Duration = Duration::from_millis(2000);

fn is_no_output_buffer(e: &io::Error) -> bool {
    matches!(e.raw_os_error(), Some(code) if code == libc::EAGAIN || code == libc::EFAULT)
}

fn stream(fd: RawFd, buf_type: u32, on: bool) -> io::Result<()> {
    let mut t = buf_type as i32;
    let req = if on {
        VIDIOC_STREAMON
    } else {
        VIDIOC_STREAMOFF
    };
    unsafe { xioctl(fd, req, &mut t) }
}

fn wait_fd(fd: RawFd, events: i16, timeout: Duration) -> io::Result<bool> {
    let mut p = libc::pollfd {
        fd,
        events,
        revents: 0,
    };
    let ms = timeout.as_millis().min(i32::MAX as u128) as i32;
    let r = unsafe { libc::poll(&mut p, 1, ms) };
    if r < 0 {
        let e = io::Error::last_os_error();
        if e.raw_os_error() == Some(libc::EINTR) {
            return Ok(false);
        }
        return Err(e);
    }
    Ok(r > 0 && p.revents != 0)
}

// --- capture ---------------------------------------------------------------

pub struct V4l2Capture {
    fd: RawFd,
    fmt: CaptureFormat,
    bufs: Vec<MmapBuf>,
    streaming: bool,
    path: String,
    pub frames: u64,
}

impl V4l2Capture {
    pub fn open(path: &str, want_w: u32, want_h: u32, want_fps: u32) -> Result<Self> {
        let fd = open_device(path)?;
        let (caps, device_caps, card) = query_caps(fd)?;
        let eff = effective_caps(caps, device_caps);
        if eff & V4L2_CAP_VIDEO_CAPTURE == 0 {
            unsafe { libc::close(fd) };
            return Err(Error::Device(format!(
                "{path} ({card}) is not a capture device (caps 0x{eff:08x})"
            )));
        }
        if eff & V4L2_CAP_STREAMING == 0 {
            unsafe { libc::close(fd) };
            return Err(Error::Device(format!(
                "{path} ({card}) does not support streaming ioctls"
            )));
        }
        let fmt = set_pix_format(
            fd,
            V4L2_BUF_TYPE_VIDEO_CAPTURE,
            want_w,
            want_h,
            &[
                PixelFormat::Yuyv,
                PixelFormat::Nv12,
                PixelFormat::Rgb24,
                PixelFormat::Bgr24,
                PixelFormat::Gray8,
            ],
        )?;
        if let Err(e) = set_fps(fd, V4L2_BUF_TYPE_VIDEO_CAPTURE, want_fps) {
            log::debug!("VIDIOC_S_PARM (frame rate {want_fps}) refused: {e}");
        }
        let bufs = request_and_map(fd, V4L2_BUF_TYPE_VIDEO_CAPTURE, 4)?;
        for i in 0..bufs.len() as u32 {
            qbuf(fd, V4L2_BUF_TYPE_VIDEO_CAPTURE, i, 0)
                .map_err(|e| Error::io("VIDIOC_QBUF (initial)", e))?;
        }
        stream(fd, V4L2_BUF_TYPE_VIDEO_CAPTURE, true).map_err(|e| {
            log_ioctl_error("VIDIOC_STREAMON (capture)", &e);
            Error::io("VIDIOC_STREAMON", e)
        })?;
        log::info!(
            "capture open: {path} \"{card}\" {}x{} {} stride {} at up to {want_fps} fps, {} buffers",
            fmt.width,
            fmt.height,
            fmt.format.name(),
            fmt.stride,
            bufs.len()
        );
        Ok(Self {
            fd,
            fmt,
            bufs,
            streaming: true,
            path: path.to_string(),
            frames: 0,
        })
    }

    pub fn card(&self) -> &str {
        &self.path
    }

    pub fn format(&self) -> CaptureFormat {
        self.fmt
    }

    pub fn next_frame(
        &mut self,
        out: &mut Vec<u8>,
        timeout: Duration,
    ) -> Result<Option<FrameMeta>> {
        if !wait_fd(self.fd, libc::POLLIN, timeout).map_err(|e| Error::io("poll(capture)", e))? {
            return Ok(None);
        }
        let b = match dqbuf(self.fd, V4L2_BUF_TYPE_VIDEO_CAPTURE) {
            Ok(b) => b,
            Err(e) if e.raw_os_error() == Some(libc::EAGAIN) => {
                log::trace!("capture VIDIOC_DQBUF: no frame ready (EAGAIN)");
                return Ok(None);
            }
            Err(e) => {
                log_ioctl_error("VIDIOC_DQBUF (capture)", &e);
                return Err(Error::io("VIDIOC_DQBUF", e));
            }
        };
        log::trace!(
            "capture dequeued buffer {} seq {} {} bytes{}",
            b.index,
            b.sequence,
            b.bytesused,
            if b.flags & V4L2_BUF_FLAG_ERROR != 0 {
                " (flagged error)"
            } else {
                ""
            }
        );
        let index = b.index as usize;
        let used = (b.bytesused as usize).min(self.bufs[index].len);
        out.clear();
        out.extend_from_slice(&self.bufs[index].as_slice()[..used]);
        let meta = FrameMeta {
            sequence: b.sequence,
            timestamp_ns: (b.timestamp.tv_sec as u64) * 1_000_000_000
                + (b.timestamp.tv_usec as u64) * 1_000,
            bytes: used,
            error: b.flags & V4L2_BUF_FLAG_ERROR != 0,
        };
        qbuf(self.fd, V4L2_BUF_TYPE_VIDEO_CAPTURE, b.index, 0).map_err(|e| {
            log_ioctl_error("VIDIOC_QBUF (capture)", &e);
            Error::io("VIDIOC_QBUF", e)
        })?;
        self.frames += 1;
        if self.frames == 1 {
            log::info!("capture: first frame in (seq {})", meta.sequence);
        }
        Ok(Some(meta))
    }
}

impl CaptureSource for V4l2Capture {
    fn format(&self) -> CaptureFormat {
        V4l2Capture::format(self)
    }

    fn next_frame(&mut self, out: &mut Vec<u8>, timeout: Duration) -> Result<Option<FrameMeta>> {
        V4l2Capture::next_frame(self, out, timeout)
    }
}

impl Drop for V4l2Capture {
    fn drop(&mut self) {
        if self.streaming {
            let _ = stream(self.fd, V4L2_BUF_TYPE_VIDEO_CAPTURE, false);
        }
        self.bufs.clear();
        unsafe { libc::close(self.fd) };
    }
}

// --- output (v4l2loopback) -------------------------------------------------

pub struct V4l2Output {
    fd: RawFd,
    fmt: CaptureFormat,
    bufs: Vec<MmapBuf>,
    streaming: bool,
    path: String,
    pub written: u64,
    pub drops: u64,
    traced: bool,
}

impl V4l2Output {
    pub fn open(path: &str, want_w: u32, want_h: u32, want_fps: u32) -> Result<Self> {
        let fd = open_device(path)?;
        let (caps, device_caps, card) = query_caps(fd)?;
        let eff = effective_caps(caps, device_caps);
        if eff & V4L2_CAP_VIDEO_OUTPUT == 0 {
            unsafe { libc::close(fd) };
            return Err(Error::Device(format!(
                "{path} ({card}) does not offer a video output node (caps 0x{eff:08x}); \
                 is it a v4l2loopback device, and is a consumer already attached?"
            )));
        }
        if eff & V4L2_CAP_STREAMING == 0 {
            unsafe { libc::close(fd) };
            return Err(Error::Device(format!("{path} ({card}) cannot stream")));
        }
        let fmt = set_pix_format(
            fd,
            V4L2_BUF_TYPE_VIDEO_OUTPUT,
            want_w,
            want_h,
            &[PixelFormat::Yuyv, PixelFormat::Nv12, PixelFormat::Rgb24],
        )?;
        let _ = set_fps(fd, V4L2_BUF_TYPE_VIDEO_OUTPUT, want_fps);
        let bufs = request_and_map(fd, V4L2_BUF_TYPE_VIDEO_OUTPUT, 2)?;
        // Prime the queue the way every known-good v4l2loopback writer does:
        // every buffer is handed to the driver before streaming starts, so the
        // first dequeue has something to return. Relying on REQBUFS to prime it
        // is what left the queue empty here.
        for index in 0..bufs.len() as u32 {
            qbuf(fd, V4L2_BUF_TYPE_VIDEO_OUTPUT, index, 0)
                .map_err(|e| Error::io("VIDIOC_QBUF (output, initial)", e))?;
        }
        stream(fd, V4L2_BUF_TYPE_VIDEO_OUTPUT, true)
            .map_err(|e| Error::io("VIDIOC_STREAMON (output)", e))?;
        log::info!(
            "output: primed {} buffers on {path} ({}x{} {})",
            bufs.len(),
            fmt.width,
            fmt.height,
            fmt.format.name()
        );
        Ok(Self {
            fd,
            fmt,
            bufs,
            streaming: true,
            path: path.to_string(),
            written: 0,
            drops: 0,
            traced: false,
        })
    }

    pub fn format(&self) -> CaptureFormat {
        self.fmt
    }

    pub fn path(&self) -> &str {
        &self.path
    }

    /// Write one frame into the loopback device.
    ///
    /// The queue only has room once a consumer has the camera open, so a frame
    /// waits up to WAIT_FOR_CONSUMER for room before it is dropped. Waiting
    /// matters: dropping instantly would burn the caller's whole frame budget
    /// in the seconds before Zoom or ffmpeg attaches, and the camera would go
    /// quiet exactly when something starts listening.
    pub fn write_frame(&mut self, data: &[u8]) -> Result<WriteOutcome> {
        if data.len() > self.fmt.frame_bytes().max(self.bufs[0].len) {
            return Err(Error::Device(format!(
                "frame of {} bytes does not fit the device buffer",
                data.len()
            )));
        }
        let deadline = Instant::now() + WAIT_FOR_CONSUMER;
        let b = loop {
            let ready = wait_fd(self.fd, libc::POLLOUT, Duration::from_millis(5))
                .map_err(|e| Error::io("poll(output)", e))?;
            if ready {
                match dqbuf(self.fd, V4L2_BUF_TYPE_VIDEO_OUTPUT) {
                    Ok(b) => break b,
                    Err(e) if is_no_output_buffer(&e) => {
                        if !self.traced {
                            self.traced = true;
                            log::info!(
                                "output: no writable buffer yet ({}), {} written, {} dropped so far",
                                e,
                                self.written,
                                self.drops
                            );
                        }
                        if Instant::now() >= deadline {
                            self.drops += 1;
                            log::debug!(
                                "output: dropped frame {} - no room for it after {} ms",
                                self.drops,
                                WAIT_FOR_CONSUMER.as_millis()
                            );
                            return Ok(WriteOutcome::Dropped);
                        }
                        std::thread::sleep(Duration::from_millis(5));
                    }
                    Err(e) => {
                        log_ioctl_error("VIDIOC_DQBUF (output)", &e);
                        return Err(Error::io("VIDIOC_DQBUF (output)", e));
                    }
                }
            } else if Instant::now() >= deadline {
                self.drops += 1;
                log::debug!(
                    "output: dropped frame {} - the device never became writable",
                    self.drops
                );
                return Ok(WriteOutcome::Dropped);
            }
        };
        let index = b.index as usize;
        let n = data.len().min(self.bufs[index].len);
        self.bufs[index].as_mut_slice()[..n].copy_from_slice(&data[..n]);
        qbuf(self.fd, V4L2_BUF_TYPE_VIDEO_OUTPUT, b.index, n as u32).map_err(|e| {
            log_ioctl_error("VIDIOC_QBUF (output)", &e);
            Error::io("VIDIOC_QBUF (output)", e)
        })?;
        self.written += 1;
        if self.written == 1 {
            log::info!("output: first frame written to {}", self.path);
        }
        Ok(WriteOutcome::Written)
    }
}

impl FrameSink for V4l2Output {
    fn format(&self) -> CaptureFormat {
        V4l2Output::format(self)
    }

    fn write_frame(&mut self, data: &[u8]) -> Result<WriteOutcome> {
        V4l2Output::write_frame(self, data)
    }
}

impl Drop for V4l2Output {
    fn drop(&mut self) {
        if self.streaming {
            let _ = stream(self.fd, V4L2_BUF_TYPE_VIDEO_OUTPUT, false);
        }
        self.bufs.clear();
        unsafe { libc::close(self.fd) };
    }
}

// --- device-free stand-ins -------------------------------------------------

/// A moving synthetic scene in YUYV, so the capture path is exercised exactly
/// the way a UVC camera exercises it: YUYV in, RGB out.
pub struct TestPattern {
    fmt: CaptureFormat,
    frame: u32,
}

impl TestPattern {
    pub fn new(width: u32, height: u32) -> Self {
        let width = width.max(2) & !1;
        let height = height.max(2) & !1;
        Self {
            fmt: CaptureFormat {
                width,
                height,
                format: PixelFormat::Yuyv,
                stride: width as usize * 2,
                size_image: width as usize * 2 * height as usize,
            },
            frame: 0,
        }
    }

    pub fn image_at(&self, frame: u32) -> RgbImage {
        let w = self.fmt.width;
        let h = self.fmt.height;
        let mut img = RgbImage::new(w, h);
        // checkerboard so blurring is measurable
        for y in 0..h {
            for x in 0..w {
                let on = ((x / 8) + (y / 8)) % 2 == 0;
                let v = if on { 235 } else { 20 };
                img.set_pixel(x, y, [v, v, v]);
            }
        }
        // a moving bright bar, so a reader can tell frames apart
        let bar_x = (frame * 7) % w;
        for y in (h / 2 - 6)..(h / 2 + 6).min(h) {
            for x in bar_x..(bar_x + 24).min(w) {
                img.set_pixel(x, y, [255, 255, 255]);
            }
        }
        // a coloured corner marker
        for y in 0..(h / 8).max(1) {
            for x in 0..(w / 8).max(1) {
                img.set_pixel(x, y, [255, 40, 40]);
            }
        }
        img
    }
}

impl CaptureSource for TestPattern {
    fn format(&self) -> CaptureFormat {
        self.fmt
    }

    fn next_frame(&mut self, out: &mut Vec<u8>, _timeout: Duration) -> Result<Option<FrameMeta>> {
        let img = self.image_at(self.frame);
        let yuyv = rgb_to_yuyv(&img);
        out.clear();
        out.extend_from_slice(&yuyv);
        let meta = FrameMeta {
            sequence: self.frame,
            timestamp_ns: self.frame as u64 * 33_333_333,
            bytes: out.len(),
            error: false,
        };
        self.frame += 1;
        Ok(Some(meta))
    }
}

/// Writes raw RGB frames to a file, for tests and for `--sink file`.
pub struct FileSink {
    file: std::fs::File,
    fmt: CaptureFormat,
    pub frames: u64,
}

impl FileSink {
    pub fn create(path: &Path, width: u32, height: u32) -> Result<Self> {
        let file = std::fs::File::create(path).map_err(|e| Error::io("create sink file", e))?;
        Ok(Self {
            file,
            fmt: CaptureFormat {
                width,
                height,
                format: PixelFormat::Rgb24,
                stride: width as usize * 3,
                size_image: width as usize * height as usize * 3,
            },
            frames: 0,
        })
    }
}

impl FrameSink for FileSink {
    fn format(&self) -> CaptureFormat {
        self.fmt
    }

    fn write_frame(&mut self, data: &[u8]) -> Result<WriteOutcome> {
        use std::io::Write;
        self.file
            .write_all(data)
            .map_err(|e| Error::io("write sink file", e))?;
        self.frames += 1;
        Ok(WriteOutcome::Written)
    }
}

/// Counts frames and keeps the last one, for tests that do not need a device.
pub struct MemorySink {
    fmt: CaptureFormat,
    pub last: Vec<u8>,
    pub frames: u64,
}

impl MemorySink {
    pub fn new(width: u32, height: u32) -> Self {
        Self {
            fmt: CaptureFormat {
                width,
                height,
                format: PixelFormat::Rgb24,
                stride: width as usize * 3,
                size_image: width as usize * height as usize * 3,
            },
            last: Vec::new(),
            frames: 0,
        }
    }

    pub fn last_image(&self) -> Option<RgbImage> {
        if self.last.is_empty() {
            return None;
        }
        Some(RgbImage::from_rgb(
            self.fmt.width,
            self.fmt.height,
            self.last.clone(),
        ))
    }
}

impl FrameSink for MemorySink {
    fn format(&self) -> CaptureFormat {
        self.fmt
    }

    fn write_frame(&mut self, data: &[u8]) -> Result<WriteOutcome> {
        self.last.clear();
        self.last.extend_from_slice(data);
        self.frames += 1;
        Ok(WriteOutcome::Written)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_pattern_is_a_stable_yuyv_frame() {
        let mut src = TestPattern::new(64, 48);
        let fmt = src.format();
        assert_eq!(fmt.format, PixelFormat::Yuyv);
        assert_eq!(fmt.stride, 128);
        let mut buf = Vec::new();
        let meta = src
            .next_frame(&mut buf, Duration::from_millis(1))
            .unwrap()
            .unwrap();
        assert_eq!(meta.bytes, 64 * 48 * 2);
        let img = fmt.to_rgb(&buf).unwrap();
        assert_eq!(img.width, 64);
        // the marker corner is red-ish
        let px = img.pixel(1, 1);
        assert!(px[0] > 200 && px[1] < 120, "corner marker {px:?}");
    }

    #[test]
    fn test_pattern_frames_differ_over_time() {
        let mut src = TestPattern::new(64, 48);
        let fmt = src.format();
        let mut a = Vec::new();
        let mut b = Vec::new();
        src.next_frame(&mut a, Duration::from_millis(1)).unwrap();
        for _ in 0..3 {
            src.next_frame(&mut b, Duration::from_millis(1)).unwrap();
        }
        assert_ne!(a, b, "the moving bar should change the frame");
        assert!(fmt.to_rgb(&a).is_some());
    }

    #[test]
    fn test_pattern_rounds_odd_sizes() {
        let src = TestPattern::new(65, 49);
        assert_eq!(src.format().width, 64);
        assert_eq!(src.format().height, 48);
    }

    #[test]
    fn frame_bytes_matches_the_format() {
        let yuyv = CaptureFormat {
            width: 640,
            height: 480,
            format: PixelFormat::Yuyv,
            stride: 1280,
            size_image: 1280 * 480,
        };
        assert_eq!(yuyv.frame_bytes(), 640 * 480 * 2);
        let nv12 = CaptureFormat {
            format: PixelFormat::Nv12,
            stride: 640,
            ..yuyv
        };
        assert_eq!(nv12.plane_bpp(), 1);
        assert_eq!(nv12.frame_bytes(), 640 * 480 * 3 / 2);
        let rgb = CaptureFormat {
            width: 640,
            height: 480,
            format: PixelFormat::Rgb24,
            stride: 1920,
            size_image: 1920 * 480,
        };
        assert_eq!(rgb.frame_bytes(), 640 * 480 * 3);
    }

    #[test]
    fn bgr_conversion_swaps_channels() {
        let fmt = CaptureFormat {
            width: 2,
            height: 1,
            format: PixelFormat::Bgr24,
            stride: 6,
            size_image: 6,
        };
        let img = fmt.to_rgb(&[10, 20, 30, 40, 50, 60]).unwrap();
        assert_eq!(img.pixel(0, 0), [30, 20, 10]);
        assert_eq!(img.pixel(1, 0), [60, 50, 40]);
    }

    #[test]
    fn memory_sink_keeps_the_last_frame() {
        let mut sink = MemorySink::new(4, 2);
        let data = vec![7u8; 24];
        sink.write_frame(&data).unwrap();
        assert_eq!(sink.frames, 1);
        let img = sink.last_image().unwrap();
        assert_eq!(img.pixel(0, 0), [7, 7, 7]);
    }

    #[test]
    fn opening_a_missing_device_is_a_clear_error() {
        let err = match V4l2Capture::open("/dev/does-not-exist", 640, 480, 30) {
            Ok(_) => panic!("opening a missing device must fail"),
            Err(e) => e,
        };
        let text = err.to_string();
        assert!(text.contains("cannot open"), "{text}");
        assert!(text.contains("v4l2loopback"), "{text}");
    }

    #[test]
    fn opening_a_non_video_file_fails_cleanly() {
        let path =
            std::env::temp_dir().join(format!("linucast-not-a-device-{}", std::process::id()));
        std::fs::write(&path, b"not a video device").unwrap();
        let err = match V4l2Output::open(path.to_str().unwrap(), 640, 480, 30) {
            Ok(_) => panic!("a plain file is not a video device"),
            Err(e) => e,
        };
        let text = err.to_string();
        assert!(
            text.contains("VIDIOC_QUERYCAP") || text.contains("does not offer"),
            "{text}"
        );
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn an_empty_output_queue_is_not_a_fatal_error() {
        // EFAULT is what v4l2loopback returns from DQBUF on an output device
        // with an empty outbufs_list, the normal state until a consumer
        // attaches. It must count as a dropped frame, not an exit.
        assert!(is_no_output_buffer(&io::Error::from_raw_os_error(
            libc::EFAULT
        )));
        assert!(is_no_output_buffer(&io::Error::from_raw_os_error(
            libc::EAGAIN
        )));
        assert!(!is_no_output_buffer(&io::Error::from_raw_os_error(
            libc::EINVAL
        )));
        assert!(!is_no_output_buffer(&io::Error::from_raw_os_error(
            libc::ENODEV
        )));
    }
}
