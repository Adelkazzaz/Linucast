//! Hand-written V4L2 ABI: the structs and ioctl numbers we use.
//!
//! The `v4l` crate pulls in bindgen and libclang at build time, which is a poor
//! fit for a project whose whole point is one binary that builds anywhere. These
//! definitions are transcribed from `linux/videodev2.h` and the sizes, offsets
//! and ioctl numbers are asserted against values printed by a C program compiled
//! against the real header (see the tests at the bottom of this file).

#![allow(non_camel_case_types)]

use std::mem::size_of;

// --- capability and buffer flags -------------------------------------------

pub const V4L2_CAP_VIDEO_CAPTURE: u32 = 0x0000_0001;
pub const V4L2_CAP_VIDEO_OUTPUT: u32 = 0x0000_0002;
pub const V4L2_CAP_STREAMING: u32 = 0x0400_0000;
pub const V4L2_CAP_DEVICE_CAPS: u32 = 0x8000_0000;

pub const V4L2_BUF_TYPE_VIDEO_CAPTURE: u32 = 1;
pub const V4L2_BUF_TYPE_VIDEO_OUTPUT: u32 = 2;

pub const V4L2_MEMORY_MMAP: u32 = 1;
pub const V4L2_FIELD_NONE: u32 = 1;

pub const V4L2_BUF_FLAG_MAPPED: u32 = 0x0000_0001;
pub const V4L2_BUF_FLAG_QUEUED: u32 = 0x0000_0002;
pub const V4L2_BUF_FLAG_DONE: u32 = 0x0000_0004;
pub const V4L2_BUF_FLAG_ERROR: u32 = 0x0000_0040;

// --- structs ---------------------------------------------------------------

#[repr(C)]
#[derive(Clone, Copy)]
pub struct v4l2_capability {
    pub driver: [u8; 16],
    pub card: [u8; 32],
    pub bus_info: [u8; 32],
    pub version: u32,
    pub capabilities: u32,
    pub device_caps: u32,
    pub reserved: [u32; 3],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct v4l2_fmtdesc {
    pub index: u32,
    pub type_: u32,
    pub flags: u32,
    pub description: [u8; 32],
    pub pixelformat: u32,
    pub mbus_code: u32,
    pub reserved: [u32; 3],
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct v4l2_pix_format {
    pub width: u32,
    pub height: u32,
    pub pixelformat: u32,
    pub field: u32,
    pub bytesperline: u32,
    pub sizeimage: u32,
    pub colorspace: u32,
    pub priv_: u32,
    pub flags: u32,
    pub ycbcr_enc: u32,
    pub quantization: u32,
    pub xfer_func: u32,
}

/// `v4l2_format` is a u32 tag followed by a 200 byte union; we only ever use the
/// pixel format arm, which starts at offset 8, so the rest is padding.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct v4l2_format {
    pub type_: u32,
    pub _pad: u32,
    pub pix: v4l2_pix_format,
    pub _reserved: [u8; 152],
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct v4l2_requestbuffers {
    pub count: u32,
    pub type_: u32,
    pub memory: u32,
    pub capabilities: u32,
    pub reserved: [u32; 1],
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct v4l2_timeval {
    pub tv_sec: i64,
    pub tv_usec: i64,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct v4l2_timecode {
    pub type_: u32,
    pub flags: u32,
    pub frames: u8,
    pub seconds: u8,
    pub minutes: u8,
    pub hours: u8,
    pub userbits: [u8; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct v4l2_buffer {
    pub index: u32,
    pub type_: u32,
    pub bytesused: u32,
    pub flags: u32,
    pub field: u32,
    pub _pad0: u32,
    pub timestamp: v4l2_timeval,
    pub timecode: v4l2_timecode,
    pub sequence: u32,
    pub memory: u32,
    /// union { u32 offset; unsigned long userptr; int fd; } and `m.planes`
    pub m: [u32; 2],
    pub length: u32,
    pub reserved2: u32,
    pub request_fd: i32,
    pub reserved: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct v4l2_fract {
    pub numerator: u32,
    pub denominator: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct v4l2_streamparm {
    pub type_: u32,
    pub capability: u32,
    pub capturemode: u32,
    pub timeperframe: v4l2_fract,
    pub extendedmode: u32,
    pub readbuffers: u32,
    pub reserved: [u32; 4],
    pub _reserved: [u8; 160],
}

impl v4l2_format {
    pub fn zeroed() -> Self {
        unsafe { std::mem::zeroed() }
    }
}

impl v4l2_streamparm {
    pub fn zeroed() -> Self {
        unsafe { std::mem::zeroed() }
    }
}

impl v4l2_capability {
    pub fn zeroed() -> Self {
        unsafe { std::mem::zeroed() }
    }
}

impl v4l2_fmtdesc {
    pub fn zeroed() -> Self {
        unsafe { std::mem::zeroed() }
    }
}

// --- ioctl numbers ---------------------------------------------------------

const IOC_NRBITS: u32 = 8;
const IOC_TYPEBITS: u32 = 8;
const IOC_SIZEBITS: u32 = 14;
const IOC_NRSHIFT: u32 = 0;
const IOC_TYPESHIFT: u32 = IOC_NRSHIFT + IOC_NRBITS;
const IOC_SIZESHIFT: u32 = IOC_TYPESHIFT + IOC_TYPEBITS;
const IOC_DIRSHIFT: u32 = IOC_SIZESHIFT + IOC_SIZEBITS;
#[allow(dead_code)]
const IOC_NONE: u32 = 0;
const IOC_WRITE: u32 = 1;
const IOC_READ: u32 = 2;

const fn ioc(dir: u32, ty: u32, nr: u32, size: u32) -> libc::c_ulong {
    (((dir << IOC_DIRSHIFT) | (ty << IOC_TYPESHIFT) | (nr << IOC_NRSHIFT) | (size << IOC_SIZESHIFT))
        as i64) as libc::c_ulong
}

const fn ior(ty: u32, nr: u32, size: u32) -> libc::c_ulong {
    ioc(IOC_READ, ty, nr, size)
}
const fn iow(ty: u32, nr: u32, size: u32) -> libc::c_ulong {
    ioc(IOC_WRITE, ty, nr, size)
}
const fn iowr(ty: u32, nr: u32, size: u32) -> libc::c_ulong {
    ioc(IOC_READ | IOC_WRITE, ty, nr, size)
}

const V: u32 = b'V' as u32;

pub const VIDIOC_QUERYCAP: libc::c_ulong = ior(V, 0, size_of::<v4l2_capability>() as u32);
pub const VIDIOC_ENUM_FMT: libc::c_ulong = iowr(V, 2, size_of::<v4l2_fmtdesc>() as u32);
pub const VIDIOC_G_FMT: libc::c_ulong = iowr(V, 4, size_of::<v4l2_format>() as u32);
pub const VIDIOC_S_FMT: libc::c_ulong = iowr(V, 5, size_of::<v4l2_format>() as u32);
pub const VIDIOC_REQBUFS: libc::c_ulong = iowr(V, 8, size_of::<v4l2_requestbuffers>() as u32);
pub const VIDIOC_QUERYBUF: libc::c_ulong = iowr(V, 9, size_of::<v4l2_buffer>() as u32);
pub const VIDIOC_QBUF: libc::c_ulong = iowr(V, 15, size_of::<v4l2_buffer>() as u32);
pub const VIDIOC_DQBUF: libc::c_ulong = iowr(V, 17, size_of::<v4l2_buffer>() as u32);
pub const VIDIOC_STREAMON: libc::c_ulong = iow(V, 18, size_of::<i32>() as u32);
pub const VIDIOC_STREAMOFF: libc::c_ulong = iow(V, 19, size_of::<i32>() as u32);
pub const VIDIOC_G_PARM: libc::c_ulong = iowr(V, 21, size_of::<v4l2_streamparm>() as u32);
pub const VIDIOC_S_PARM: libc::c_ulong = iowr(V, 22, size_of::<v4l2_streamparm>() as u32);

#[cfg(test)]
mod tests {
    use super::*;
    use std::mem::offset_of;

    // Expected values printed by a C program compiled against
    // /usr/include/linux/videodev2.h on x86_64. If a kernel header change ever
    // moves these, this test is the alarm.

    #[test]
    fn struct_sizes_match_the_kernel_header() {
        assert_eq!(size_of::<v4l2_capability>(), 104);
        assert_eq!(size_of::<v4l2_fmtdesc>(), 64);
        assert_eq!(size_of::<v4l2_pix_format>(), 48);
        assert_eq!(size_of::<v4l2_format>(), 208);
        assert_eq!(size_of::<v4l2_requestbuffers>(), 20);
        assert_eq!(size_of::<v4l2_timecode>(), 16);
        assert_eq!(size_of::<v4l2_buffer>(), 88);
        assert_eq!(size_of::<v4l2_streamparm>(), 204);
        assert_eq!(size_of::<v4l2_fract>(), 8);
    }

    #[test]
    fn struct_offsets_match_the_kernel_header() {
        assert_eq!(offset_of!(v4l2_capability, capabilities), 84);
        assert_eq!(offset_of!(v4l2_capability, device_caps), 88);
        assert_eq!(offset_of!(v4l2_fmtdesc, pixelformat), 44);
        assert_eq!(offset_of!(v4l2_format, pix), 8);
        assert_eq!(
            offset_of!(v4l2_format, pix) + offset_of!(v4l2_pix_format, width),
            8
        );
        assert_eq!(
            offset_of!(v4l2_format, pix) + offset_of!(v4l2_pix_format, bytesperline),
            24
        );
        assert_eq!(offset_of!(v4l2_requestbuffers, capabilities), 12);
        assert_eq!(offset_of!(v4l2_buffer, bytesused), 8);
        assert_eq!(offset_of!(v4l2_buffer, flags), 12);
        assert_eq!(offset_of!(v4l2_buffer, timestamp), 24);
        assert_eq!(offset_of!(v4l2_buffer, sequence), 56);
        assert_eq!(offset_of!(v4l2_buffer, memory), 60);
        assert_eq!(offset_of!(v4l2_buffer, m), 64);
        assert_eq!(offset_of!(v4l2_buffer, length), 72);
        assert_eq!(offset_of!(v4l2_streamparm, timeperframe), 12);
    }

    #[test]
    fn ioctl_numbers_match_the_kernel_header() {
        assert_eq!(VIDIOC_QUERYCAP, 2_154_321_408);
        assert_eq!(VIDIOC_ENUM_FMT, 3_225_441_794);
        assert_eq!(VIDIOC_G_FMT, 3_234_878_980);
        assert_eq!(VIDIOC_S_FMT, 3_234_878_981);
        assert_eq!(VIDIOC_REQBUFS, 3_222_558_216);
        assert_eq!(VIDIOC_QUERYBUF, 3_227_014_665);
        assert_eq!(VIDIOC_QBUF, 3_227_014_671);
        assert_eq!(VIDIOC_DQBUF, 3_227_014_673);
        assert_eq!(VIDIOC_STREAMON, 1_074_026_002);
        assert_eq!(VIDIOC_STREAMOFF, 1_074_026_003);
        assert_eq!(VIDIOC_S_PARM, 3_234_616_854);
        assert_eq!(VIDIOC_G_PARM, 3_234_616_853);
    }
}
