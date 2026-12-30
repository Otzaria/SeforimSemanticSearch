//! Positioned reads and writes of large files without mapping them, and the write-back
//! pacing of a long write: mapped pages count in a process's resident set on every OS,
//! read pages do not.

use std::fs::File;
use std::io;
use std::sync::atomic::{AtomicU64, Ordering};

/// Bytes written between two flushes ([`Pacer`]).
pub(crate) const SYNC_EVERY: u64 = 32 << 20;

#[cfg(unix)]
pub(crate) fn read_exact_at(file: &File, buf: &mut [u8], at: u64) -> io::Result<()> {
    std::os::unix::fs::FileExt::read_exact_at(file, buf, at)
}

#[cfg(unix)]
pub(crate) fn write_all_at(file: &File, buf: &[u8], at: u64) -> io::Result<()> {
    std::os::unix::fs::FileExt::write_all_at(file, buf, at)
}

#[cfg(windows)]
pub(crate) fn read_exact_at(file: &File, mut buf: &mut [u8], mut at: u64) -> io::Result<()> {
    use std::os::windows::fs::FileExt;
    while !buf.is_empty() {
        match file.seek_read(buf, at) {
            Ok(0) => return Err(io::ErrorKind::UnexpectedEof.into()),
            Ok(n) => {
                buf = &mut buf[n..];
                at += n as u64;
            }
            Err(error) if error.kind() == io::ErrorKind::Interrupted => {}
            Err(error) => return Err(error),
        }
    }
    Ok(())
}

#[cfg(windows)]
pub(crate) fn write_all_at(file: &File, mut buf: &[u8], mut at: u64) -> io::Result<()> {
    use std::os::windows::fs::FileExt;
    while !buf.is_empty() {
        match file.seek_write(buf, at) {
            Ok(0) => return Err(io::ErrorKind::WriteZero.into()),
            Ok(n) => {
                buf = &buf[n..];
                at += n as u64;
            }
            Err(error) if error.kind() == io::ErrorKind::Interrupted => {}
            Err(error) => return Err(error),
        }
    }
    Ok(())
}

/// Let `file` be written out of order without its gaps being written first. NTFS keeps how
/// far a file holds valid data, and fills everything from there to a write past it with
/// zeros, sized beforehand or not; a sparse file's gap stays unallocated instead. Best effort:
/// a file system without sparse files (FAT, exFAT) fills them. Elsewhere nothing to ask.
pub(crate) fn leave_gaps(file: &File) {
    #[cfg(windows)]
    {
        use std::ffi::c_void;
        use std::os::windows::io::{AsRawHandle, RawHandle};

        const FSCTL_SET_SPARSE: u32 = 0x0009_00C4;

        #[link(name = "kernel32")]
        extern "system" {
            fn DeviceIoControl(
                device: RawHandle,
                code: u32,
                input: *const c_void,
                input_len: u32,
                output: *mut c_void,
                output_len: u32,
                returned: *mut u32,
                overlapped: *mut c_void,
            ) -> i32;
        }

        let mut returned = 0u32;
        // SAFETY: the handle is this open file's; the call takes no buffers (none means "make
        // it sparse") and, the file not being opened for overlapped I/O, needs `returned`.
        let done = unsafe {
            DeviceIoControl(
                file.as_raw_handle(),
                FSCTL_SET_SPARSE,
                std::ptr::null(),
                0,
                std::ptr::null_mut(),
                0,
                &mut returned,
                std::ptr::null_mut(),
            )
        };
        if done == 0 {
            log::debug!("no sparse file: {}", io::Error::last_os_error());
        }
    }
    #[cfg(not(windows))]
    let _ = file;
}

/// Ask the OS to drop `file`'s cached pages in `at..at + len` (`len` 0: to the end). Only
/// clean pages go, so a write is flushed first. Linux and Android; elsewhere nothing.
pub(crate) fn drop_cached(file: &File, at: u64, len: u64) {
    #[cfg(any(target_os = "linux", target_os = "android"))]
    {
        use std::os::fd::AsRawFd;
        // SAFETY: advice only, on a descriptor this file owns.
        unsafe {
            libc::posix_fadvise(
                file.as_raw_fd(),
                at as libc::off_t,
                len as libc::off_t,
                libc::POSIX_FADV_DONTNEED,
            );
        }
    }
    #[cfg(not(any(target_os = "linux", target_os = "android")))]
    let _ = (file, at, len);
}

/// Flushes a file being written every [`SYNC_EVERY`] bytes and drops its written pages, so
/// dirty page cache never piles up (the `bytes_per_sync` practice). Shared by threads.
pub(crate) struct Pacer<'a> {
    file: &'a File,
    unsynced: AtomicU64,
}

impl<'a> Pacer<'a> {
    pub fn new(file: &'a File) -> Self {
        Self {
            file,
            unsynced: AtomicU64::new(0),
        }
    }

    /// `len` more bytes written.
    pub fn wrote(&self, len: u64) -> io::Result<()> {
        if self.unsynced.fetch_add(len, Ordering::Relaxed) + len >= SYNC_EVERY {
            self.unsynced.store(0, Ordering::Relaxed);
            self.file.sync_data()?;
            drop_cached(self.file, 0, 0);
        }
        Ok(())
    }

    pub fn finish(&self) -> io::Result<()> {
        self.file.sync_all()?;
        drop_cached(self.file, 0, 0);
        Ok(())
    }
}

/// Drops the pages of a file being read sequentially, every [`SYNC_EVERY`] bytes behind.
pub(crate) struct ReadBehind<'a> {
    file: &'a File,
    from: u64,
}

impl<'a> ReadBehind<'a> {
    pub fn new(file: &'a File, from: u64) -> Self {
        Self { file, from }
    }

    /// Everything before `at` is read.
    pub fn read_to(&mut self, at: u64) {
        if at >= self.from + SYNC_EVERY {
            drop_cached(self.file, self.from, at - self.from);
            self.from = at;
        }
    }
}

/// A large working buffer the OS takes back the moment it is dropped — an anonymous map —
/// whatever the allocator would keep of freed memory.
pub(crate) struct Scratch(memmap2::MmapMut);

impl Scratch {
    pub fn new(len: usize) -> io::Result<Self> {
        memmap2::MmapMut::map_anon(len.max(1)).map(Self)
    }
}

impl std::ops::Deref for Scratch {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        &self.0
    }
}

impl std::ops::DerefMut for Scratch {
    fn deref_mut(&mut self) -> &mut [u8] {
        &mut self.0
    }
}
