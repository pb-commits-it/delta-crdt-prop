#![allow(clippy::cast_ptr_alignment)]
//! Compact, memory-capped address-sorted coalescing freelist allocator for `wasm32`.
//!
//! Enforces a hard 64 MiB linear-memory ceiling (`1024` 64 KiB WebAssembly pages),
//! coalesces adjacent freed blocks immediately to avoid fragmentation, and
//! rejects alignments `> 8` or overflowing layouts cleanly by returning null.

use core::alloc::Layout;
use core::mem::size_of;
use core::ptr::{self, null_mut};

/// Maximum linear memory allowed for the WASM allocator (64 MiB = 1024 pages).
pub const MAX_HEAP_BYTES: usize = 64 * 1024 * 1024;
#[cfg(target_arch = "wasm32")]
const MAX_WASM_PAGES: usize = MAX_HEAP_BYTES / 65_536;
#[cfg(target_arch = "wasm32")]
const WASM_PAGE_BYTES: usize = 65_536;

const HEADER_ALIGN: usize = 8;
const HEADER_SIZE: usize = size_of::<BlockHeader>();
const MIN_SPLIT_REMAINDER: usize = HEADER_SIZE + HEADER_ALIGN;

#[repr(C, align(8))]
struct BlockHeader {
    size: usize,
    next: *mut BlockHeader,
}

/// Address-sorted first-fit coalescing freelist core (tested natively on host
/// and wired as `#[global_allocator]` on `wasm32`).
pub struct FreelistCore {
    free_head: *mut BlockHeader,
    /// Requested bytes currently handed out (8-byte-rounded payloads plus
    /// headers; split remainders are not counted).
    in_use: usize,
}

impl FreelistCore {
    pub const fn new() -> Self {
        Self {
            free_head: null_mut(),
            in_use: 0,
        }
    }

    /// Returns the bytes currently allocated (payloads plus block headers).
    pub fn in_use(&self) -> usize {
        self.in_use
    }

    /// Allocates memory matching `layout`, invoking `grow(min_bytes)` if no
    /// existing free block fits.
    ///
    /// # Safety
    /// Caller must ensure single-threaded exclusive access and that `grow`
    /// returns an 8-byte aligned, non-overlapping writable region of at least
    /// `min_bytes` (with `region_bytes % 8 == 0`).
    pub unsafe fn alloc_with<F>(&mut self, layout: Layout, grow: F) -> *mut u8
    where
        F: FnOnce(usize) -> Option<(*mut u8, usize)>,
    {
        if layout.size() == 0 {
            return ptr::without_provenance_mut(layout.align());
        }
        if layout.align() > HEADER_ALIGN {
            return null_mut();
        }
        let Some(req) = align_up_8(layout.size()) else {
            return null_mut();
        };
        if req > MAX_HEAP_BYTES {
            return null_mut();
        }
        let Some(total_needed) = req.checked_add(HEADER_SIZE) else {
            return null_mut();
        };
        if total_needed > MAX_HEAP_BYTES {
            return null_mut();
        }

        // First-fit search in address-sorted freelist.
        let mut prev: *mut BlockHeader = null_mut();
        let mut cur = self.free_head;
        while !cur.is_null() {
            // SAFETY: `cur` is a valid free block header inserted by `insert_free_block`.
            let cur_size = unsafe { (*cur).size };
            let cur_next = unsafe { (*cur).next };
            if cur_size >= req {
                if cur_size >= req.saturating_add(MIN_SPLIT_REMAINDER) {
                    let tail_size = cur_size - req - HEADER_SIZE;
                    // SAFETY: `cur` owns `HEADER_SIZE + cur_size` contiguous bytes and `req` is 8-byte aligned.
                    let tail = unsafe {
                        cur.cast::<u8>()
                            .add(HEADER_SIZE + req)
                            .cast::<BlockHeader>()
                    };
                    unsafe {
                        (*tail).size = tail_size;
                        (*tail).next = cur_next;
                        (*cur).size = req;
                        (*cur).next = null_mut();
                    }
                    if prev.is_null() {
                        self.free_head = tail;
                    } else {
                        unsafe {
                            (*prev).next = tail;
                        }
                    }
                } else {
                    if prev.is_null() {
                        self.free_head = cur_next;
                    } else {
                        unsafe {
                            (*prev).next = cur_next;
                        }
                    }
                    unsafe {
                        (*cur).next = null_mut();
                    }
                }
                self.in_use += HEADER_SIZE + req;
                // SAFETY: payload immediately follows `BlockHeader`.
                return unsafe { cur.cast::<u8>().add(HEADER_SIZE) };
            }
            prev = cur;
            cur = cur_next;
        }

        // No free block fit; request a fresh backing region.
        let Some((base, region_bytes)) = grow(total_needed) else {
            return null_mut();
        };
        if base.is_null()
            || (base as usize) % HEADER_ALIGN != 0
            || region_bytes < total_needed
            || region_bytes % HEADER_ALIGN != 0
        {
            return null_mut();
        }

        let blk = base.cast::<BlockHeader>();
        let avail = region_bytes - HEADER_SIZE;
        if avail >= req.saturating_add(MIN_SPLIT_REMAINDER) {
            let tail_size = avail - req - HEADER_SIZE;
            // SAFETY: fresh region covers `HEADER_SIZE + avail` bytes and `base` + `req` are 8-byte aligned.
            unsafe {
                (*blk).size = req;
                (*blk).next = null_mut();
                let tail = base.add(HEADER_SIZE + req).cast::<BlockHeader>();
                (*tail).size = tail_size;
                (*tail).next = null_mut();
                self.insert_free_block(tail);
            }
        } else {
            unsafe {
                (*blk).size = avail;
                (*blk).next = null_mut();
            }
        }
        self.in_use += HEADER_SIZE + req;
        // SAFETY: payload starts at `base + HEADER_SIZE`.
        unsafe { base.add(HEADER_SIZE) }
    }

    /// Returns a previously allocated block to the address-sorted freelist,
    /// coalescing with immediately adjacent free blocks on both sides.
    ///
    /// # Safety
    /// `ptr` must have been returned by `alloc_with` on this instance with the
    /// same `layout` and must not have been freed already.
    pub unsafe fn dealloc(&mut self, ptr: *mut u8, layout: Layout) {
        if layout.size() == 0 || ptr.is_null() {
            return;
        }
        // SAFETY: `ptr` points immediately past `BlockHeader`.
        let blk = unsafe { ptr.sub(HEADER_SIZE).cast::<BlockHeader>() };
        let req = align_up_8(layout.size()).unwrap_or(0);
        self.in_use = self.in_use.saturating_sub(HEADER_SIZE + req);
        unsafe {
            self.insert_free_block(blk);
        }
    }

    unsafe fn insert_free_block(&mut self, blk: *mut BlockHeader) {
        let blk_addr = blk as usize;
        let mut prev: *mut BlockHeader = null_mut();
        let mut cur = self.free_head;
        while !cur.is_null() && (cur as usize) < blk_addr {
            prev = cur;
            cur = unsafe { (*cur).next };
        }

        unsafe {
            (*blk).next = cur;
        }
        if prev.is_null() {
            self.free_head = blk;
        } else {
            unsafe {
                (*prev).next = blk;
            }
        }

        // Coalesce forward with `cur`.
        if !cur.is_null() {
            let blk_end = blk_addr
                .saturating_add(HEADER_SIZE)
                .saturating_add(unsafe { (*blk).size });
            if blk_end == cur as usize {
                unsafe {
                    (*blk).size = (*blk)
                        .size
                        .saturating_add(HEADER_SIZE)
                        .saturating_add((*cur).size);
                    (*blk).next = (*cur).next;
                }
            }
        }

        // Coalesce backward with `prev`.
        if !prev.is_null() {
            let prev_end = (prev as usize)
                .saturating_add(HEADER_SIZE)
                .saturating_add(unsafe { (*prev).size });
            if prev_end == blk_addr {
                unsafe {
                    (*prev).size = (*prev)
                        .size
                        .saturating_add(HEADER_SIZE)
                        .saturating_add((*blk).size);
                    (*prev).next = (*blk).next;
                }
            }
        }
    }
}

const fn align_up_8(n: usize) -> Option<usize> {
    match n.checked_add(HEADER_ALIGN - 1) {
        Some(v) => Some(v & !(HEADER_ALIGN - 1)),
        None => None,
    }
}

#[cfg(target_arch = "wasm32")]
pub use wasm_global::heap_in_use;

#[cfg(target_arch = "wasm32")]
mod wasm_global {
    use core::alloc::{GlobalAlloc, Layout};
    use core::cell::UnsafeCell;
    use core::ptr;

    use super::{FreelistCore, MAX_WASM_PAGES, WASM_PAGE_BYTES};

    struct WasmAlloc(UnsafeCell<FreelistCore>);

    // SAFETY: `wasm32-unknown-unknown` without atomics executes single-threaded.
    unsafe impl Sync for WasmAlloc {}

    #[global_allocator]
    static ALLOCATOR: WasmAlloc = WasmAlloc(UnsafeCell::new(FreelistCore::new()));

    /// Bytes currently allocated on the WASM heap.
    pub fn heap_in_use() -> usize {
        // SAFETY: single-threaded WASM; called outside any allocator call.
        unsafe { (*ALLOCATOR.0.get()).in_use() }
    }

    unsafe impl GlobalAlloc for WasmAlloc {
        unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
            // SAFETY: single-threaded WASM execution, no re-entrant allocation.
            let core = unsafe { &mut *self.0.get() };
            unsafe {
                core.alloc_with(layout, |min_bytes| {
                    let pages = min_bytes.div_ceil(WASM_PAGE_BYTES);
                    let cur_pages = core::arch::wasm32::memory_size(0);
                    if cur_pages
                        .checked_add(pages)
                        .is_none_or(|p| p > MAX_WASM_PAGES)
                    {
                        return None;
                    }
                    let prev_pages = core::arch::wasm32::memory_grow(0, pages);
                    if prev_pages == 0 || prev_pages == usize::MAX {
                        return None;
                    }
                    let base = prev_pages.checked_mul(WASM_PAGE_BYTES)?;
                    let bytes = pages.checked_mul(WASM_PAGE_BYTES)?;
                    Some((ptr::with_exposed_provenance_mut(base), bytes))
                })
            }
        }

        unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
            let core = unsafe { &mut *self.0.get() };
            unsafe {
                core.dealloc(ptr, layout);
            }
        }
    }

    #[panic_handler]
    fn wasm_panic(_info: &core::panic::PanicInfo<'_>) -> ! {
        core::arch::wasm32::unreachable()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;
    use alloc::vec::Vec;

    #[test]
    fn freelist_alloc_coalesce_and_cap_enforcement() {
        let mut backing: Vec<u64> = vec![0u64; 8192]; // 64 KiB, 8-byte aligned
        let backing_ptr = backing.as_mut_ptr().cast::<u8>();
        let backing_bytes = backing.len() * 8;
        let mut grown = false;

        let mut fl = FreelistCore::new();
        let mut ptrs = Vec::new();
        for sz in [8usize, 16, 24, 64, 128, 256, 512, 1024, 13, 7, 1] {
            let layout = Layout::from_size_align(sz, 8).unwrap();
            let p = unsafe {
                fl.alloc_with(layout, |need| {
                    if grown || need > backing_bytes {
                        None
                    } else {
                        grown = true;
                        Some((backing_ptr, backing_bytes))
                    }
                })
            };
            assert!(!p.is_null());
            unsafe {
                ptr::write_bytes(p, 0xA5, sz);
            }
            ptrs.push((p, layout));
        }

        let expected_in_use: usize = ptrs
            .iter()
            .map(|(_, l)| HEADER_SIZE + align_up_8(l.size()).unwrap())
            .sum();
        assert_eq!(fl.in_use(), expected_in_use);

        // Free in alternating order to exercise both forward and backward coalescing
        for idx in (0..ptrs.len()).step_by(2) {
            let (p, l) = ptrs[idx];
            unsafe {
                fl.dealloc(p, l);
            }
        }
        for idx in (1..ptrs.len()).step_by(2) {
            let (p, l) = ptrs[idx];
            unsafe {
                fl.dealloc(p, l);
            }
        }

        assert_eq!(fl.in_use(), 0);

        // Everything must have coalesced back into a single free block covering the full region
        let head = fl.free_head;
        assert!(!head.is_null());
        unsafe {
            assert!((*head).next.is_null());
            assert_eq!((*head).size, backing_bytes - HEADER_SIZE);
        }

        // Alignment > 8 and size > MAX_HEAP_BYTES fail closed with null
        let big_align = Layout::from_size_align(16, 16).unwrap();
        assert!(unsafe { fl.alloc_with(big_align, |_| None) }.is_null());
        let huge = Layout::from_size_align(MAX_HEAP_BYTES + 8, 8).unwrap();
        assert!(unsafe { fl.alloc_with(huge, |_| None) }.is_null());
    }
}
