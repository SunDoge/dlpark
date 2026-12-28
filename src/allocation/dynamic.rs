//! Managed tensor allocation with caller-defined trailing storage.

use super::{Error, allocate, empty_tensor};
use crate::{Managed, ManagedTensorBase, OpaqueContext};
use std::{alloc::Layout, mem::ManuallyDrop, ptr::NonNull};

pub use super::Initialized;

/// A managed tensor and an uninitialized region described by the caller.
pub struct Allocation<M> {
    managed: NonNull<M>,
    extra: NonNull<u8>,
    layout: Layout,
}

impl<M: ManagedTensorBase> Allocation<M> {
    /// Allocates the descriptor and a region matching `extra` in a single block.
    /// Use `Layout::new::<()>()` when no trailing storage is needed.
    ///
    /// # Errors
    /// Returns [`Error::LayoutOverflow`] if the combined layout is too large.
    #[inline]
    pub fn allocate(extra: Layout) -> Result<Self, Error> {
        // Borrowed metadata need only the descriptor. Its layout
        // is known to the deleter, so there is no private size word to store.
        let descriptor = Layout::new::<M>();
        if extra.size() == 0 && extra.align() <= descriptor.align() {
            let managed = allocate::<M>(descriptor);
            return Ok(Self {
                managed,
                extra: managed.cast(),
                layout: descriptor,
            });
        }
        Self::with_header(extra)
    }

    #[inline]
    pub(crate) fn with_header(extra: Layout) -> Result<Self, Error> {
        let (prefix, header) = header_layout::<M>()?;
        let overaligned = extra.align() > prefix.align();
        let prefix = if overaligned {
            prefix
                .extend(Layout::new::<usize>())
                .map_err(|_| Error::LayoutOverflow)?
                .0
        } else {
            prefix
        };
        let (layout, offset) = prefix.extend(extra).map_err(|_| Error::LayoutOverflow)?;
        let managed = allocate::<M>(layout);
        let base = managed.as_ptr().cast::<u8>();
        // SAFETY: extend reserves an aligned size word and, only for over-aligned
        // storage, a second word for the alignment. Both precede the user region.
        unsafe {
            let words = base.add(header).cast::<usize>();
            words.write(layout.size());
            if overaligned {
                words.add(1).write(layout.align());
            }
            Ok(Self {
                managed,
                extra: NonNull::new_unchecked(base.add(offset)),
                layout,
            })
        }
    }

    /// Base address of the uninitialized extra region, aligned as requested.
    /// Offsets from `Layout::extend` are relative to this pointer. For a zero-size
    /// region it must not be dereferenced. The region lives until the allocation
    /// or its managed tensor is released. Values here are never dropped automatically.
    pub fn extra_ptr(&self) -> *mut u8 {
        self.extra.as_ptr()
    }

    /// Installs the owning context and deleter. The descriptor starts as a scalar
    /// with null shape and strides. Set its fields before finishing.
    #[inline]
    pub fn initialize<C: OpaqueContext>(self, ctx: C) -> Initialized<M> {
        let (prefix, _) = header_layout::<M>().expect("layout checked at allocation");
        let deleter = if self.layout == Layout::new::<M>() {
            drop_descriptor::<C, M>
        } else if self.layout.align() > prefix.align() {
            drop_allocation::<C, M, true>
        } else {
            drop_allocation::<C, M, false>
        };
        let descriptor = M::from_parts(empty_tensor(0), ctx.into_raw(), Some(deleter));
        let this = ManuallyDrop::new(self);
        // SAFETY: the block begins with aligned space for M. Ownership passes
        // exactly once to Managed and the deleter selected for this header.
        unsafe {
            this.managed.as_ptr().write(descriptor);
            Initialized {
                managed: Managed::from_raw_unchecked(this.managed.as_ptr()),
            }
        }
    }
}

impl<M> Drop for Allocation<M> {
    fn drop(&mut self) {
        // SAFETY: before initialization this handle uniquely owns the block.
        unsafe { std::alloc::dealloc(self.managed.as_ptr().cast(), self.layout) };
    }
}

fn header_layout<M>() -> Result<(Layout, usize), Error> {
    Layout::new::<M>()
        .extend(Layout::new::<usize>())
        .map_err(|_| Error::LayoutOverflow)
}

unsafe extern "C" fn drop_descriptor<C: OpaqueContext, M: ManagedTensorBase>(managed: *mut M) {
    if managed.is_null() {
        return;
    }
    // SAFETY: only a descriptor allocated without trailing storage uses this deleter.
    unsafe {
        C::drop_raw((*managed).manager_ctx());
        std::ptr::drop_in_place(managed);
        std::alloc::dealloc(managed.cast(), Layout::new::<M>());
    }
}

unsafe extern "C" fn drop_allocation<C, M, const OVERALIGNED: bool>(managed: *mut M)
where
    C: OpaqueContext,
    M: ManagedTensorBase,
{
    if managed.is_null() {
        return;
    }
    let (prefix, offset) = header_layout::<M>().expect("layout checked at allocation");
    // SAFETY: initialize selects the deleter matching the private header.
    // Its size and alignment survive mutations to the public descriptor.
    unsafe {
        let words = managed.cast::<u8>().add(offset).cast::<usize>();
        let align = if OVERALIGNED {
            words.add(1).read()
        } else {
            prefix.align()
        };
        let layout = Layout::from_size_align(words.read(), align).expect("valid allocation layout");
        C::drop_raw((*managed).manager_ctx());
        std::ptr::drop_in_place(managed);
        std::alloc::dealloc(managed.cast(), layout);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{DlpackFlags, ffi::DLManagedTensorVersioned};
    use crate::{ManagedTensorBase, ffi::DLManagedTensor};
    use std::sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    };

    struct DropCounter(Arc<AtomicUsize>);

    impl Drop for DropCounter {
        fn drop(&mut self) {
            self.0.fetch_add(1, Ordering::Relaxed);
        }
    }

    #[test]
    fn empty_storage_uses_only_the_descriptor() {
        let allocation = Allocation::<DLManagedTensor>::allocate(Layout::new::<()>()).unwrap();
        assert_eq!(allocation.layout, Layout::new::<DLManagedTensor>());
        drop(allocation.initialize(Box::new(())));
    }

    #[test]
    fn custom_storage_preserves_alignment_and_contents() {
        for size in [0, 13] {
            for align in [1, 8, 64, 4096] {
                let layout = Layout::from_size_align(size, align).unwrap();
                let allocation = Allocation::<DLManagedTensor>::allocate(layout).unwrap();
                let ptr = allocation.extra_ptr();
                assert_eq!(ptr.addr() % align, 0);
                // SAFETY: the requested byte range is live across initialization.
                unsafe { ptr.write_bytes(42, size) };
                let initialized = allocation.initialize(Box::new(()));
                assert_eq!(
                    unsafe { std::slice::from_raw_parts(ptr, size) },
                    vec![42; size]
                );
                drop(initialized);
            }
        }
    }

    #[test]
    fn rejects_combined_layout_overflow() {
        let layout = Layout::from_size_align(isize::MAX as usize, 1).unwrap();
        assert!(matches!(
            Allocation::<DLManagedTensor>::allocate(layout),
            Err(Error::LayoutOverflow)
        ));
    }

    #[test]
    fn initialization_paths_release_ownership() {
        drop(Allocation::<DLManagedTensor>::allocate(Layout::new::<()>()).unwrap());

        let drops = Arc::new(AtomicUsize::new(0));
        let context = Box::new(DropCounter(Arc::clone(&drops)));
        let allocation = Allocation::<DLManagedTensor>::allocate(Layout::new::<()>()).unwrap();
        drop(allocation.initialize(context));
        assert_eq!(drops.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn deleter_ignores_public_ndim() {
        for layout in [
            Layout::new::<()>(),
            Layout::new::<i64>(),
            Layout::from_size_align(13, 64).unwrap(),
        ] {
            let allocation = Allocation::<DLManagedTensor>::allocate(layout).unwrap();
            let initialized = allocation.initialize(Box::new(()));
            let tensor = unsafe { initialized.finish() };
            unsafe { (*tensor.as_ptr()).tensor_mut().ndim = i32::MAX };
            drop(tensor);
        }
    }

    #[test]
    fn versioned_flags_are_configurable() {
        let allocation =
            Allocation::<DLManagedTensorVersioned>::allocate(Layout::new::<()>()).unwrap();
        let mut initialized = allocation.initialize(Box::new(()));
        initialized.set_flags(DlpackFlags::READ_ONLY).unwrap();
        assert_eq!(
            unsafe { initialized.finish() }.flags(),
            DlpackFlags::READ_ONLY
        );
    }

    #[test]
    fn versioned_version_is_configurable() {
        let allocation =
            Allocation::<DLManagedTensorVersioned>::allocate(Layout::new::<()>()).unwrap();
        let mut initialized = allocation.initialize(Box::new(()));
        let version = crate::ffi::DLPackVersion { major: 1, minor: 2 };

        initialized.set_version(version).unwrap();

        assert_eq!(initialized.version().major, 1);
        assert_eq!(initialized.version().minor, 2);
        let actual = unsafe { initialized.finish() }.version();
        assert_eq!(actual.major, version.major);
        assert_eq!(actual.minor, version.minor);
    }

    #[test]
    fn versioned_version_rejects_incompatible_major() {
        let allocation =
            Allocation::<DLManagedTensorVersioned>::allocate(Layout::new::<()>()).unwrap();
        let mut initialized = allocation.initialize(Box::new(()));
        let version = crate::ffi::DLPackVersion {
            major: crate::ffi::DLPACK_MAJOR_VERSION + 1,
            minor: 0,
        };

        let error = match initialized.set_version(version) {
            Ok(_) => panic!("incompatible major version must be rejected"),
            Err(error) => error,
        };

        assert_eq!(error.actual, version.major);
    }
}
