//! Allocate a managed tensor and caller-defined storage in one block.
//!
//! Pass a [`std::alloc::Layout`] describing only the extra region. Use
//! [`Allocation::extra_ptr`] as the base for its field offsets. For ordinary
//! shape and stride arrays, [`crate::metadata`] handles these steps for you.
//!
//! ```
//! use dlpark::{allocation::Allocation, ffi::{DLDataType, DLDevice, DLManagedTensorVersioned}};
//! use std::alloc::Layout;
//!
//! let array = Layout::array::<i64>(2)?;
//! let (layout, offset) = array.extend(array)?;
//! let allocation = Allocation::<DLManagedTensorVersioned>::allocate(layout)?;
//! let shape = allocation.extra_ptr().cast::<i64>();
//! let strides = allocation.extra_ptr().wrapping_add(offset).cast::<i64>();
//! // SAFETY: the layout reserves two aligned, disjoint pairs of i64 values.
//! unsafe {
//!     shape.cast::<[i64; 2]>().write([2, 3]);
//!     strides.cast::<[i64; 2]>().write([3, 1]);
//! }
//! let mut data = vec![0_f32; 6];
//! let ptr = data.as_mut_ptr().cast();
//! let mut initialized = allocation.initialize(Box::new(data));
//! let tensor = initialized.tensor_mut();
//! tensor.ndim = 2;
//! tensor.shape = shape;
//! tensor.strides = strides;
//! initialized.set_data(ptr).set_device(DLDevice::CPU).set_dtype(DLDataType::F32);
//! // SAFETY: the context owns all six elements and the inline arrays live with the tensor.
//! let tensor = unsafe { initialized.finish() };
//! assert_eq!(tensor.validate()?.shape(), &[2, 3]);
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```

use snafu::Snafu;
use std::{alloc::Layout, ptr::NonNull};

pub mod dynamic;
pub use dynamic::Allocation;

#[cfg(test)]
pub(crate) mod fixed;

/// Errors raised while allocating a managed tensor.
#[derive(Debug, Snafu)]
#[non_exhaustive]
pub enum Error {
    /// The managed tensor allocation layout overflows `usize`.
    #[snafu(display("managed tensor allocation layout overflows usize"))]
    LayoutOverflow,
}

/// An initialized managed tensor paired with allocation-specific metadata.
pub struct Initialized<M: crate::ManagedTensorBase> {
    pub(super) managed: crate::Managed<M>,
}

impl<M: crate::ManagedTensorBase> Initialized<M> {
    /// Returns the embedded descriptor for low-level initialization.
    pub fn tensor_mut(&mut self) -> &mut crate::ffi::DLTensor {
        unsafe { (&mut *self.managed.as_ptr()).tensor_mut() }
    }

    /// Sets the base data pointer stored in `DLTensor`.
    ///
    /// The pointer is not dereferenced during initialization. The caller must
    /// satisfy its validity and lifetime requirements before calling
    /// [`Self::finish`].
    pub fn set_data(&mut self, data: *mut std::ffi::c_void) -> &mut Self {
        self.tensor_mut().data = data;
        self
    }

    /// Sets the DLPack device descriptor.
    pub fn set_device(&mut self, device: crate::ffi::DLDevice) -> &mut Self {
        self.tensor_mut().device = device;
        self
    }

    /// Sets the DLPack element type descriptor.
    pub fn set_dtype(&mut self, dtype: crate::ffi::DLDataType) -> &mut Self {
        self.tensor_mut().dtype = dtype;
        self
    }

    /// Sets the byte offset from the base data pointer.
    pub fn set_byte_offset(&mut self, byte_offset: u64) -> &mut Self {
        self.tensor_mut().byte_offset = byte_offset;
        self
    }

    /// Sets flags unless doing so would newly assert `IS_COPIED`.
    pub fn set_flags(
        &mut self,
        flags: crate::DlpackFlags,
    ) -> Result<&mut Self, crate::tensor::Error> {
        if flags.newly_asserts_is_copied(self.managed.flags()) {
            return Err(crate::tensor::Error::CannotAssertIsCopied);
        }
        unsafe { (&mut *self.managed.as_ptr()).set_flags_unchecked(flags) };
        Ok(self)
    }

    /// Sets flags verbatim, including `IS_COPIED`.
    ///
    /// # Safety
    ///
    /// The caller must preserve every guarantee represented by `flags`.
    /// In particular, `IS_COPIED` requires a producer-created allocation
    /// solely owned by the consumer, clearing `READ_ONLY` requires writable
    /// storage, and `IS_SUBBYTE_TYPE_PADDED` must match the element layout.
    pub unsafe fn set_flags_unchecked(&mut self, flags: crate::DlpackFlags) -> &mut Self {
        unsafe { (&mut *self.managed.as_ptr()).set_flags_unchecked(flags) };
        self
    }

    /// Finishes initialization and returns a locally produced tensor.
    ///
    /// # Safety
    ///
    /// The completed descriptor must satisfy the DLPack contract. Its data and
    /// metadata pointers must remain valid until the tensor is dropped, and
    /// its flags must accurately describe aliasing and mutability. Locally
    /// produced non-scalar tensors must provide explicit strides; the safe
    /// metadata builders establish this invariant.
    pub unsafe fn finish(self) -> crate::Managed<M> {
        self.managed
    }
}

impl Initialized<crate::ffi::DLManagedTensorVersioned> {
    /// Returns the version declared by the initialized managed tensor.
    pub fn version(&self) -> crate::ffi::DLPackVersion {
        unsafe { (*self.managed.as_ptr()).version }
    }

    /// Sets a compatible version declared by the initialized managed tensor.
    pub fn set_version(
        &mut self,
        version: crate::ffi::DLPackVersion,
    ) -> Result<&mut Self, crate::IncompatibleVersionError> {
        version.ensure_compatible_with(crate::ffi::DLPackVersion::CURRENT)?;
        unsafe { (*self.managed.as_ptr()).version = version };
        Ok(self)
    }
}

fn allocate<M>(layout: Layout) -> NonNull<M> {
    let pointer = unsafe { std::alloc::alloc(layout) }.cast::<M>();
    NonNull::new(pointer).unwrap_or_else(|| std::alloc::handle_alloc_error(layout))
}

fn empty_tensor(ndim: i32) -> crate::ffi::DLTensor {
    crate::ffi::DLTensor::from_parts(std::ptr::null_mut(), std::ptr::null_mut(), ndim)
}
