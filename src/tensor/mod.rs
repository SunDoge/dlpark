//! Validation, layout inspection, and CPU data access for raw DLPack tensors.

use crate::ffi::{DLDataType, DLDeviceType, DLTensor};
use snafu::Snafu;

mod data;
mod layout;
mod reference;

pub use layout::{compact_strides, compact_strides_array, is_compact_strides};
pub use reference::{RawTensorMut, RawTensorRef, TensorMut, TensorRef, TensorView};

/// Errors raised while validating a raw DLPack tensor descriptor.
#[derive(Debug, Snafu)]
#[non_exhaustive]
pub enum Error {
    /// The shape pointer is null despite a positive `ndim`.
    #[snafu(display("shape pointer is null but ndim is {ndim}"))]
    NullShapePtr {
        /// The rank reported by the tensor.
        ndim: i32,
    },

    /// The rank (`ndim`) is negative.
    #[snafu(display("ndim is negative: {ndim}"))]
    NegativeNdim {
        /// The offending rank value.
        ndim: i32,
    },

    /// A shape dimension is negative.
    #[snafu(display("shape dimension {axis} is negative: {value}"))]
    NegativeDimension {
        /// The axis of the offending dimension.
        axis: usize,
        /// The offending dimension value.
        value: i64,
    },

    /// The total element count overflows `usize`.
    #[snafu(display("number of elements overflows usize"))]
    NumElementsOverflow,

    /// The total byte size overflows `usize`.
    #[snafu(display("number of bytes overflows usize"))]
    NumBytesOverflow,

    /// The dtype has a zero bit width.
    #[snafu(display("dtype bit width must be greater than zero"))]
    ZeroDtypeBits,

    /// The dtype has zero lanes.
    #[snafu(display("dtype lane count must be greater than zero"))]
    ZeroDtypeLanes,

    /// The shape and strides lengths disagree.
    #[snafu(display("shape length ({shape_len}) does not match strides length ({strides_len})"))]
    MismatchedStrides {
        /// The number of shape dimensions.
        shape_len: usize,
        /// The number of stride entries.
        strides_len: usize,
    },

    /// A locally exported non-scalar tensor omitted explicit strides.
    #[snafu(display(
        "a locally exported tensor must provide explicit strides when ndim is {ndim}"
    ))]
    MissingExportStrides {
        /// The tensor rank.
        ndim: i32,
    },

    /// A versioned descriptor omitted strides even though its declared
    /// protocol version requires them.
    #[snafu(display("DLPack {major}.{minor} requires explicit strides when ndim is {ndim}"))]
    MissingVersionedStrides {
        /// The tensor's declared major version.
        major: u32,
        /// The tensor's declared minor version.
        minor: u32,
        /// The tensor rank.
        ndim: i32,
    },

    /// The tensor is not compact row-major, which a contiguous Rust slice requires.
    #[snafu(display("a contiguous Rust slice requires compact row-major strides"))]
    NonCompactStrides,

    /// The tensor is not on CPU, so its data cannot be exposed as a host slice.
    #[snafu(display("tensor must be on CPU to expose a Rust slice, got {device_type:?}"))]
    NotCpu {
        /// The device type reported by the tensor.
        device_type: DLDeviceType,
    },

    /// The tensor's dtype does not match the requested Rust element type.
    #[snafu(display("dtype mismatch: expected {expected:?}, got {actual:?}"))]
    DtypeMismatch {
        /// The dtype expected by the caller.
        expected: DLDataType,
        /// The dtype carried by the tensor.
        actual: DLDataType,
    },

    /// The tensor is marked `READ_ONLY`.
    #[snafu(display("tensor is read-only"))]
    ReadOnly,

    /// Asserting `IS_COPIED` would newly claim exclusivity the library cannot verify.
    #[snafu(display(
        "cannot safely assert IS_COPIED; use the unchecked flag setter after producing a copy"
    ))]
    CannotAssertIsCopied,

    /// The data pointer is null for a non-empty tensor.
    #[snafu(display("tensor data pointer is null for a non-empty tensor"))]
    NullData,

    /// The byte offset does not fit in `usize`.
    #[snafu(display("byte_offset {byte_offset} does not fit in usize"))]
    ByteOffsetOverflow {
        /// The offending byte offset.
        byte_offset: u64,
    },

    /// The data pointer plus byte offset overflows the address space.
    #[snafu(display("data pointer plus byte_offset overflows address space"))]
    DataPointerOverflow,

    /// The byte-offset-adjusted data pointer is not aligned for the element type.
    #[snafu(display("data pointer {ptr:#x} is not aligned to {align} bytes"))]
    MisalignedData {
        /// The misaligned pointer address.
        ptr: usize,
        /// The required alignment in bytes.
        align: usize,
    },
}

impl DLTensor {
    pub(crate) fn from_parts(shape: *mut i64, strides: *mut i64, ndim: i32) -> Self {
        Self {
            ndim,
            shape,
            strides,
            ..Default::default()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::DlpackElement;
    use crate::ffi::{DLDataTypeCode, DLDevice};
    use std::borrow::Cow;

    #[test]
    fn strides_or_compact_borrows_explicit_strides() {
        let shape = [2i64, 3];
        let strides = [10i64, 2];
        let tensor = DLTensor {
            ndim: 2,
            shape: shape.as_ptr() as *mut i64,
            strides: strides.as_ptr() as *mut i64,
            ..DLTensor::default()
        };

        let actual = unsafe { tensor.strides_or_compact() }.unwrap();

        assert!(matches!(actual, Cow::Borrowed(_)));
        assert_eq!(&*actual, &[10, 2]);
    }

    #[test]
    fn strides_or_compact_computes_implicit_compact_strides() {
        let shape = [2i64, 3, 4];
        let tensor = DLTensor {
            ndim: 3,
            shape: shape.as_ptr() as *mut i64,
            strides: std::ptr::null_mut(),
            ..DLTensor::default()
        };

        let actual = unsafe { tensor.strides_or_compact() }.unwrap();

        assert!(matches!(actual, Cow::Owned(_)));
        assert_eq!(&*actual, &[12, 4, 1]);
    }

    #[test]
    fn strides_or_compact_keeps_scalar_strides_empty() {
        let tensor = DLTensor::default();

        let actual = unsafe { tensor.strides_or_compact() }.unwrap();

        assert!(matches!(actual, Cow::Borrowed(_)));
        assert!(actual.is_empty());
    }

    #[test]
    fn cpu_slice_accepts_a_noncanonical_singleton_stride() {
        let data = [1i32, 2, 3];
        let shape = [3i64, 1];
        let strides = [1i64, 3];
        let tensor = DLTensor {
            data: data.as_ptr().cast_mut().cast(),
            device: DLDevice::CPU,
            ndim: 2,
            dtype: i32::DTYPE,
            shape: shape.as_ptr().cast_mut(),
            strides: strides.as_ptr().cast_mut(),
            ..DLTensor::default()
        };

        // SAFETY: the descriptor borrows live arrays and addresses exactly data.
        assert_eq!(unsafe { tensor.cpu_slice::<i32>() }.unwrap(), &data);
        assert!(!is_compact_strides(&shape, Some(&[2, 3])).unwrap());
    }

    #[test]
    fn cpu_slice_rejects_non_compact_strides_but_pointer_is_available() {
        let data = [1i32, 2, 3, 4];
        let shape = [2i64, 2];
        let strides = [1i64, 2];
        let tensor = DLTensor {
            data: data.as_ptr().cast_mut().cast(),
            device: DLDevice::CPU,
            ndim: 2,
            dtype: i32::DTYPE,
            shape: shape.as_ptr().cast_mut(),
            strides: strides.as_ptr().cast_mut(),
            ..DLTensor::default()
        };

        assert!(matches!(
            unsafe { tensor.cpu_slice::<i32>() },
            Err(Error::NonCompactStrides)
        ));
        assert!(matches!(
            unsafe { tensor.cpu_bytes() },
            Err(Error::NonCompactStrides)
        ));
        assert_eq!(
            unsafe { tensor.offset_data_ptr::<i32>() }.unwrap(),
            data.as_ptr()
        );
    }

    #[test]
    fn cpu_bytes_supports_packed_sub_byte_dtype() {
        let data = [0x21u8, 0x03];
        let shape = [3i64];
        let strides = [1i64];
        let tensor = DLTensor {
            data: data.as_ptr().cast_mut().cast(),
            device: DLDevice::CPU,
            ndim: 1,
            dtype: DLDataType {
                code: DLDataTypeCode::FLOAT4_E2M1FN,
                bits: 4,
                lanes: 1,
            },
            shape: shape.as_ptr().cast_mut(),
            strides: strides.as_ptr().cast_mut(),
            ..DLTensor::default()
        };

        assert_eq!(unsafe { tensor.cpu_bytes() }.unwrap(), &data);
    }

    #[test]
    fn cpu_bytes_rejects_non_cpu_tensor() {
        let data = [1u8];
        let shape = [1i64];
        let strides = [1i64];
        let tensor = DLTensor {
            data: data.as_ptr().cast_mut().cast(),
            device: DLDevice::cuda(0),
            ndim: 1,
            dtype: u8::DTYPE,
            shape: shape.as_ptr().cast_mut(),
            strides: strides.as_ptr().cast_mut(),
            ..DLTensor::default()
        };

        assert!(matches!(
            unsafe { tensor.cpu_bytes() },
            Err(Error::NotCpu { .. })
        ));
    }

    #[test]
    fn offset_pointers_are_device_agnostic_and_apply_byte_offset() {
        let data = [10u8, 20, 30];
        let shape = [2i64];
        let strides = [1i64];
        let tensor = DLTensor {
            data: data.as_ptr().cast_mut().cast(),
            device: DLDevice {
                device_type: DLDeviceType::CUDA,
                device_id: 0,
            },
            ndim: 1,
            dtype: u8::DTYPE,
            shape: shape.as_ptr().cast_mut(),
            strides: strides.as_ptr().cast_mut(),
            byte_offset: 1,
        };

        assert_eq!(tensor.data_ptr(), data.as_ptr().cast());
        assert_eq!(unsafe { tensor.offset_data_ptr::<u8>() }.unwrap(), unsafe {
            data.as_ptr().add(1)
        });
        assert_eq!(unsafe { tensor.offset_bytes_ptr() }.unwrap(), unsafe {
            data.as_ptr().add(1)
        });
        assert!(matches!(
            unsafe { tensor.cpu_slice::<u8>() },
            Err(Error::NotCpu { .. })
        ));
    }

    #[test]
    fn empty_tensor_is_compact_regardless_of_strides() {
        let shape = [2i64, 0];

        for strides in [[0i64, 1], [1, 1], [i64::MAX, -1]] {
            assert!(is_compact_strides(&shape, Some(&strides)).unwrap());
        }
    }

    #[test]
    fn empty_tensor_still_validates_metadata() {
        assert!(matches!(
            is_compact_strides(&[2, 0], Some(&[1])),
            Err(Error::MismatchedStrides { .. })
        ));
        assert!(matches!(
            is_compact_strides(&[-1, 0], Some(&[1, 1])),
            Err(Error::NegativeDimension { .. })
        ));
    }
}
