use super::{Borrowed, Copied, Error, storage::write_dynamic};
use crate::{
    ManagedTensorBase, OpaqueContext,
    allocation::{self, dynamic},
};

/// Runtime-rank shape and strides metadata.
#[derive(Debug, Clone, Copy)]
pub struct Dynamic<Shape, Strides> {
    shape: Shape,
    strides: Strides,
}

/// Marker selecting automatically computed, explicitly stored compact strides.
#[derive(Debug, Clone, Copy)]
pub struct Compact;

impl<Shape> Dynamic<Copied<Shape>, Compact> {
    /// Creates runtime-rank metadata with explicit compact row-major strides
    /// computed from a copied `shape`.
    pub const fn compact(shape: Shape) -> Self {
        Self {
            shape: Copied(shape),
            strides: Compact,
        }
    }
}

impl<Shape, Strides> Dynamic<Copied<Shape>, Copied<Strides>> {
    /// Creates runtime-rank metadata by copying shape and strides into the
    /// managed-tensor allocation.
    pub const fn new(shape: Shape, strides: Strides) -> Self {
        Self {
            shape: Copied(shape),
            strides: Copied(strides),
        }
    }
}

impl<Shape, Strides> Dynamic<Shape, Strides> {
    /// Creates runtime-rank metadata with explicit shape and stride storage
    /// policies.
    pub const fn with_storage(shape: Shape, strides: Strides) -> Self {
        Self { shape, strides }
    }
}

impl<'a> Dynamic<Borrowed<&'a [i64]>, Borrowed<&'a [i64]>> {
    /// Creates runtime-rank metadata that borrows shape and strides.
    ///
    /// Calling `prepare_unchecked` remains unsafe because both slices must
    /// outlive the resulting managed tensor. Safe preparation is unavailable:
    ///
    /// ```compile_fail
    /// use dlpark::metadata::Dynamic;
    /// let shape = [2_i64, 3];
    /// let strides = [3_i64, 1];
    /// let _ = Dynamic::borrowed(&shape, &strides).initialize(Box::new(()));
    /// ```
    pub const fn borrowed(shape: &'a [i64], strides: &'a [i64]) -> Self {
        Self::with_storage(Borrowed(shape), Borrowed(strides))
    }
}

impl<'a> Dynamic<Borrowed<&'a [i64]>, Compact> {
    /// Creates compact runtime-rank metadata that borrows its shape.
    ///
    /// Calling `prepare_unchecked` remains unsafe because `shape` must outlive
    /// the resulting managed tensor. Compact strides are stored in the managed
    /// allocation.
    pub const fn borrowed_compact(shape: &'a [i64]) -> Self {
        Self::with_storage(Borrowed(shape), Compact)
    }
}

/// A dynamic allocation whose shape and strides values have been prepared.
pub struct PreparedDynamic<M: ManagedTensorBase> {
    allocation: dynamic::Allocation<M>,
    ndim: i32,
    shape: *mut i64,
    strides: *mut i64,
}

impl<M: ManagedTensorBase> PreparedDynamic<M> {
    /// Installs the owning context and metadata pointers into the allocation.
    pub fn initialize<C: OpaqueContext>(self, ctx: C) -> dynamic::Initialized<M> {
        let Self {
            allocation,
            ndim,
            shape,
            strides,
        } = self;
        let mut initialized = allocation.initialize(ctx);
        initialized.tensor_mut().ndim = ndim;
        initialized.tensor_mut().shape = shape;
        initialized.tensor_mut().strides = strides;
        initialized
    }
}

// Inline arrays are consecutive i64 elements. Borrowed parts consume no space.
fn allocate_metadata<M: ManagedTensorBase>(
    shape_len: usize,
    strides_len: usize,
) -> Result<allocation::Allocation<M>, Error> {
    let count = shape_len
        .checked_add(strides_len)
        .ok_or(allocation::Error::LayoutOverflow)?;
    let layout =
        std::alloc::Layout::array::<i64>(count).map_err(|_| allocation::Error::LayoutOverflow)?;
    Ok(allocation::Allocation::with_header(layout)?)
}

/// Input values used by runtime-rank metadata.
///
/// Storage selection and writing are handled internally; this trait only
/// exposes the source element type, slice, and whether its pointer is retained.
#[doc(hidden)]
pub trait DynamicPart {
    type Item: Copy + TryInto<i64> + 'static;

    fn values(&self) -> &[Self::Item];

    fn is_borrowed(&self) -> bool {
        false
    }
}

macro_rules! impl_copied_dynamic {
    ($($source:ty),+ $(,)?) => {$(
        impl<T> DynamicPart for Copied<$source>
        where
            T: Copy + TryInto<i64> + 'static,
        {
            type Item = T;

            fn values(&self) -> &[T] {
                &self.0
            }
        }
    )+};
}

impl_copied_dynamic!(Vec<T>, Box<[T]>, &[T]);

impl<T, const N: usize> DynamicPart for Copied<[T; N]>
where
    T: Copy + TryInto<i64> + 'static,
{
    type Item = T;

    fn values(&self) -> &[T] {
        &self.0
    }
}

impl<T, const N: usize> DynamicPart for Copied<&[T; N]>
where
    T: Copy + TryInto<i64> + 'static,
{
    type Item = T;

    fn values(&self) -> &[T] {
        self.0
    }
}

impl<const N: usize> DynamicPart for Borrowed<&[i64; N]> {
    type Item = i64;

    fn values(&self) -> &[i64] {
        self.0
    }

    fn is_borrowed(&self) -> bool {
        true
    }
}

impl DynamicPart for Borrowed<&[i64]> {
    type Item = i64;

    fn values(&self) -> &[i64] {
        self.0
    }

    fn is_borrowed(&self) -> bool {
        true
    }
}

impl<Shape, Strides> Dynamic<Shape, Strides>
where
    Shape: DynamicPart,
    Strides: DynamicPart,
{
    #[inline]
    fn prepare_inner<M>(self) -> Result<PreparedDynamic<M>, Error>
    where
        M: ManagedTensorBase,
    {
        let shape_len = self.shape.values().len();
        let strides_len = self.strides.values().len();
        if shape_len != strides_len {
            return Err(Error::MismatchedLength {
                shape_len,
                strides_len,
            });
        }
        let ndim = i32::try_from(shape_len).map_err(|source| Error::NdimOverflow {
            ndim: shape_len,
            source,
        })?;

        let inline_shape = if self.shape.is_borrowed() {
            0
        } else {
            shape_len
        };
        let inline_strides = if self.strides.is_borrowed() {
            0
        } else {
            strides_len
        };
        let allocation = if self.shape.is_borrowed() && self.strides.is_borrowed() {
            allocation::Allocation::<M>::allocate(std::alloc::Layout::new::<[i64; 0]>())?
        } else {
            allocate_metadata::<M>(inline_shape, inline_strides)?
        };
        let extra = allocation.extra_ptr().cast::<i64>();
        let strides_ptr = extra.wrapping_add(inline_shape);

        // Storage selection is a value, not another policy trait. The concrete
        // input implementations return constants, allowing optimized builds to
        // eliminate the unused path.
        let shape = unsafe { write_dynamic(self.shape.values(), extra, self.shape.is_borrowed()) }
            .map_err(|axis| Error::ShapeValueOverflow { axis })?;
        let strides = unsafe {
            write_dynamic(
                self.strides.values(),
                strides_ptr,
                self.strides.is_borrowed(),
            )
        }
        .map_err(|axis| Error::StrideValueOverflow { axis })?;

        Ok(PreparedDynamic {
            allocation,
            ndim,
            shape,
            strides,
        })
    }

    /// Prepares runtime metadata which may borrow caller-owned slices.
    ///
    /// # Safety
    ///
    /// Every value wrapped in [`Borrowed`] must remain alive and immutable
    /// until the resulting managed tensor is dropped.
    pub unsafe fn prepare_unchecked(
        self,
    ) -> Result<PreparedDynamic<crate::ffi::DLManagedTensorVersioned>, Error> {
        self.prepare_inner()
    }

    /// Prepares runtime metadata for an explicitly selected managed-tensor ABI.
    ///
    /// # Safety
    ///
    /// Every value wrapped in [`Borrowed`] must remain alive and immutable
    /// until the resulting managed tensor is dropped.
    pub unsafe fn prepare_unchecked_as<M>(self) -> Result<PreparedDynamic<M>, Error>
    where
        M: ManagedTensorBase,
    {
        self.prepare_inner()
    }
}

impl<Shape> Dynamic<Shape, Compact>
where
    Shape: DynamicPart,
{
    fn prepare_compact_inner<M>(self) -> Result<PreparedDynamic<M>, Error>
    where
        M: ManagedTensorBase,
    {
        let shape_len = self.shape.values().len();
        let ndim = i32::try_from(shape_len).map_err(|source| Error::NdimOverflow {
            ndim: shape_len,
            source,
        })?;
        let inline_shape = if self.shape.is_borrowed() {
            0
        } else {
            shape_len
        };
        let inline_strides = shape_len;
        let allocation = allocate_metadata::<M>(inline_shape, inline_strides)?;
        let extra = allocation.extra_ptr().cast::<i64>();
        let strides_ptr = extra.wrapping_add(inline_shape);
        let shape = unsafe { write_dynamic(self.shape.values(), extra, self.shape.is_borrowed()) }
            .map_err(|axis| Error::ShapeValueOverflow { axis })?;
        let strides = strides_ptr;

        let shape_values = unsafe { std::slice::from_raw_parts(shape, shape_len) };
        let mut stride = 1_i64;
        for axis in (0..shape_len).rev() {
            let dimension = shape_values[axis];
            if dimension < 0 {
                return Err(Error::NegativeShapeValue {
                    axis,
                    value: dimension,
                });
            }
            unsafe { strides.add(axis).write(stride) };
            stride = stride
                .checked_mul(dimension)
                .ok_or(Error::CompactStrideOverflow)?;
        }

        Ok(PreparedDynamic {
            allocation,
            ndim,
            shape,
            strides: if shape_len == 0 {
                std::ptr::null_mut()
            } else {
                strides
            },
        })
    }

    /// Prepares compact metadata which may borrow caller-owned shape values.
    ///
    /// # Safety
    ///
    /// A shape wrapped in [`Borrowed`] must remain alive and immutable until
    /// the resulting managed tensor is dropped.
    pub unsafe fn prepare_unchecked(
        self,
    ) -> Result<PreparedDynamic<crate::ffi::DLManagedTensorVersioned>, Error> {
        self.prepare_compact_inner()
    }

    /// Prepares compact metadata for an explicitly selected managed-tensor ABI.
    ///
    /// # Safety
    ///
    /// A shape wrapped in [`Borrowed`] must remain alive and immutable until
    /// the resulting managed tensor is dropped.
    pub unsafe fn prepare_unchecked_as<M>(self) -> Result<PreparedDynamic<M>, Error>
    where
        M: ManagedTensorBase,
    {
        self.prepare_compact_inner()
    }
}

impl<Shape> Dynamic<Copied<Shape>, Compact>
where
    Copied<Shape>: DynamicPart,
{
    /// Allocates copied shape and compact-stride metadata and immediately
    /// installs its owning context.
    ///
    /// This is a convenience form of `self.prepare()?.initialize(ctx)`;
    /// it performs the same single managed-tensor allocation.
    #[inline]
    pub fn initialize(
        self,
        ctx: impl OpaqueContext,
    ) -> Result<dynamic::Initialized<crate::ffi::DLManagedTensorVersioned>, Error> {
        Ok(self.prepare()?.initialize(ctx))
    }

    /// Allocates copied shape and compact-stride metadata for an explicitly
    /// selected ABI and immediately installs its owning context.
    #[inline]
    pub fn initialize_as<M>(self, ctx: impl OpaqueContext) -> Result<dynamic::Initialized<M>, Error>
    where
        M: ManagedTensorBase,
    {
        Ok(self.prepare_as::<M>()?.initialize(ctx))
    }

    /// Allocates versioned owned shape storage and computes explicit compact
    /// strides.
    pub fn prepare(self) -> Result<PreparedDynamic<crate::ffi::DLManagedTensorVersioned>, Error> {
        self.prepare_compact_inner()
    }

    /// Allocates owned shape storage and compact strides for an explicitly
    /// selected managed-tensor ABI.
    pub fn prepare_as<M>(self) -> Result<PreparedDynamic<M>, Error>
    where
        M: ManagedTensorBase,
    {
        self.prepare_compact_inner()
    }
}

impl<Shape, Strides> Dynamic<Copied<Shape>, Copied<Strides>>
where
    Copied<Shape>: DynamicPart,
    Copied<Strides>: DynamicPart,
{
    /// Allocates copied shape and stride metadata and immediately installs its
    /// owning context.
    ///
    /// This is a convenience form of `self.prepare()?.initialize(ctx)`;
    /// it performs the same single managed-tensor allocation.
    #[inline]
    pub fn initialize(
        self,
        ctx: impl OpaqueContext,
    ) -> Result<dynamic::Initialized<crate::ffi::DLManagedTensorVersioned>, Error> {
        Ok(self.prepare()?.initialize(ctx))
    }

    /// Allocates copied shape and stride metadata for an explicitly selected
    /// ABI and immediately installs its owning context.
    #[inline]
    pub fn initialize_as<M>(self, ctx: impl OpaqueContext) -> Result<dynamic::Initialized<M>, Error>
    where
        M: ManagedTensorBase,
    {
        Ok(self.prepare_as::<M>()?.initialize(ctx))
    }

    /// Validates runtime rank, allocates versioned copied storage, and writes
    /// shape and strides into it.
    pub fn prepare(self) -> Result<PreparedDynamic<crate::ffi::DLManagedTensorVersioned>, Error> {
        self.prepare_inner()
    }

    /// Validates runtime rank and allocates copied storage for an explicitly
    /// selected managed-tensor ABI.
    pub fn prepare_as<M>(self) -> Result<PreparedDynamic<M>, Error>
    where
        M: ManagedTensorBase,
    {
        self.prepare_inner()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ffi::DLManagedTensor;

    #[test]
    fn copied_shape_and_borrowed_strides_keep_independent_storage() {
        fn check<M: ManagedTensorBase>() {
            let shape = [2_i64, 3];
            let strides = [3_i64, 1];
            let prepared = unsafe {
                Dynamic::with_storage(Copied(shape.as_slice()), Borrowed(strides.as_slice()))
                    .prepare_unchecked_as::<M>()
                    .unwrap()
            };
            let mut initialized = prepared.initialize(Box::new(()));
            let mut data = [0_u8; 6];
            initialized
                .set_dtype(crate::ffi::DLDataType::U8)
                .set_device(crate::ffi::DLDevice::CPU)
                .set_data(data.as_mut_ptr().cast());
            let tensor = unsafe { initialized.finish() };
            let view = tensor.validate().unwrap();
            assert_eq!(view.shape(), &shape);
            assert_ne!(view.shape().as_ptr(), shape.as_ptr());
            assert_eq!(view.strides().unwrap().as_ptr(), strides.as_ptr());
            drop(tensor);
        }
        check::<DLManagedTensor>();
        check::<crate::ffi::DLManagedTensorVersioned>();
    }

    #[test]
    fn arrays_and_array_references_infer_element_types() {
        let shape = [2_u32, 3];
        let strides = [3_isize, 1];
        let copied = Dynamic::new(shape, strides)
            .initialize(Box::new(()))
            .unwrap();
        let referenced = Dynamic::new(&shape, &strides)
            .initialize(Box::new(()))
            .unwrap();
        let compact = Dynamic::compact(&shape).initialize(Box::new(())).unwrap();
        for mut initialized in [copied, referenced, compact] {
            let tensor = initialized.tensor_mut();
            // SAFETY: all three constructors copied both arrays into the live allocation.
            unsafe {
                assert_eq!(std::slice::from_raw_parts(tensor.shape, 2), &[2, 3]);
                assert_eq!(std::slice::from_raw_parts(tensor.strides, 2), &[3, 1]);
            }
        }
    }

    #[test]
    fn copied_i64_input_is_not_implicitly_borrowed() {
        let mut shape = [2_i64, 3];
        let strides = [3_i64, 1];
        let mut initialized = Dynamic::new(&shape, &strides)
            .initialize(Box::new(()))
            .unwrap();
        initialized.set_dtype(crate::ffi::DLDataType::U8);
        shape[0] = 9;
        let tensor = unsafe { initialized.finish() };
        let view = tensor.validate().unwrap();
        assert_eq!(view.shape(), &[2, 3]);
        assert_ne!(view.shape().as_ptr(), shape.as_ptr());
    }

    #[test]
    fn copied_integer_overflow_reports_the_correct_part_and_axis() {
        assert!(matches!(
            Dynamic::new([2_u64, u64::MAX], [1_i64, 1]).prepare(),
            Err(Error::ShapeValueOverflow { axis: 1 })
        ));
        assert!(matches!(
            Dynamic::new([2_i64, 3], [1_u64, u64::MAX]).prepare(),
            Err(Error::StrideValueOverflow { axis: 1 })
        ));
    }

    #[test]
    fn mixed_storage_uses_only_copied_extra() {
        let shape = [2_i64, 3];
        let prepared = unsafe {
            Dynamic::with_storage(Borrowed(shape.as_slice()), Copied(vec![3_i16, 1]))
                .prepare_unchecked_as::<DLManagedTensor>()
                .unwrap()
        };
        let copied_strides = prepared.allocation.extra_ptr().cast::<i64>();
        let mut initialized = prepared.initialize(Box::new(()));
        initialized.set_dtype(crate::ffi::DLDataType::U8);
        let tensor = unsafe { initialized.finish() };

        assert_eq!(tensor.validate().unwrap().shape().as_ptr(), shape.as_ptr());
        assert_eq!(tensor.validate().unwrap().strides().unwrap(), &[3, 1]);
        assert_eq!(
            tensor.validate().unwrap().strides().unwrap().as_ptr(),
            copied_strides
        );
    }

    #[test]
    fn borrowed_constructor_selects_borrowed_storage() {
        let shape = [2_i64, 3];
        let strides = [3_i64, 1];
        let prepared = unsafe {
            Dynamic::borrowed(&shape, &strides)
                .prepare_unchecked_as::<DLManagedTensor>()
                .unwrap()
        };
        let mut initialized = prepared.initialize(Box::new(()));

        initialized.set_dtype(crate::ffi::DLDataType::U8);
        let tensor = unsafe { initialized.finish() };

        assert_eq!(tensor.validate().unwrap().shape().as_ptr(), shape.as_ptr());
        assert_eq!(
            tensor.validate().unwrap().strides().unwrap().as_ptr(),
            strides.as_ptr()
        );
    }

    #[test]
    fn borrowed_compact_constructor_stores_only_strides() {
        let shape = [2_i64, 3];
        let prepared = unsafe {
            Dynamic::borrowed_compact(&shape)
                .prepare_unchecked_as::<DLManagedTensor>()
                .unwrap()
        };
        let mut initialized = prepared.initialize(Box::new(()));
        initialized.set_dtype(crate::ffi::DLDataType::U8);
        let tensor = unsafe { initialized.finish() };

        assert_eq!(tensor.validate().unwrap().shape(), &shape);
        assert_eq!(tensor.validate().unwrap().strides().unwrap(), &[3, 1]);
    }

    #[test]
    fn compact_computes_explicit_strides() {
        let prepared = Dynamic::compact(vec![2_u64, 3, 4])
            .prepare_as::<DLManagedTensor>()
            .unwrap();
        let mut initialized = prepared.initialize(Box::new(()));
        initialized.set_dtype(crate::ffi::DLDataType::U8);
        let tensor = unsafe { initialized.finish() };
        let tensor = tensor.validate().unwrap();

        assert_eq!(tensor.shape(), &[2, 3, 4]);
        assert_eq!(tensor.strides(), Some([12, 4, 1].as_slice()));
    }

    #[test]
    fn initialize_fuses_owned_preparation_and_context_installation() {
        let mut initialized = Dynamic::compact(vec![2_u64, 3, 4])
            .initialize(Box::new(()))
            .unwrap();
        initialized.set_dtype(crate::ffi::DLDataType::U8);
        let tensor = unsafe { initialized.finish() };
        let tensor = tensor.validate().unwrap();

        assert_eq!(tensor.shape(), &[2, 3, 4]);
        assert_eq!(tensor.strides(), Some([12, 4, 1].as_slice()));
    }

    #[test]
    fn compact_scalar_may_omit_strides() {
        let prepared = Dynamic::compact(Vec::<i64>::new())
            .prepare_as::<DLManagedTensor>()
            .unwrap();
        let mut initialized = prepared.initialize(Box::new(()));
        initialized.set_dtype(crate::ffi::DLDataType::U8);
        let tensor = unsafe { initialized.finish() };
        let tensor = tensor.validate().unwrap();

        assert!(tensor.shape().is_empty());
        assert_eq!(tensor.strides(), None);
    }

    #[test]
    fn compact_rejects_invalid_shape() {
        let negative = match Dynamic::compact(vec![2_i64, -1]).prepare_as::<DLManagedTensor>() {
            Ok(_) => panic!("negative shape must be rejected"),
            Err(error) => error,
        };
        assert!(matches!(
            negative,
            Error::NegativeShapeValue { axis: 1, value: -1 }
        ));

        let overflow = match Dynamic::compact(vec![i64::MAX, 2]).prepare_as::<DLManagedTensor>() {
            Ok(_) => panic!("overflowing compact strides must be rejected"),
            Err(error) => error,
        };
        assert!(matches!(overflow, Error::CompactStrideOverflow));
    }
}
