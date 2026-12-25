#[cfg(test)]
mod tests {
    use super::super::*;
    use crate::ManagedTensorBase;
    use crate::ffi::DLManagedTensor;

    #[test]
    fn copied_shape_and_borrowed_strides_keep_independent_storage() {
        fn check<M: ManagedTensorBase>() {
            let shape = [2_i64, 3];
            let strides = [3_i64, 1];
            let prepared = unsafe {
                Fixed::with_storage(Copied(&shape), Borrowed(&strides))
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
    fn copied_metadata_uses_inline_arrays() {
        let prepared = Fixed::new([2_u32, 3], [3_isize, 1])
            .prepare_as::<DLManagedTensor>()
            .unwrap();
        let mut initialized = prepared.initialize(Box::new(()));
        initialized.set_dtype(crate::ffi::DLDataType::U8);
        let tensor = unsafe { initialized.finish() };

        assert_eq!(tensor.validate().unwrap().shape(), &[2, 3]);
        assert_eq!(tensor.validate().unwrap().strides().unwrap(), &[3, 1]);
    }

    #[test]
    fn initialize_fuses_owned_preparation_and_context_installation() {
        let mut initialized = Fixed::new([2_u32, 3], [3_isize, 1])
            .initialize(Box::new(()))
            .unwrap();
        initialized.set_dtype(crate::ffi::DLDataType::U8);
        let tensor = unsafe { initialized.finish() };

        assert_eq!(tensor.validate().unwrap().shape(), &[2, 3]);
        assert_eq!(tensor.validate().unwrap().strides().unwrap(), &[3, 1]);
    }

    #[test]
    fn borrowed_shape_allocates_only_strides() {
        let shape = [2_i64, 3];
        let strides = [3_i64, 1];
        let prepared = unsafe {
            Fixed::with_storage(Borrowed(&shape), Copied(&strides))
                .prepare_unchecked_as::<DLManagedTensor>()
                .unwrap()
        };
        let mut initialized = prepared.initialize(Box::new(()));

        initialized.set_dtype(crate::ffi::DLDataType::U8);
        let tensor = unsafe { initialized.finish() };

        assert_eq!(tensor.validate().unwrap().shape().as_ptr(), shape.as_ptr());
        assert_eq!(tensor.validate().unwrap().strides().unwrap(), &[3, 1]);
        assert_ne!(
            tensor.validate().unwrap().strides().unwrap().as_ptr(),
            strides.as_ptr()
        );
    }

    #[test]
    fn borrowed_constructor_selects_borrowed_storage() {
        let shape = [2_i64, 3];
        let strides = [3_i64, 1];
        let prepared = unsafe {
            Fixed::borrowed(&shape, &strides)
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
}
