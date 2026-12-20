//! macOS CPU path. Apply several competing predictions in one BLAS call.
#![allow(unsafe_code)]
use std::ffi::c_int;

#[link(name = "Accelerate", kind = "framework")]
unsafe extern "C" {
    fn cblas_sgemv(
        layout: c_int,
        op: c_int,
        m: c_int,
        n: c_int,
        alpha: f32,
        a: *const f32,
        lda: c_int,
        x: *const f32,
        dx: c_int,
        beta: f32,
        y: *mut f32,
        dy: c_int,
    );
    fn cblas_sgemm(
        layout: c_int,
        op_a: c_int,
        op_b: c_int,
        m: c_int,
        n: c_int,
        k: c_int,
        alpha: f32,
        a: *const f32,
        lda: c_int,
        b: *const f32,
        ldb: c_int,
        beta: f32,
        c: *mut f32,
        ldc: c_int,
    );
}

pub(super) fn project<const K: usize>(
    weights: &[f32],
    inputs: &[[f32; K]],
    bias: &[f32],
    out: &mut [f32],
) {
    const ROW: c_int = 101;
    const NO_TRANSPOSE: c_int = 111;
    const TRANSPOSE: c_int = 112;
    let n = i32::try_from(bias.len()).expect("bounded vocabulary");
    let k = i32::try_from(K).expect("bounded projection");
    let m = i32::try_from(inputs.len()).expect("bounded beam");
    assert!(n > 0 && m > 0 && k > 0);
    assert_eq!(weights.len(), bias.len() * K);
    assert_eq!(out.len(), inputs.len() * bias.len());
    for row in out.chunks_exact_mut(bias.len()) {
        row.copy_from_slice(bias);
    }
    // All inputs are contiguous row-major slices of the checked dimensions.
    // No BLAS call retains pointers; out is exclusively borrowed.
    unsafe {
        if m == 1 {
            cblas_sgemv(
                ROW,
                NO_TRANSPOSE,
                n,
                k,
                1.,
                weights.as_ptr(),
                k,
                inputs[0].as_ptr(),
                1,
                1.,
                out.as_mut_ptr(),
                1,
            );
        } else {
            cblas_sgemm(
                ROW,
                NO_TRANSPOSE,
                TRANSPOSE,
                m,
                n,
                k,
                1.,
                inputs[0].as_ptr(),
                k,
                weights.as_ptr(),
                k,
                1.,
                out.as_mut_ptr(),
                n,
            );
        }
    }
}
