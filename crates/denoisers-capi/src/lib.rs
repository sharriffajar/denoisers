//! Quarantined C ABI layer for `denoisers` (target SONAME `libdenoisers.so.0`).

use std::ffi::c_char;
use std::panic::{catch_unwind, AssertUnwindSafe};

use denoisers_core::{
    hqdn3d_plane_u8, nlmeans_plane_u8, psnr_u8, Hqdn3dFilter, Hqdn3dParams, NlmeansParams,
    PlaneKind,
};

static VERSION_C: &[u8] = concat!(env!("CARGO_PKG_VERSION"), "\0").as_bytes();

/// Opaque C handle wrapping a stateful `Hqdn3dFilter` instance.
pub struct DenoisersCtx {
    filter: Hqdn3dFilter,
}

/// Returns the crate version as a null-terminated C string.
#[no_mangle]
pub extern "C" fn denoisers_version() -> *const c_char {
    VERSION_C.as_ptr().cast()
}

/// Allocate a new stateful `hqdn3d` denoising context.
///
/// Negative strengths are clamped to `0.0`. Returns null on panic.
#[no_mangle]
pub extern "C" fn denoisers_ctx_create(
    luma_spatial: f64,
    chroma_spatial: f64,
    luma_tmp: f64,
    chroma_tmp: f64,
) -> *mut DenoisersCtx {
    catch_unwind(|| {
        let params = Hqdn3dParams {
            luma_spatial: luma_spatial.max(0.0),
            chroma_spatial: chroma_spatial.max(0.0),
            luma_tmp: luma_tmp.max(0.0),
            chroma_tmp: chroma_tmp.max(0.0),
        };
        Box::into_raw(Box::new(DenoisersCtx {
            filter: Hqdn3dFilter::new(params),
        }))
    })
    .unwrap_or(std::ptr::null_mut())
}

/// Free a context previously returned by `denoisers_ctx_create`.
///
/// Passing a null pointer is a safe no-op.
///
/// # Safety
/// `ctx` must be null or a valid pointer previously returned by `denoisers_ctx_create`
/// and not yet freed.
#[no_mangle]
pub unsafe extern "C" fn denoisers_ctx_free(ctx: *mut DenoisersCtx) {
    if ctx.is_null() {
        return;
    }
    let _ = catch_unwind(AssertUnwindSafe(|| {
        drop(Box::from_raw(ctx));
    }));
}

/// Reset temporal frame history inside `ctx`.
///
/// Returns `0` on success, `-1` on null pointer or error.
///
/// # Safety
/// `ctx` must be null or a valid, exclusively accessible pointer from `denoisers_ctx_create`.
#[no_mangle]
pub unsafe extern "C" fn denoisers_ctx_reset(ctx: *mut DenoisersCtx) -> i32 {
    if ctx.is_null() {
        return -1;
    }
    catch_unwind(AssertUnwindSafe(|| {
        (*ctx).filter.reset();
        0
    }))
    .unwrap_or(-1)
}

/// Run stateful `hqdn3d` denoising on an 8-bit video plane.
///
/// Set `is_chroma != 0` to use chroma coefficient tables, or `0` for luma.
/// Returns `0` on success, `-1` on null pointer, zero dimension, or overflow.
///
/// # Safety
/// `ctx` must be valid, and `src`/`dst` must each be readable/writable for `width * height` bytes.
#[no_mangle]
pub unsafe extern "C" fn denoisers_hqdn3d_u8(
    ctx: *mut DenoisersCtx,
    src: *const u8,
    dst: *mut u8,
    width: usize,
    height: usize,
    is_chroma: i32,
) -> i32 {
    if ctx.is_null() || src.is_null() || dst.is_null() {
        return -1;
    }
    let len = match width.checked_mul(height) {
        Some(n) if n > 0 => n,
        _ => return -1,
    };

    catch_unwind(AssertUnwindSafe(|| {
        let src_slice = std::slice::from_raw_parts(src, len);
        let dst_slice = std::slice::from_raw_parts_mut(dst, len);
        let kind = if is_chroma != 0 {
            PlaneKind::Chroma
        } else {
            PlaneKind::Luma
        };
        if (*ctx)
            .filter
            .process_plane_u8(src_slice, dst_slice, width, height, kind)
        {
            0
        } else {
            -1
        }
    }))
    .unwrap_or(-1)
}

/// Stateless convenience `hqdn3d` entry point for a single 8-bit plane.
///
/// Returns `0` on success, `-1` on invalid arguments.
///
/// # Safety
/// `src` and `dst` must each be valid for `width * height` bytes.
#[no_mangle]
pub unsafe extern "C" fn denoisers_hqdn3d_plane_u8(
    src: *const u8,
    dst: *mut u8,
    width: usize,
    height: usize,
    spatial_strength: f64,
    temporal_strength: f64,
) -> i32 {
    if src.is_null() || dst.is_null() {
        return -1;
    }
    let len = match width.checked_mul(height) {
        Some(n) if n > 0 => n,
        _ => return -1,
    };

    catch_unwind(AssertUnwindSafe(|| {
        let src_slice = std::slice::from_raw_parts(src, len);
        let dst_slice = std::slice::from_raw_parts_mut(dst, len);
        if hqdn3d_plane_u8(
            src_slice,
            dst_slice,
            width,
            height,
            spatial_strength.max(0.0),
            temporal_strength.max(0.0),
        ) {
            0
        } else {
            -1
        }
    }))
    .unwrap_or(-1)
}

/// Run integral-image accelerated Non-Local Means (`nlmeans`) on an 8-bit plane.
///
/// Returns `0` on success, `-1` on null pointer, zero dimension, or overflow.
///
/// # Safety
/// `src` and `dst` must each be valid for `width * height` bytes.
#[no_mangle]
pub unsafe extern "C" fn denoisers_nlmeans_u8(
    src: *const u8,
    dst: *mut u8,
    width: usize,
    height: usize,
    strength: f64,
    patch_radius: usize,
    research_radius: usize,
) -> i32 {
    if src.is_null() || dst.is_null() {
        return -1;
    }
    let len = match width.checked_mul(height) {
        Some(n) if n > 0 => n,
        _ => return -1,
    };

    catch_unwind(AssertUnwindSafe(|| {
        let src_slice = std::slice::from_raw_parts(src, len);
        let dst_slice = std::slice::from_raw_parts_mut(dst, len);
        let params = NlmeansParams {
            strength: strength.max(0.0),
            patch_radius,
            research_radius,
        };
        if nlmeans_plane_u8(src_slice, dst_slice, width, height, params) {
            0
        } else {
            -1
        }
    }))
    .unwrap_or(-1)
}

/// Compute PSNR (dB) between two equal-length 8-bit buffers.
///
/// Returns `-1.0` if either pointer is null or `len == 0`.
///
/// # Safety
/// `reference` and `test` must each be readable for `len` bytes.
#[no_mangle]
pub unsafe extern "C" fn denoisers_psnr_u8(
    reference: *const u8,
    test: *const u8,
    len: usize,
) -> f64 {
    if reference.is_null() || test.is_null() || len == 0 {
        return -1.0;
    }
    catch_unwind(AssertUnwindSafe(|| {
        let ref_slice = std::slice::from_raw_parts(reference, len);
        let test_slice = std::slice::from_raw_parts(test, len);
        psnr_u8(ref_slice, test_slice)
    }))
    .unwrap_or(-1.0)
}
