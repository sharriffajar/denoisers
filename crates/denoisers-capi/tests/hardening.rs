use std::ffi::CStr;

use denoisers::{
    denoisers_ctx_create, denoisers_ctx_free, denoisers_ctx_reset, denoisers_hqdn3d_plane_u8,
    denoisers_hqdn3d_u8, denoisers_nlmeans_u8, denoisers_psnr_u8, denoisers_version,
};

#[test]
fn version_string_is_non_empty() {
    let ptr = denoisers_version();
    assert!(!ptr.is_null());
    let ver = unsafe { CStr::from_ptr(ptr) }.to_str().unwrap();
    assert_eq!(ver, env!("CARGO_PKG_VERSION"));
}

#[test]
fn null_and_zero_dimension_guards() {
    unsafe {
        denoisers_ctx_free(std::ptr::null_mut());
        assert_eq!(denoisers_ctx_reset(std::ptr::null_mut()), -1);
        assert_eq!(
            denoisers_hqdn3d_u8(
                std::ptr::null_mut(),
                std::ptr::null(),
                std::ptr::null_mut(),
                16,
                16,
                0
            ),
            -1
        );
        assert_eq!(
            denoisers_hqdn3d_plane_u8(std::ptr::null(), std::ptr::null_mut(), 16, 16, 4.0, 6.0),
            -1
        );
        assert_eq!(
            denoisers_nlmeans_u8(std::ptr::null(), std::ptr::null_mut(), 16, 16, 1.5, 2, 4),
            -1
        );
        assert_eq!(denoisers_psnr_u8(std::ptr::null(), std::ptr::null(), 16), -1.0);

        let ctx = denoisers_ctx_create(4.0, 3.0, 6.0, 4.5);
        assert!(!ctx.is_null());
        let buf = [128u8; 16];
        let mut out = [0u8; 16];
        assert_eq!(denoisers_hqdn3d_u8(ctx, buf.as_ptr(), out.as_mut_ptr(), 0, 16, 0), -1);
        assert_eq!(denoisers_hqdn3d_u8(ctx, buf.as_ptr(), out.as_mut_ptr(), 16, 0, 0), -1);
        assert_eq!(
            denoisers_hqdn3d_u8(ctx, buf.as_ptr(), out.as_mut_ptr(), usize::MAX, 2, 0),
            -1
        );
        denoisers_ctx_free(ctx);
    }
}

#[test]
fn hqdn3d_and_nlmeans_capi_roundtrip() {
    let w = 32usize;
    let h = 24usize;
    let src: Vec<u8> = (0..(w * h)).map(|i| ((i * 5 + 3) % 256) as u8).collect();
    let mut dst = vec![0u8; w * h];

    unsafe {
        let ctx = denoisers_ctx_create(4.0, 3.0, 6.0, 4.5);
        assert!(!ctx.is_null());
        assert_eq!(denoisers_hqdn3d_u8(ctx, src.as_ptr(), dst.as_mut_ptr(), w, h, 0), 0);
        assert_eq!(denoisers_ctx_reset(ctx), 0);
        assert_eq!(denoisers_hqdn3d_u8(ctx, src.as_ptr(), dst.as_mut_ptr(), w, h, 1), 0);
        denoisers_ctx_free(ctx);

        let mut dst_nl = vec![0u8; w * h];
        assert_eq!(
            denoisers_nlmeans_u8(src.as_ptr(), dst_nl.as_mut_ptr(), w, h, 0.0, 2, 4),
            0
        );
        assert_eq!(src, dst_nl);

        let psnr = denoisers_psnr_u8(src.as_ptr(), dst_nl.as_ptr(), src.len());
        assert!(psnr.is_infinite());
    }
}
