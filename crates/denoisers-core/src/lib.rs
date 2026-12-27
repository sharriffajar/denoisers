//! Core pure-Rust engine for `denoisers`.
//! Targets FFmpeg surface: `libavfilter/vf_hqdn3d.c, vf_nlmeans.c, vf_bm3d.c`.

#![forbid(unsafe_code)]

pub mod bm3d;
pub mod hqdn3d;
pub mod metrics;
pub mod nlmeans;

pub use bm3d::{bm3d_plane_u8, find_similar_blocks, hard_threshold_3d_group, BlockMatch, Bm3dParams};
pub use hqdn3d::{hqdn3d_plane_u8, Hqdn3dFilter, Hqdn3dParams, PlaneKind};
pub use metrics::{
    add_deterministic_noise, mae_u8, mse_u8, noise_reduction_delta, psnr_u8, DenoiseMetrics,
};
pub use nlmeans::{nlmeans_plane_u8, nlmeans_plane_u8_with_scratch, NlmeansParams, NlmeansScratch};

/// Crate version string.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

/// FFmpeg rewrite map node ID.
pub const MAP_ID: &str = "flt-denoise";

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn metadata_present() {
        assert!(!VERSION.is_empty());
        assert_eq!(MAP_ID, "flt-denoise");
    }
}
