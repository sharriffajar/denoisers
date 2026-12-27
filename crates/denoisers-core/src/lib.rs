//! Core pure-Rust engine for `denoisers`.
//! Targets FFmpeg surface: `libavfilter/vf_hqdn3d.c, vf_nlmeans.c, vf_bm3d.c`.

#![forbid(unsafe_code)]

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
