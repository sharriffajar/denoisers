//! Exact `hqdn3d` 3D spatial-temporal IIR denoiser with precomputed lookup tables.
//!
//! Mirrors the structure and coefficient math of FFmpeg `libavfilter/vf_hqdn3d.c`
//! for 8-bit planar video frames.

const LUT_BITS: usize = 4;
const LUT_HALF: usize = 256 * (1 << LUT_BITS); // 4096
const LUT_LEN: usize = LUT_HALF * 2; // 8192 (power of two for mask-based bounds-free lookup)
const LUT_MASK: usize = LUT_LEN - 1;
const SCALE_SHIFT: usize = 8; // 8-bit sample -> 16-bit internal fixed point
const DIFF_SHIFT: usize = SCALE_SHIFT - LUT_BITS; // 4

/// Plane kind selecting luma or chroma filter coefficients.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PlaneKind {
    Luma,
    Chroma,
}

/// Parameters controlling `hqdn3d` spatial and temporal denoising strength.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Hqdn3dParams {
    pub luma_spatial: f64,
    pub chroma_spatial: f64,
    pub luma_tmp: f64,
    pub chroma_tmp: f64,
}

impl Default for Hqdn3dParams {
    fn default() -> Self {
        Self::from_luma_spatial(4.0)
    }
}

impl Hqdn3dParams {
    /// Construct FFmpeg-default derived strengths from `luma_spatial`.
    pub fn from_luma_spatial(luma_spatial: f64) -> Self {
        let luma_spatial = luma_spatial.max(0.0);
        let chroma_spatial = 3.0 * luma_spatial / 4.0;
        let luma_tmp = 6.0 * luma_spatial / 4.0;
        let chroma_tmp = if luma_spatial > 0.0 {
            luma_tmp * chroma_spatial / luma_spatial
        } else {
            0.0
        };
        Self {
            luma_spatial,
            chroma_spatial,
            luma_tmp,
            chroma_tmp,
        }
    }
}

/// Precompute the 8192-entry `hqdn3d` fixed-point coefficient lookup table.
///
/// Matches FFmpeg's `precalc_coefs` formula for `depth = 8` (`LUT_BITS = 4`).
pub fn precalc_coefs(dist25: f64) -> Vec<i16> {
    let mut ct = vec![0i16; LUT_LEN];
    if dist25 <= 0.0 {
        return ct;
    }

    let clamped = dist25.min(252.0);
    let gamma = (0.25_f64).ln() / (1.0 - clamped / 255.0 - 0.00001).ln();

    for i in (-(255 * 16))..=(255 * 16) {
        let f = (i as f64) / (16.0 * 255.0);
        let simil = (1.0 - f.abs()).max(0.0);
        let c = simil.powf(gamma) * 16.0 * (i as f64);
        let entry = c.round().clamp(i16::MIN as f64, i16::MAX as f64) as i16;
        ct[(i + LUT_HALF as i32) as usize] = entry;
    }
    ct
}

#[inline(always)]
fn lowpass_mul(prev: i32, cur: i32, coef: &[i16; LUT_LEN]) -> i32 {
    // prev and cur are in [0, 255 << 8], so d is in [-4080, 4080] and
    // d + LUT_HALF is always in [16, 8176], strictly inside [0, LUT_LEN).
    // Bitwise masking lets LLVM elide bounds checks completely without unsafe.
    let d = (prev - cur) >> DIFF_SHIFT;
    let idx = (d.wrapping_add(LUT_HALF as i32) as usize) & LUT_MASK;
    cur + coef[idx] as i32
}

/// Stateful 3D spatial-temporal `hqdn3d` filter holding persistent frame buffers.
#[derive(Debug, Clone)]
pub struct Hqdn3dFilter {
    spatial_luma: Box<[i16; LUT_LEN]>,
    spatial_chroma: Box<[i16; LUT_LEN]>,
    temporal_luma: Box<[i16; LUT_LEN]>,
    temporal_chroma: Box<[i16; LUT_LEN]>,
    prev_luma: Vec<i32>,
    prev_chroma: Vec<i32>,
    line_luma: Vec<i32>,
    line_chroma: Vec<i32>,
    luma_dims: (usize, usize),
    chroma_dims: (usize, usize),
}

fn boxed_lut(dist25: f64) -> Box<[i16; LUT_LEN]> {
    let v = precalc_coefs(dist25);
    v.into_boxed_slice()
        .try_into()
        .expect("precalc_coefs always returns LUT_LEN entries")
}

impl Hqdn3dFilter {
    /// Create a new filter instance and precompute all 4 lookup tables.
    pub fn new(params: Hqdn3dParams) -> Self {
        Self {
            spatial_luma: boxed_lut(params.luma_spatial),
            spatial_chroma: boxed_lut(params.chroma_spatial),
            temporal_luma: boxed_lut(params.luma_tmp),
            temporal_chroma: boxed_lut(params.chroma_tmp),
            prev_luma: Vec::new(),
            prev_chroma: Vec::new(),
            line_luma: Vec::new(),
            line_chroma: Vec::new(),
            luma_dims: (0, 0),
            chroma_dims: (0, 0),
        }
    }

    /// Clear temporal history so the next frame starts fresh.
    pub fn reset(&mut self) {
        self.prev_luma.clear();
        self.prev_chroma.clear();
        self.line_luma.clear();
        self.line_chroma.clear();
        self.luma_dims = (0, 0);
        self.chroma_dims = (0, 0);
    }

    /// Filter a single 8-bit plane in place of its temporal state.
    ///
    /// Returns `false` if `width == 0`, `height == 0`, or slice lengths are insufficient.
    pub fn process_plane_u8(
        &mut self,
        src: &[u8],
        dst: &mut [u8],
        width: usize,
        height: usize,
        kind: PlaneKind,
    ) -> bool {
        let len = match width.checked_mul(height) {
            Some(n) if n > 0 => n,
            _ => return false,
        };
        if src.len() < len || dst.len() < len {
            return false;
        }

        let (spatial, temporal, prev, line, dims) = match kind {
            PlaneKind::Luma => (
                &*self.spatial_luma,
                &*self.temporal_luma,
                &mut self.prev_luma,
                &mut self.line_luma,
                &mut self.luma_dims,
            ),
            PlaneKind::Chroma => (
                &*self.spatial_chroma,
                &*self.temporal_chroma,
                &mut self.prev_chroma,
                &mut self.line_chroma,
                &mut self.chroma_dims,
            ),
        };

        let first_frame = *dims != (width, height) || prev.len() != len;
        if first_frame {
            *dims = (width, height);
            prev.resize(len, 0);
        }
        if line.len() != width {
            line.resize(width, 0);
        }

        let round = 1 << (SCALE_SHIFT - 1);
        let src_plane = &src[..len];
        let dst_plane = &mut dst[..len];
        let prev_plane = &mut prev[..len];
        let line_buf = &mut line[..width];

        if first_frame {
            // Row 0 has no vertical history.
            {
                let src_row = &src_plane[..width];
                let dst_row = &mut dst_plane[..width];
                let prev_row = &mut prev_plane[..width];
                let mut pixel_ant = (src_row[0] as i32) << SCALE_SHIFT;
                for (((&s, d), p), l) in src_row
                    .iter()
                    .zip(dst_row.iter_mut())
                    .zip(prev_row.iter_mut())
                    .zip(line_buf.iter_mut())
                {
                    let cur = (s as i32) << SCALE_SHIFT;
                    pixel_ant = lowpass_mul(pixel_ant, cur, spatial);
                    *l = pixel_ant;
                    *p = pixel_ant;
                    *d = ((pixel_ant + round) >> SCALE_SHIFT).clamp(0, 255) as u8;
                }
            }
            // Remaining rows use vertical + horizontal spatial IIR only.
            for y in 1..height {
                let row = y * width;
                let src_row = &src_plane[row..row + width];
                let dst_row = &mut dst_plane[row..row + width];
                let prev_row = &mut prev_plane[row..row + width];
                let mut pixel_ant = (src_row[0] as i32) << SCALE_SHIFT;
                for (((&s, d), p), l) in src_row
                    .iter()
                    .zip(dst_row.iter_mut())
                    .zip(prev_row.iter_mut())
                    .zip(line_buf.iter_mut())
                {
                    let cur = (s as i32) << SCALE_SHIFT;
                    pixel_ant = lowpass_mul(pixel_ant, cur, spatial);
                    let filtered = lowpass_mul(*l, pixel_ant, spatial);
                    *l = filtered;
                    *p = filtered;
                    *d = ((filtered + round) >> SCALE_SHIFT).clamp(0, 255) as u8;
                }
            }
        } else {
            // Row 0: horizontal spatial + temporal.
            {
                let src_row = &src_plane[..width];
                let dst_row = &mut dst_plane[..width];
                let prev_row = &mut prev_plane[..width];
                let mut pixel_ant = (src_row[0] as i32) << SCALE_SHIFT;
                for (((&s, d), p), l) in src_row
                    .iter()
                    .zip(dst_row.iter_mut())
                    .zip(prev_row.iter_mut())
                    .zip(line_buf.iter_mut())
                {
                    let cur = (s as i32) << SCALE_SHIFT;
                    pixel_ant = lowpass_mul(pixel_ant, cur, spatial);
                    *l = pixel_ant;
                    let out = lowpass_mul(*p, pixel_ant, temporal);
                    *p = out;
                    *d = ((out + round) >> SCALE_SHIFT).clamp(0, 255) as u8;
                }
            }
            // Steady state: full 3D spatial-temporal IIR with zero branches in inner loop.
            for y in 1..height {
                let row = y * width;
                let src_row = &src_plane[row..row + width];
                let dst_row = &mut dst_plane[row..row + width];
                let prev_row = &mut prev_plane[row..row + width];
                let mut pixel_ant = (src_row[0] as i32) << SCALE_SHIFT;
                for (((&s, d), p), l) in src_row
                    .iter()
                    .zip(dst_row.iter_mut())
                    .zip(prev_row.iter_mut())
                    .zip(line_buf.iter_mut())
                {
                    let cur = (s as i32) << SCALE_SHIFT;
                    pixel_ant = lowpass_mul(pixel_ant, cur, spatial);
                    let filtered = lowpass_mul(*l, pixel_ant, spatial);
                    *l = filtered;
                    let out = lowpass_mul(*p, filtered, temporal);
                    *p = out;
                    *d = ((out + round) >> SCALE_SHIFT).clamp(0, 255) as u8;
                }
            }
        }

        true
    }
}

/// Stateless convenience helper for filtering a single 8-bit plane with `hqdn3d`.
pub fn hqdn3d_plane_u8(
    src: &[u8],
    dst: &mut [u8],
    width: usize,
    height: usize,
    spatial_strength: f64,
    temporal_strength: f64,
) -> bool {
    let params = Hqdn3dParams {
        luma_spatial: spatial_strength,
        chroma_spatial: spatial_strength,
        luma_tmp: temporal_strength,
        chroma_tmp: temporal_strength,
    };
    let mut filter = Hqdn3dFilter::new(params);
    filter.process_plane_u8(src, dst, width, height, PlaneKind::Luma)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::metrics::{add_deterministic_noise, psnr_u8};

    #[test]
    fn zero_strength_is_exact_passthrough() {
        let w = 32;
        let h = 24;
        let src: Vec<u8> = (0..(w * h)).map(|i| ((i * 7 + 13) % 256) as u8).collect();
        let mut dst = vec![0u8; w * h];
        assert!(hqdn3d_plane_u8(&src, &mut dst, w, h, 0.0, 0.0));
        assert_eq!(src, dst);
    }

    #[test]
    fn temporal_filtering_improves_noisy_sequence_psnr() {
        let w = 64;
        let h = 48;
        let clean: Vec<u8> = (0..h)
            .flat_map(|y| (0..w).map(move |x| ((x * 3 + y * 2) % 256) as u8))
            .collect();

        let mut filter = Hqdn3dFilter::new(Hqdn3dParams::from_luma_spatial(20.0));
        let mut out = vec![0u8; w * h];
        let mut noisy_psnr = 0.0;
        let mut denoised_psnr = 0.0;

        for frame in 0..8u64 {
            let noisy = add_deterministic_noise(&clean, 10.0, 100 + frame);
            assert!(filter.process_plane_u8(&noisy, &mut out, w, h, PlaneKind::Luma));
            if frame == 7 {
                noisy_psnr = psnr_u8(&clean, &noisy);
                denoised_psnr = psnr_u8(&clean, &out);
            }
        }

        assert!(
            denoised_psnr > noisy_psnr + 3.0,
            "expected >3 dB gain, got noisy={noisy_psnr:.2} denoised={denoised_psnr:.2}"
        );
    }

    #[test]
    fn precalc_coefs_is_antisymmetric_and_zero_at_center() {
        let lut = precalc_coefs(4.0);
        assert_eq!(lut.len(), LUT_LEN);
        assert_eq!(lut[LUT_HALF], 0);
        for d in 1..1000 {
            assert_eq!(lut[LUT_HALF + d], -lut[LUT_HALF - d]);
        }
    }
}
