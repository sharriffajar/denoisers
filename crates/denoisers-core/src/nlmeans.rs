//! Fast Non-Local Means (`nlmeans`) denoiser with integral-image patch distance acceleration.
//!
//! Uses a summed-area table (SAT) of squared differences per search offset and
//! symmetric offset accumulation to halve computation while keeping exact patch SSDs.

const EXP_LUT_SIZE: usize = 1024;
const EXP_LUT_MAX: f64 = 12.0;

/// Parameters controlling `nlmeans` denoising strength and window geometry.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NlmeansParams {
    /// Denoising strength (`s` in FFmpeg `vf_nlmeans`). Higher means stronger smoothing.
    pub strength: f64,
    /// Half-width of the comparison patch (actual patch side is `2 * patch_radius + 1`).
    pub patch_radius: usize,
    /// Half-width of the search window (actual window side is `2 * research_radius + 1`).
    pub research_radius: usize,
}

impl Default for NlmeansParams {
    fn default() -> Self {
        Self {
            strength: 1.5,
            patch_radius: 2,
            research_radius: 5,
        }
    }
}

fn build_exp_lut() -> [f32; EXP_LUT_SIZE] {
    let mut lut = [0.0f32; EXP_LUT_SIZE];
    let step = EXP_LUT_MAX / (EXP_LUT_SIZE - 1) as f64;
    for (i, slot) in lut.iter_mut().enumerate() {
        *slot = (-(i as f64) * step).exp() as f32;
    }
    lut
}

#[inline]
fn fast_exp_neg(x: f64, lut: &[f32; EXP_LUT_SIZE]) -> f32 {
    if x >= EXP_LUT_MAX {
        return 0.0;
    }
    if x <= 0.0 {
        return 1.0;
    }
    let pos = x * ((EXP_LUT_SIZE - 1) as f64 / EXP_LUT_MAX);
    let idx = pos as usize;
    if idx + 1 >= EXP_LUT_SIZE {
        return lut[EXP_LUT_SIZE - 1];
    }
    let frac = (pos - idx as f64) as f32;
    lut[idx] + frac * (lut[idx + 1] - lut[idx])
}

/// Apply integral-image accelerated Non-Local Means to an 8-bit grayscale plane.
///
/// Returns `false` if dimensions are zero or slices are shorter than `width * height`.
pub fn nlmeans_plane_u8(
    src: &[u8],
    dst: &mut [u8],
    width: usize,
    height: usize,
    params: NlmeansParams,
) -> bool {
    let len = match width.checked_mul(height) {
        Some(n) if n > 0 => n,
        _ => return false,
    };
    if src.len() < len || dst.len() < len {
        return false;
    }
    if params.strength <= 0.0 || params.research_radius == 0 {
        dst[..len].copy_from_slice(&src[..len]);
        return true;
    }

    let p = params.patch_radius;
    let r = params.research_radius as isize;
    let patch_side = 2 * p + 1;
    let patch_area = (patch_side * patch_side) as f64;

    // FFmpeg scales h = 10.0 * s; weight = exp(-mean_patch_sq_diff / h^2).
    let h = 10.0 * params.strength;
    let inv_h2_area = 1.0 / (h * h * patch_area);
    let exp_lut = build_exp_lut();

    let mut sum_w = vec![0.0f32; len];
    let mut sum_v = vec![0.0f32; len];
    let mut max_w = vec![0.0f32; len];

    let sat_w = width + 1;
    let sat_len = sat_w * (height + 1);
    let mut sat = vec![0u64; sat_len];

    let w_isize = width as isize;
    let h_isize = height as isize;

    // Iterate over half-plane of offsets and accumulate symmetrically.
    for dy in 0..=r {
        let dx_start = if dy == 0 { 1 } else { -r };
        for dx in dx_start..=r {
            // 1. Build summed-area table of squared differences between src(x,y) and src(x+dx, y+dy).
            for y in 0..height {
                let ny = (y as isize + dy).clamp(0, h_isize - 1) as usize;
                let row_src = y * width;
                let row_n = ny * width;
                let row_sat = (y + 1) * sat_w;
                let prev_sat = y * sat_w;
                let mut row_acc = 0u64;
                for x in 0..width {
                    let nx = (x as isize + dx).clamp(0, w_isize - 1) as usize;
                    let d = src[row_src + x] as i64 - src[row_n + nx] as i64;
                    row_acc += (d * d) as u64;
                    sat[row_sat + x + 1] = sat[prev_sat + x + 1] + row_acc;
                }
            }

            // 2. Query O(1) patch SSD for every pixel and accumulate symmetric weights.
            for y in 0..height {
                let y0 = y.saturating_sub(p);
                let y1 = (y + p + 1).min(height);
                let sat_y0 = y0 * sat_w;
                let sat_y1 = y1 * sat_w;
                let ny = y as isize + dy;
                let in_y = ny >= 0 && ny < h_isize;

                for x in 0..width {
                    let x0 = x.saturating_sub(p);
                    let x1 = (x + p + 1).min(width);
                    let ssd = sat[sat_y1 + x1] + sat[sat_y0 + x0]
                        - sat[sat_y1 + x0]
                        - sat[sat_y0 + x1];

                    let weight = fast_exp_neg(ssd as f64 * inv_h2_area, &exp_lut);
                    if weight < 1e-4 {
                        continue;
                    }

                    let idx = y * width + x;
                    let nx = x as isize + dx;
                    if in_y && nx >= 0 && nx < w_isize {
                        let nidx = (ny as usize) * width + (nx as usize);
                        sum_w[idx] += weight;
                        sum_v[idx] += weight * src[nidx] as f32;
                        if weight > max_w[idx] {
                            max_w[idx] = weight;
                        }

                        sum_w[nidx] += weight;
                        sum_v[nidx] += weight * src[idx] as f32;
                        if weight > max_w[nidx] {
                            max_w[nidx] = weight;
                        }
                    }
                }
            }
        }
    }

    for i in 0..len {
        let self_w = max_w[i].max(1e-4);
        let tw = sum_w[i] + self_w;
        let tv = sum_v[i] + self_w * src[i] as f32;
        dst[i] = (tv / tw).round().clamp(0.0, 255.0) as u8;
    }

    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::metrics::{add_deterministic_noise, psnr_u8};

    #[test]
    fn zero_strength_is_exact_passthrough() {
        let w = 24;
        let h = 16;
        let src: Vec<u8> = (0..(w * h)).map(|i| (i % 256) as u8).collect();
        let mut dst = vec![0u8; w * h];
        let params = NlmeansParams {
            strength: 0.0,
            patch_radius: 2,
            research_radius: 3,
        };
        assert!(nlmeans_plane_u8(&src, &mut dst, w, h, params));
        assert_eq!(src, dst);
    }

    #[test]
    fn nlmeans_reduces_gaussian_noise_significantly() {
        let w = 64;
        let h = 48;
        let clean: Vec<u8> = (0..h)
            .flat_map(|y| {
                (0..w).map(move |x| {
                    if (16..48).contains(&x) && (12..36).contains(&y) {
                        190u8
                    } else {
                        65u8
                    }
                })
            })
            .collect();
        let noisy = add_deterministic_noise(&clean, 12.0, 7);
        let mut out = vec![0u8; w * h];
        let params = NlmeansParams {
            strength: 1.5,
            patch_radius: 2,
            research_radius: 5,
        };
        assert!(nlmeans_plane_u8(&noisy, &mut out, w, h, params));

        let noisy_psnr = psnr_u8(&clean, &noisy);
        let denoised_psnr = psnr_u8(&clean, &out);
        assert!(
            denoised_psnr > noisy_psnr + 5.0,
            "expected >5 dB gain, got noisy={noisy_psnr:.2} denoised={denoised_psnr:.2}"
        );
    }
}
