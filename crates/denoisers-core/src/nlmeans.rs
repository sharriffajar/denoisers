//! Fast Non-Local Means (`nlmeans`) denoiser with integral-image patch distance acceleration.
//!
//! Uses a reusable `u32` summed-area table (SAT) of squared differences per search offset,
//! interior fast paths free of per-pixel clamping/bounds checks, and symmetric half-plane
//! accumulation to halve computation while keeping exact patch SSDs.

const EXP_LUT_SIZE: usize = 2048;
const EXP_LUT_MAX: f32 = 12.0;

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

/// Reusable scratch buffers for zero-allocation multi-frame `nlmeans` processing.
#[derive(Debug, Default, Clone)]
pub struct NlmeansScratch {
    sum_w: Vec<f32>,
    sum_v: Vec<f32>,
    max_w: Vec<f32>,
    sat: Vec<u32>,
    exp_lut: Option<Box<[f32; EXP_LUT_SIZE]>>,
}

impl NlmeansScratch {
    /// Create a new empty scratch buffer pool.
    pub fn new() -> Self {
        Self::default()
    }

    fn ensure_lut(&mut self) -> &[f32; EXP_LUT_SIZE] {
        self.exp_lut.get_or_insert_with(|| {
            let mut lut = [0.0f32; EXP_LUT_SIZE];
            let step = EXP_LUT_MAX as f64 / (EXP_LUT_SIZE - 1) as f64;
            for (i, slot) in lut.iter_mut().enumerate() {
                *slot = (-(i as f64) * step).exp() as f32;
            }
            Box::new(lut)
        })
    }

    fn prepare(&mut self, len: usize, sat_len: usize) {
        self.sum_w.clear();
        self.sum_w.resize(len, 0.0);
        self.sum_v.clear();
        self.sum_v.resize(len, 0.0);
        self.max_w.clear();
        self.max_w.resize(len, 0.0);
        if self.sat.len() != sat_len {
            self.sat.resize(sat_len, 0);
        }
    }
}

#[inline(always)]
fn build_sat_u32(
    src: &[u8],
    sat: &mut [u32],
    width: usize,
    height: usize,
    dx: isize,
    dy: isize,
) {
    let sat_w = width + 1;
    let w_isize = width as isize;
    let h_isize = height as isize;

    // Fast slice bounds for x where x + dx is strictly inside [0, width).
    let x_in_start = (-dx).max(0) as usize;
    let x_in_end = (w_isize - dx).min(w_isize).max(0) as usize;

    // Zero top border row once.
    sat[..sat_w].fill(0);

    for y in 0..height {
        let ny = (y as isize + dy).clamp(0, h_isize - 1) as usize;
        let row_src = &src[y * width..(y + 1) * width];
        let row_n = &src[ny * width..(ny + 1) * width];
        let (prev_sat, cur_sat) = sat[y * sat_w..(y + 2) * sat_w].split_at_mut(sat_w);
        cur_sat[0] = 0;

        let mut row_acc = 0u32;

        // Left border (clamped).
        for x in 0..x_in_start {
            let nx = (x as isize + dx).clamp(0, w_isize - 1) as usize;
            let d = row_src[x] as i32 - row_n[nx] as i32;
            row_acc = row_acc.wrapping_add((d * d) as u32);
            cur_sat[x + 1] = prev_sat[x + 1].wrapping_add(row_acc);
        }

        // Interior (clamping-free contiguous slice zip).
        if x_in_start < x_in_end {
            let nx_start = (x_in_start as isize + dx) as usize;
            let nx_end = (x_in_end as isize + dx) as usize;
            let s_in = &row_src[x_in_start..x_in_end];
            let n_in = &row_n[nx_start..nx_end];
            let ps_in = &prev_sat[x_in_start + 1..x_in_end + 1];
            let cs_in = &mut cur_sat[x_in_start + 1..x_in_end + 1];
            for (((&a, &b), &ps), cs) in s_in
                .iter()
                .zip(n_in.iter())
                .zip(ps_in.iter())
                .zip(cs_in.iter_mut())
            {
                let d = a as i32 - b as i32;
                row_acc = row_acc.wrapping_add((d * d) as u32);
                *cs = ps.wrapping_add(row_acc);
            }
        }

        // Right border (clamped).
        for x in x_in_end..width {
            let nx = (x as isize + dx).clamp(0, w_isize - 1) as usize;
            let d = row_src[x] as i32 - row_n[nx] as i32;
            row_acc = row_acc.wrapping_add((d * d) as u32);
            cur_sat[x + 1] = prev_sat[x + 1].wrapping_add(row_acc);
        }
    }
}

/// Apply integral-image accelerated Non-Local Means reusing caller-owned `scratch` buffers.
///
/// Returns `false` if dimensions are zero or slices are shorter than `width * height`.
pub fn nlmeans_plane_u8_with_scratch(
    src: &[u8],
    dst: &mut [u8],
    width: usize,
    height: usize,
    params: NlmeansParams,
    scratch: &mut NlmeansScratch,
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
    let lut_scale = ((EXP_LUT_SIZE - 1) as f64 / (EXP_LUT_MAX as f64 * h * h * patch_area)) as f32;

    let sat_w = width + 1;
    let sat_len = sat_w * (height + 1);
    scratch.prepare(len, sat_len);
    let exp_lut = *scratch.ensure_lut();

    let sum_w = &mut scratch.sum_w[..len];
    let sum_v = &mut scratch.sum_v[..len];
    let max_w = &mut scratch.max_w[..len];
    let sat = &mut scratch.sat[..sat_len];
    let src_plane = &src[..len];

    let w_isize = width as isize;
    let h_isize = height as isize;
    let lut_max_idx = (EXP_LUT_SIZE - 1) as f32;

    // Iterate over half-plane of offsets and accumulate symmetrically.
    for dy in 0..=r {
        let dx_start = if dy == 0 { 1 } else { -r };
        for dx in dx_start..=r {
            // 1. Build u32 summed-area table of squared differences.
            build_sat_u32(src_plane, sat, width, height, dx, dy);

            // Compute interior bounds where both patch window and neighbor coordinate are in-bounds.
            let y_int_start = p;
            let y_int_end = height
                .saturating_sub(p)
                .min((h_isize - dy).max(0) as usize);
            let x_int_start = p.max((-dx).max(0) as usize);
            let x_int_end = width
                .saturating_sub(p)
                .min((w_isize - dx).max(0) as usize);

            let has_interior = y_int_start < y_int_end && x_int_start < x_int_end;

            // 2a. Interior fast path: zero clamping, zero bounds branches per pixel.
            if has_interior {
                for y in y_int_start..y_int_end {
                    let sat_y0 = (y - p) * sat_w;
                    let sat_y1 = (y + p + 1) * sat_w;
                    let row_idx = y * width;
                    let nrow_idx = (y as isize + dy) as usize * width;

                    for x in x_int_start..x_int_end {
                        let x0 = x - p;
                        let x1 = x + p + 1;
                        let ssd = sat[sat_y1 + x1]
                            .wrapping_add(sat[sat_y0 + x0])
                            .wrapping_sub(sat[sat_y1 + x0])
                            .wrapping_sub(sat[sat_y0 + x1]);
                        let pos = ssd as f32 * lut_scale;
                        if pos >= lut_max_idx {
                            continue;
                        }
                        let weight = exp_lut[pos as usize];

                        let idx = row_idx + x;
                        let nidx = (nrow_idx as isize + x as isize + dx) as usize;
                        let sv = src_plane[idx] as f32;
                        let nv = src_plane[nidx] as f32;

                        sum_w[idx] += weight;
                        sum_v[idx] += weight * nv;
                        if weight > max_w[idx] {
                            max_w[idx] = weight;
                        }

                        sum_w[nidx] += weight;
                        sum_v[nidx] += weight * sv;
                        if weight > max_w[nidx] {
                            max_w[nidx] = weight;
                        }
                    }
                }
            }

            // 2b. Border rows and columns.
            for y in 0..height {
                let ny = y as isize + dy;
                if ny < 0 || ny >= h_isize {
                    continue;
                }
                let y0 = y.saturating_sub(p);
                let y1 = (y + p + 1).min(height);
                let sat_y0 = y0 * sat_w;
                let sat_y1 = y1 * sat_w;
                let row_idx = y * width;
                let nrow_idx = ny as usize * width;
                let in_y_int = has_interior && y >= y_int_start && y < y_int_end;

                for x in 0..width {
                    if in_y_int && x >= x_int_start && x < x_int_end {
                        continue;
                    }
                    let nx = x as isize + dx;
                    if nx < 0 || nx >= w_isize {
                        continue;
                    }
                    let x0 = x.saturating_sub(p);
                    let x1 = (x + p + 1).min(width);
                    let ssd = sat[sat_y1 + x1]
                        .wrapping_add(sat[sat_y0 + x0])
                        .wrapping_sub(sat[sat_y1 + x0])
                        .wrapping_sub(sat[sat_y0 + x1]);
                    let pos = ssd as f32 * lut_scale;
                    if pos >= lut_max_idx {
                        continue;
                    }
                    let weight = exp_lut[pos as usize];

                    let idx = row_idx + x;
                    let nidx = nrow_idx + nx as usize;
                    let sv = src_plane[idx] as f32;
                    let nv = src_plane[nidx] as f32;

                    sum_w[idx] += weight;
                    sum_v[idx] += weight * nv;
                    if weight > max_w[idx] {
                        max_w[idx] = weight;
                    }

                    sum_w[nidx] += weight;
                    sum_v[nidx] += weight * sv;
                    if weight > max_w[nidx] {
                        max_w[nidx] = weight;
                    }
                }
            }
        }
    }

    for ((((d, &s), &sw), &sv), &mw) in dst[..len]
        .iter_mut()
        .zip(src_plane.iter())
        .zip(sum_w.iter())
        .zip(sum_v.iter())
        .zip(max_w.iter())
    {
        let self_w = mw.max(1e-4);
        let tw = sw + self_w;
        let tv = sv + self_w * s as f32;
        *d = (tv / tw).round().clamp(0.0, 255.0) as u8;
    }

    true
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
    let mut scratch = NlmeansScratch::new();
    nlmeans_plane_u8_with_scratch(src, dst, width, height, params, &mut scratch)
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
