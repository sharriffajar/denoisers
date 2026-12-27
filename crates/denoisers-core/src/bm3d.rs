//! Lightweight block-matching 2D/3D shrink helper laying the foundation for BM3D.
//!
//! Provides 8x8 block matching, separable orthonormal DCT-II / IDCT-II with precomputed
//! basis tables (zero runtime trigonometry), and 1D Walsh-Hadamard collaborative
//! hard-thresholding along the group axis.

use std::sync::OnceLock;

/// Configuration for the lightweight BM3D foundation pass.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Bm3dParams {
    pub sigma: f64,
    pub max_matches: usize,
    pub search_radius: usize,
    pub threshold_factor: f64,
    pub step: usize,
}

impl Default for Bm3dParams {
    fn default() -> Self {
        Self {
            sigma: 10.0,
            max_matches: 8,
            search_radius: 8,
            threshold_factor: 2.7,
            step: 4,
        }
    }
}

/// Candidate block coordinate and squared-error distance to a reference block.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BlockMatch {
    pub x: usize,
    pub y: usize,
    pub dist: u64,
}

const BLOCK_SIDE: usize = 8;
const BLOCK_AREA: usize = BLOCK_SIDE * BLOCK_SIDE;

fn dct_basis() -> &'static [[f32; 8]; 8] {
    static BASIS: OnceLock<[[f32; 8]; 8]> = OnceLock::new();
    BASIS.get_or_init(|| {
        let scale0 = (1.0_f64 / 8.0).sqrt();
        let scalek = (2.0_f64 / 8.0).sqrt();
        let mut m = [[0.0f32; 8]; 8];
        for (k, row) in m.iter_mut().enumerate() {
            let s = if k == 0 { scale0 } else { scalek };
            for (n, slot) in row.iter_mut().enumerate() {
                let angle = std::f64::consts::PI * ((2 * n + 1) * k) as f64 / 16.0;
                *slot = (s * angle.cos()) as f32;
            }
        }
        m
    })
}

/// Compute the squared distance between two 8x8 blocks in `plane`.
#[inline(always)]
fn block_ssd_8x8(plane: &[u8], width: usize, x0: usize, y0: usize, x1: usize, y1: usize) -> u64 {
    let mut sum = 0u64;
    for dy in 0..BLOCK_SIDE {
        let r0 = (y0 + dy) * width + x0;
        let r1 = (y1 + dy) * width + x1;
        let s0 = &plane[r0..r0 + BLOCK_SIDE];
        let s1 = &plane[r1..r1 + BLOCK_SIDE];
        for (&a, &b) in s0.iter().zip(s1.iter()) {
            let d = a as i32 - b as i32;
            sum += (d * d) as u64;
        }
    }
    sum
}

/// Find the most similar 8x8 blocks within `params.search_radius` of `(ref_x, ref_y)`
/// using a caller-owned scratch vector to avoid per-block allocations.
fn find_similar_blocks_into(
    plane: &[u8],
    width: usize,
    height: usize,
    ref_x: usize,
    ref_y: usize,
    params: Bm3dParams,
    matches: &mut Vec<BlockMatch>,
) {
    matches.clear();
    if width < BLOCK_SIDE || height < BLOCK_SIDE || plane.len() < width * height {
        return;
    }
    let max_x = width - BLOCK_SIDE;
    let max_y = height - BLOCK_SIDE;
    let rx = ref_x.min(max_x);
    let ry = ref_y.min(max_y);

    let x_start = rx.saturating_sub(params.search_radius);
    let x_end = (rx + params.search_radius).min(max_x);
    let y_start = ry.saturating_sub(params.search_radius);
    let y_end = (ry + params.search_radius).min(max_y);

    for y in y_start..=y_end {
        for x in x_start..=x_end {
            let dist = if x == rx && y == ry {
                0
            } else {
                block_ssd_8x8(plane, width, rx, ry, x, y)
            };
            matches.push(BlockMatch { x, y, dist });
        }
    }

    let k = params.max_matches.max(1);
    if matches.len() > k {
        matches.select_nth_unstable_by_key(k - 1, |m| (m.dist, m.y, m.x));
        matches.truncate(k);
    }
    matches.sort_unstable_by_key(|m| (m.dist, m.y, m.x));
}

/// Find the most similar 8x8 blocks within `params.search_radius` of `(ref_x, ref_y)`.
///
/// The returned list always includes the reference block itself at index 0 (distance 0)
/// and is sorted by ascending squared distance, truncated to `params.max_matches`.
pub fn find_similar_blocks(
    plane: &[u8],
    width: usize,
    height: usize,
    ref_x: usize,
    ref_y: usize,
    params: Bm3dParams,
) -> Vec<BlockMatch> {
    let mut matches = Vec::new();
    find_similar_blocks_into(plane, width, height, ref_x, ref_y, params, &mut matches);
    matches
}

/// Forward 8-point orthonormal DCT-II using the precomputed basis matrix.
#[inline(always)]
fn dct8_1d(input: &[f32; 8], output: &mut [f32; 8], basis: &[[f32; 8]; 8]) {
    for (out, row) in output.iter_mut().zip(basis.iter()) {
        let mut sum = 0.0f32;
        for (&v, &c) in input.iter().zip(row.iter()) {
            sum += v * c;
        }
        *out = sum;
    }
}

/// Inverse 8-point orthonormal DCT-II using the transposed precomputed basis matrix.
#[inline(always)]
fn idct8_1d(input: &[f32; 8], output: &mut [f32; 8], basis: &[[f32; 8]; 8]) {
    for (n, out) in output.iter_mut().enumerate() {
        let mut sum = 0.0f32;
        for (&v, row) in input.iter().zip(basis.iter()) {
            sum += v * row[n];
        }
        *out = sum;
    }
}

fn dct2d_8x8(block: &mut [f32; BLOCK_AREA]) {
    let basis = dct_basis();
    let mut row_in = [0.0f32; 8];
    let mut row_out = [0.0f32; 8];
    for r in 0..8 {
        row_in.copy_from_slice(&block[r * 8..(r + 1) * 8]);
        dct8_1d(&row_in, &mut row_out, basis);
        block[r * 8..(r + 1) * 8].copy_from_slice(&row_out);
    }
    let mut col_in = [0.0f32; 8];
    let mut col_out = [0.0f32; 8];
    for c in 0..8 {
        for r in 0..8 {
            col_in[r] = block[r * 8 + c];
        }
        dct8_1d(&col_in, &mut col_out, basis);
        for r in 0..8 {
            block[r * 8 + c] = col_out[r];
        }
    }
}

fn idct2d_8x8(block: &mut [f32; BLOCK_AREA]) {
    let basis = dct_basis();
    let mut col_in = [0.0f32; 8];
    let mut col_out = [0.0f32; 8];
    for c in 0..8 {
        for r in 0..8 {
            col_in[r] = block[r * 8 + c];
        }
        idct8_1d(&col_in, &mut col_out, basis);
        for r in 0..8 {
            block[r * 8 + c] = col_out[r];
        }
    }
    let mut row_in = [0.0f32; 8];
    let mut row_out = [0.0f32; 8];
    for r in 0..8 {
        row_in.copy_from_slice(&block[r * 8..(r + 1) * 8]);
        idct8_1d(&row_in, &mut row_out, basis);
        block[r * 8..(r + 1) * 8].copy_from_slice(&row_out);
    }
}

/// Apply 1D in-place normalized Walsh-Hadamard transform (power-of-two lengths only).
fn wht_1d(vals: &mut [f32]) {
    let n = vals.len();
    if n < 2 || !n.is_power_of_two() {
        return;
    }
    let mut h = 1;
    while h < n {
        let mut i = 0;
        while i < n {
            for j in i..(i + h) {
                let x = vals[j];
                let y = vals[j + h];
                vals[j] = x + y;
                vals[j + h] = x - y;
            }
            i += h * 2;
        }
        h *= 2;
    }
    let norm = 1.0 / (n as f32).sqrt();
    for v in vals.iter_mut() {
        *v *= norm;
    }
}

/// Collaborative 3D hard-threshold shrinkage on a group of 8x8 blocks.
///
/// Transforms each block via 2D DCT-II, applies a 1D group-axis WHT (for power-of-two
/// group sizes), hard-thresholds coefficients below `threshold`, and transforms back.
/// Returns the number of nonzero retained coefficients.
pub fn hard_threshold_3d_group(blocks: &mut [[f32; BLOCK_AREA]], threshold: f32) -> usize {
    if blocks.is_empty() {
        return 0;
    }

    for b in blocks.iter_mut() {
        dct2d_8x8(b);
    }

    let group_len = blocks.len();
    let use_wht = group_len >= 2 && group_len.is_power_of_two();
    let mut z = vec![0.0f32; group_len];
    let mut nonzero = 0usize;

    for coeff_idx in 0..BLOCK_AREA {
        if use_wht {
            for (g, b) in blocks.iter().enumerate() {
                z[g] = b[coeff_idx];
            }
            wht_1d(&mut z);
            for (g, val) in z.iter_mut().enumerate() {
                if g == 0 && coeff_idx == 0 {
                    nonzero += 1;
                    continue;
                }
                if val.abs() < threshold {
                    *val = 0.0;
                } else {
                    nonzero += 1;
                }
            }
            wht_1d(&mut z);
            for (g, b) in blocks.iter_mut().enumerate() {
                b[coeff_idx] = z[g];
            }
        } else {
            for b in blocks.iter_mut() {
                if coeff_idx == 0 || b[coeff_idx].abs() >= threshold {
                    nonzero += 1;
                } else {
                    b[coeff_idx] = 0.0;
                }
            }
        }
    }

    for b in blocks.iter_mut() {
        idct2d_8x8(b);
    }

    nonzero.max(1)
}

/// Apply a lightweight BM3D basic-estimate hard-thresholding pass to an 8-bit plane.
pub fn bm3d_plane_u8(
    src: &[u8],
    dst: &mut [u8],
    width: usize,
    height: usize,
    params: Bm3dParams,
) -> bool {
    let len = match width.checked_mul(height) {
        Some(n) if n > 0 => n,
        _ => return false,
    };
    if src.len() < len || dst.len() < len {
        return false;
    }
    if width < BLOCK_SIDE || height < BLOCK_SIDE || params.sigma <= 0.0 {
        dst[..len].copy_from_slice(&src[..len]);
        return true;
    }

    let step = params.step.max(1);
    let threshold = (params.sigma * params.threshold_factor) as f32;
    let mut accum = vec![0.0f32; len];
    let mut weight = vec![0.0f32; len];
    let mut group: Vec<[f32; BLOCK_AREA]> = Vec::new();
    let mut matches: Vec<BlockMatch> = Vec::new();

    let max_x = width - BLOCK_SIDE;
    let max_y = height - BLOCK_SIDE;

    let mut y_coords: Vec<usize> = (0..=max_y).step_by(step).collect();
    if *y_coords.last().unwrap_or(&0) != max_y {
        y_coords.push(max_y);
    }
    let mut x_coords: Vec<usize> = (0..=max_x).step_by(step).collect();
    if *x_coords.last().unwrap_or(&0) != max_x {
        x_coords.push(max_x);
    }

    for &ry in &y_coords {
        for &rx in &x_coords {
            find_similar_blocks_into(src, width, height, rx, ry, params, &mut matches);
            let n = matches.len().next_power_of_two();
            let used = if n == matches.len() { n } else { n / 2 }.max(1);
            group.clear();
            for m in matches.iter().take(used) {
                let mut block = [0.0f32; BLOCK_AREA];
                for dy in 0..BLOCK_SIDE {
                    let row = (m.y + dy) * width + m.x;
                    for dx in 0..BLOCK_SIDE {
                        block[dy * BLOCK_SIDE + dx] = src[row + dx] as f32;
                    }
                }
                group.push(block);
            }

            let nz = hard_threshold_3d_group(&mut group, threshold);
            let gw = 1.0 / nz as f32;

            for (m, block) in matches.iter().take(used).zip(group.iter()) {
                for dy in 0..BLOCK_SIDE {
                    let row = (m.y + dy) * width + m.x;
                    for dx in 0..BLOCK_SIDE {
                        accum[row + dx] += gw * block[dy * BLOCK_SIDE + dx];
                        weight[row + dx] += gw;
                    }
                }
            }
        }
    }

    for i in 0..len {
        let v = if weight[i] > 0.0 {
            accum[i] / weight[i]
        } else {
            src[i] as f32
        };
        dst[i] = v.round().clamp(0.0, 255.0) as u8;
    }

    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::metrics::{add_deterministic_noise, psnr_u8};

    #[test]
    fn dct_roundtrip_preserves_block() {
        let mut block = [0.0f32; BLOCK_AREA];
        for (i, slot) in block.iter_mut().enumerate() {
            *slot = (i * 3) as f32;
        }
        let orig = block;
        dct2d_8x8(&mut block);
        idct2d_8x8(&mut block);
        for (a, b) in orig.iter().zip(block.iter()) {
            assert!((a - b).abs() < 1e-3, "{a} vs {b}");
        }
    }

    #[test]
    fn bm3d_foundation_reduces_noise() {
        let w = 48;
        let h = 48;
        let clean: Vec<u8> = (0..h)
            .flat_map(|_y| (0..w).map(move |x| if x < 24 { 90 } else { 170 }))
            .collect();
        let noisy = add_deterministic_noise(&clean, 10.0, 123);
        let mut out = vec![0u8; w * h];
        assert!(bm3d_plane_u8(&noisy, &mut out, w, h, Bm3dParams::default()));
        let p_noisy = psnr_u8(&clean, &noisy);
        let p_out = psnr_u8(&clean, &out);
        assert!(
            p_out > p_noisy + 3.0,
            "expected >3 dB gain, got noisy={p_noisy:.2} out={p_out:.2}"
        );
    }
}
