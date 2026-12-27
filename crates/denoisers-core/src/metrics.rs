//! Built-in quality metrics and deterministic noise helpers.

/// Mean squared error between two equal-length `u8` planes.
///
/// Returns `0.0` if slices are empty or differ in length.
pub fn mse_u8(a: &[u8], b: &[u8]) -> f64 {
    if a.is_empty() || a.len() != b.len() {
        return 0.0;
    }
    let sum: u64 = a
        .iter()
        .zip(b.iter())
        .map(|(&x, &y)| {
            let d = x as i64 - y as i64;
            (d * d) as u64
        })
        .sum();
    sum as f64 / a.len() as f64
}

/// Mean absolute error between two equal-length `u8` planes.
pub fn mae_u8(a: &[u8], b: &[u8]) -> f64 {
    if a.is_empty() || a.len() != b.len() {
        return 0.0;
    }
    let sum: u64 = a
        .iter()
        .zip(b.iter())
        .map(|(&x, &y)| (x as i64 - y as i64).unsigned_abs())
        .sum();
    sum as f64 / a.len() as f64
}

/// Peak signal-to-noise ratio (dB) between two equal-length `u8` planes.
///
/// Returns `f64::INFINITY` for identical planes.
pub fn psnr_u8(reference: &[u8], distorted: &[u8]) -> f64 {
    let mse = mse_u8(reference, distorted);
    if mse == 0.0 {
        return f64::INFINITY;
    }
    10.0 * ((255.0 * 255.0) / mse).log10()
}

/// Summary of denoising quality relative to a clean reference plane.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DenoiseMetrics {
    pub noisy_psnr_db: f64,
    pub denoised_psnr_db: f64,
    pub psnr_gain_db: f64,
    pub noisy_mae: f64,
    pub denoised_mae: f64,
    pub mae_reduction: f64,
}

/// Compute PSNR and MAE deltas between noisy and denoised planes against a clean reference.
pub fn noise_reduction_delta(reference: &[u8], noisy: &[u8], denoised: &[u8]) -> DenoiseMetrics {
    let noisy_psnr_db = psnr_u8(reference, noisy);
    let denoised_psnr_db = psnr_u8(reference, denoised);
    let noisy_mae = mae_u8(reference, noisy);
    let denoised_mae = mae_u8(reference, denoised);
    DenoiseMetrics {
        noisy_psnr_db,
        denoised_psnr_db,
        psnr_gain_db: denoised_psnr_db - noisy_psnr_db,
        noisy_mae,
        denoised_mae,
        mae_reduction: noisy_mae - denoised_mae,
    }
}

/// Add deterministic zero-mean Gaussian noise using xorshift64 + Box-Muller.
pub fn add_deterministic_noise(clean: &[u8], sigma: f64, seed: u64) -> Vec<u8> {
    if sigma <= 0.0 {
        return clean.to_vec();
    }
    let mut state = if seed == 0 { 0x9e37_79b9_7f4a_7c15 } else { seed };
    let mut next_u01 = || -> f64 {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        ((state >> 11) as f64 + 0.5) / ((1u64 << 53) as f64)
    };

    let mut out = Vec::with_capacity(clean.len());
    let mut i = 0;
    while i < clean.len() {
        let u1 = next_u01().max(1e-12);
        let u2 = next_u01();
        let mag = (-2.0 * u1.ln()).sqrt() * sigma;
        let z0 = mag * (std::f64::consts::TAU * u2).cos();
        let z1 = mag * (std::f64::consts::TAU * u2).sin();

        let v0 = (clean[i] as f64 + z0).round().clamp(0.0, 255.0) as u8;
        out.push(v0);
        i += 1;

        if i < clean.len() {
            let v1 = (clean[i] as f64 + z1).round().clamp(0.0, 255.0) as u8;
            out.push(v1);
            i += 1;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn identical_planes_have_infinite_psnr_and_zero_mae() {
        let data = vec![10, 50, 128, 250];
        assert_eq!(mse_u8(&data, &data), 0.0);
        assert_eq!(mae_u8(&data, &data), 0.0);
        assert!(psnr_u8(&data, &data).is_infinite());
    }

    #[test]
    fn deterministic_noise_matches_expected_sigma() {
        let clean = vec![128u8; 4096];
        let noisy = add_deterministic_noise(&clean, 10.0, 42);
        let mse = mse_u8(&clean, &noisy);
        let emp_sigma = mse.sqrt();
        assert!((emp_sigma - 10.0).abs() < 1.0, "emp_sigma={emp_sigma}");
        let psnr = psnr_u8(&clean, &noisy);
        assert!(psnr > 26.0 && psnr < 30.0, "psnr={psnr}");
    }
}
