//! Zero-dependency `wasm32-unknown-unknown` noisy-vs-denoised split-slider studio.

use std::sync::Mutex;

use denoisers_core::{
    add_deterministic_noise, hqdn3d_plane_u8, nlmeans_plane_u8, psnr_u8, NlmeansParams,
};

const MAX_W: usize = 320;
const MAX_H: usize = 200;
const MAX_RGBA: usize = MAX_W * MAX_H * 4;

struct StudioState {
    width: usize,
    height: usize,
    clean_y: Vec<u8>,
    noisy_y: Vec<u8>,
    denoised_y: Vec<u8>,
    noisy_rgba: Vec<u8>,
    denoised_rgba: Vec<u8>,
    noisy_psnr: f64,
    denoised_psnr: f64,
}

impl StudioState {
    fn new() -> Self {
        Self {
            width: 0,
            height: 0,
            clean_y: Vec::new(),
            noisy_y: Vec::new(),
            denoised_y: Vec::new(),
            noisy_rgba: vec![0u8; MAX_RGBA],
            denoised_rgba: vec![0u8; MAX_RGBA],
            noisy_psnr: 0.0,
            denoised_psnr: 0.0,
        }
    }
}

static STATE: Mutex<Option<StudioState>> = Mutex::new(None);

fn with_state<R>(f: impl FnOnce(&mut StudioState) -> R) -> R {
    let mut guard = STATE.lock().unwrap_or_else(|e| e.into_inner());
    if guard.is_none() {
        *guard = Some(StudioState::new());
    }
    f(guard.as_mut().unwrap())
}

fn build_scene_luma(width: usize, height: usize) -> Vec<u8> {
    let mut out = vec![0u8; width * height];
    for y in 0..height {
        for x in 0..width {
            let fx = x as f64 / width as f64;
            let fy = y as f64 / height as f64;

            // Smooth atmospheric gradient.
            let mut v = 22.0 + 135.0 * fx * 0.75 + 75.0 * fy * 0.65;

            // High-contrast geometric studio card.
            if (0.12..0.44).contains(&fx) && (0.18..0.76).contains(&fy) {
                v = 195.0 - 45.0 * (fy - 0.18) / 0.58;
                if (0.16..0.40).contains(&fx) && (0.24..0.42).contains(&fy) {
                    v = 48.0;
                }
                if (0.16..0.40).contains(&fx) && (0.50..0.58).contains(&fy) {
                    v = 232.0;
                }
            }

            // Concentric radial zone plate (tests edge/detail preservation).
            let dx = fx - 0.72;
            let dy = (fy - 0.48) * (height as f64 / width as f64);
            let dist = (dx * dx + dy * dy).sqrt();
            if dist < 0.24 {
                let ring = (dist * 90.0).cos() * 48.0;
                v = 132.0 + ring;
            }

            // Fine vertical calibration bars at bottom right.
            if (0.54..0.92).contains(&fx) && (0.78..0.90).contains(&fy) {
                let bar = ((fx - 0.54) * 52.0) as usize;
                v = if bar % 2 == 0 { 225.0 } else { 32.0 };
            }

            out[y * width + x] = v.round().clamp(0.0, 255.0) as u8;
        }
    }
    out
}

fn luma_to_tinted_rgba(luma: &[u8], out: &mut [u8], width: usize, height: usize, warm_tint: bool) {
    let n = width * height;
    for (i, &val) in luma.iter().enumerate().take(n) {
        let y = val as f32;
        let base = i * 4;
        if warm_tint {
            out[base] = (y * 1.02).clamp(0.0, 255.0) as u8;
            out[base + 1] = (y * 0.99).clamp(0.0, 255.0) as u8;
            out[base + 2] = (y * 0.96).clamp(0.0, 255.0) as u8;
        } else {
            out[base] = (y * 0.96).clamp(0.0, 255.0) as u8;
            out[base + 1] = (y * 1.00).clamp(0.0, 255.0) as u8;
            out[base + 2] = (y * 1.05).clamp(0.0, 255.0) as u8;
        }
        out[base + 3] = 255;
    }
}

/// Render the synthetic noisy scene and run the selected denoiser.
///
/// `mode`: `0` = `hqdn3d`, `1` = `nlmeans`.
/// Returns `0` on success, `-1` on invalid dimensions.
#[no_mangle]
pub extern "C" fn studio_render(
    width: usize,
    height: usize,
    noise_sigma: f64,
    strength: f64,
    mode: u32,
) -> i32 {
    if width == 0 || height == 0 || width > MAX_W || height > MAX_H {
        return -1;
    }
    with_state(|st| {
        if st.width != width || st.height != height || st.clean_y.len() != width * height {
            st.width = width;
            st.height = height;
            st.clean_y = build_scene_luma(width, height);
            st.denoised_y = vec![0u8; width * height];
        }

        let sigma = noise_sigma.clamp(0.0, 40.0);
        st.noisy_y = add_deterministic_noise(&st.clean_y, sigma, 2026);

        if mode == 1 {
            let params = NlmeansParams {
                strength: strength.clamp(0.0, 5.0),
                patch_radius: 2,
                research_radius: 3,
            };
            nlmeans_plane_u8(&st.noisy_y, &mut st.denoised_y, width, height, params);
        } else {
            let spatial = strength.clamp(0.0, 60.0);
            let temporal = (spatial * 1.5).clamp(0.0, 80.0);
            hqdn3d_plane_u8(&st.noisy_y, &mut st.denoised_y, width, height, spatial, temporal);
        }

        st.noisy_psnr = psnr_u8(&st.clean_y, &st.noisy_y);
        st.denoised_psnr = psnr_u8(&st.clean_y, &st.denoised_y);

        luma_to_tinted_rgba(&st.noisy_y, &mut st.noisy_rgba, width, height, true);
        luma_to_tinted_rgba(&st.denoised_y, &mut st.denoised_rgba, width, height, false);
        0
    })
}

#[no_mangle]
pub extern "C" fn studio_noisy_ptr() -> *const u8 {
    with_state(|st| st.noisy_rgba.as_ptr())
}

#[no_mangle]
pub extern "C" fn studio_denoised_ptr() -> *const u8 {
    with_state(|st| st.denoised_rgba.as_ptr())
}

#[no_mangle]
pub extern "C" fn studio_noisy_psnr() -> f64 {
    with_state(|st| st.noisy_psnr)
}

#[no_mangle]
pub extern "C" fn studio_denoised_psnr() -> f64 {
    with_state(|st| st.denoised_psnr)
}

#[no_mangle]
pub extern "C" fn studio_psnr_gain() -> f64 {
    with_state(|st| st.denoised_psnr - st.noisy_psnr)
}
