//! Differential parity & throughput harness comparing `denoisers` against FFmpeg.
//!
//! Targets FFmpeg `libavfilter/vf_hqdn3d.c` and `libavfilter/vf_nlmeans.c`.

use std::io::Write;
use std::process::{Command, Stdio};
use std::time::Instant;

use denoisers_core::{
    add_deterministic_noise, mae_u8, nlmeans_plane_u8, noise_reduction_delta, psnr_u8,
    Hqdn3dFilter, Hqdn3dParams, NlmeansParams, PlaneKind,
};

fn build_synthetic_plane(width: usize, height: usize) -> Vec<u8> {
    let mut out = vec![0u8; width * height];
    for y in 0..height {
        for x in 0..width {
            let fx = x as f64 / width as f64;
            let fy = y as f64 / height as f64;
            let grad = 35.0 + 110.0 * fx + 55.0 * fy;
            let rect = if (0.2..0.5).contains(&fx) && (0.2..0.6).contains(&fy) {
                40.0
            } else {
                0.0
            };
            let cx = fx - 0.72;
            let cy = fy - 0.52;
            let ring = (((cx * cx + cy * cy).sqrt() * 28.0).sin() * 24.0) * if cx * cx + cy * cy < 0.08 { 1.0 } else { 0.0 };
            out[y * width + x] = (grad + rect + ring).round().clamp(0.0, 255.0) as u8;
        }
    }
    out
}

fn run_ffmpeg_raw_gray_filter(
    input_frames: &[Vec<u8>],
    width: usize,
    height: usize,
    vf: &str,
) -> Result<Vec<Vec<u8>>, String> {
    let size = format!("{width}x{height}");
    let mut child = Command::new("ffmpeg")
        .args([
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "gray",
            "-s",
            &size,
            "-r",
            "30",
            "-i",
            "pipe:0",
            "-vf",
            vf,
            "-f",
            "rawvideo",
            "-pix_fmt",
            "gray",
            "pipe:1",
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("failed to spawn ffmpeg: {e}"))?;

    if let Some(mut stdin) = child.stdin.take() {
        for frame in input_frames {
            stdin
                .write_all(frame)
                .map_err(|e| format!("failed to write frame to ffmpeg: {e}"))?;
        }
    }

    let output = child
        .wait_with_output()
        .map_err(|e| format!("failed waiting on ffmpeg: {e}"))?;
    if !output.status.success() {
        return Err(format!(
            "ffmpeg failed ({}): {}",
            output.status,
            String::from_utf8_lossy(&output.stderr)
        ));
    }

    let plane_len = width * height;
    let mut frames = Vec::with_capacity(input_frames.len());
    for chunk in output.stdout.chunks_exact(plane_len) {
        frames.push(chunk.to_vec());
    }
    if frames.len() != input_frames.len() {
        return Err(format!(
            "expected {} frames from ffmpeg, got {}",
            input_frames.len(),
            frames.len()
        ));
    }
    Ok(frames)
}

fn bench_hqdn3d(width: usize, height: usize, frames: usize) -> (f64, f64) {
    let plane = build_synthetic_plane(width, height);
    let noisy = add_deterministic_noise(&plane, 10.0, 999);
    let mut dst = vec![0u8; width * height];
    let mut filter = Hqdn3dFilter::new(Hqdn3dParams::default());

    let start = Instant::now();
    for _ in 0..frames {
        filter.process_plane_u8(&noisy, &mut dst, width, height, PlaneKind::Luma);
    }
    let elapsed = start.elapsed().as_secs_f64();
    let fps = frames as f64 / elapsed;
    (fps, (elapsed / frames as f64) * 1000.0)
}

fn main() {
    println!(
        "denoisers differential harness (map node: {})",
        denoisers_core::MAP_ID
    );
    println!("Target FFmpeg surface: libavfilter/vf_hqdn3d.c, vf_nlmeans.c, vf_bm3d.c\n");

    let w = 256;
    let h = 192;
    let num_frames = 8;
    let clean = build_synthetic_plane(w, h);
    let noisy_seq: Vec<Vec<u8>> = (0..num_frames)
        .map(|i| add_deterministic_noise(&clean, 10.0, 1000 + i as u64))
        .collect();

    // --- 1. hqdn3d differential parity ---
    let mut hq_filter = Hqdn3dFilter::new(Hqdn3dParams::new_default_compat());
    let mut rust_hq_frames = Vec::with_capacity(num_frames);
    for noisy in &noisy_seq {
        let mut out = vec![0u8; w * h];
        hq_filter.process_plane_u8(noisy, &mut out, w, h, PlaneKind::Luma);
        rust_hq_frames.push(out);
    }

    let ff_hq = run_ffmpeg_raw_gray_filter(&noisy_seq, w, h, "hqdn3d=4:3:6:4.5");
    match ff_hq {
        Ok(ff_frames) => {
            let last = num_frames - 1;
            let rust_m = noise_reduction_delta(&clean, &noisy_seq[last], &rust_hq_frames[last]);
            let ff_m = noise_reduction_delta(&clean, &noisy_seq[last], &ff_frames[last]);
            let parity_psnr = psnr_u8(&ff_frames[last], &rust_hq_frames[last]);
            let parity_mae = mae_u8(&ff_frames[last], &rust_hq_frames[last]);

            println!("[hqdn3d] {w}x{h} x{num_frames} frames (sigma=10.0, params=4:3:6:4.5)");
            println!(
                "  noisy vs clean:     PSNR {:6.2} dB  MAE {:5.2}",
                rust_m.noisy_psnr_db, rust_m.noisy_mae
            );
            println!(
                "  denoisers vs clean: PSNR {:6.2} dB  gain {:+5.2} dB  MAE {:5.2}",
                rust_m.denoised_psnr_db, rust_m.psnr_gain_db, rust_m.denoised_mae
            );
            println!(
                "  ffmpeg vs clean:    PSNR {:6.2} dB  gain {:+5.2} dB  MAE {:5.2}",
                ff_m.denoised_psnr_db, ff_m.psnr_gain_db, ff_m.denoised_mae
            );
            println!(
                "  denoisers vs ffmpeg parity: PSNR {:6.2} dB  MAE {:5.2}",
                parity_psnr, parity_mae
            );
        }
        Err(e) => {
            println!("[hqdn3d] skipped FFmpeg parity check: {e}");
        }
    }

    // --- 2. nlmeans differential parity ---
    let nw = 128;
    let nh = 96;
    let n_clean = build_synthetic_plane(nw, nh);
    let n_noisy = add_deterministic_noise(&n_clean, 10.0, 2026);
    let mut n_rust = vec![0u8; nw * nh];
    let nl_params = NlmeansParams {
        strength: 1.0,
        patch_radius: 2,
        research_radius: 4,
    };
    let nl_start = Instant::now();
    nlmeans_plane_u8(&n_noisy, &mut n_rust, nw, nh, nl_params);
    let nl_ms = nl_start.elapsed().as_secs_f64() * 1000.0;

    let ff_nl = run_ffmpeg_raw_gray_filter(
        std::slice::from_ref(&n_noisy),
        nw,
        nh,
        "nlmeans=s=10.0:p=5:r=9",
    );
    match ff_nl {
        Ok(ff_frames) => {
            let rust_m = noise_reduction_delta(&n_clean, &n_noisy, &n_rust);
            let ff_m = noise_reduction_delta(&n_clean, &n_noisy, &ff_frames[0]);
            let parity_psnr = psnr_u8(&ff_frames[0], &n_rust);
            let parity_mae = mae_u8(&ff_frames[0], &n_rust);

            println!("\n[nlmeans] {nw}x{nh} single frame (sigma=10.0, h=10.0 p=5 r=9, rust={nl_ms:.1} ms)");
            println!(
                "  noisy vs clean:     PSNR {:6.2} dB  MAE {:5.2}",
                rust_m.noisy_psnr_db, rust_m.noisy_mae
            );
            println!(
                "  denoisers vs clean: PSNR {:6.2} dB  gain {:+5.2} dB  MAE {:5.2}",
                rust_m.denoised_psnr_db, rust_m.psnr_gain_db, rust_m.denoised_mae
            );
            println!(
                "  ffmpeg vs clean:    PSNR {:6.2} dB  gain {:+5.2} dB  MAE {:5.2}",
                ff_m.denoised_psnr_db, ff_m.psnr_gain_db, ff_m.denoised_mae
            );
            println!(
                "  denoisers vs ffmpeg parity: PSNR {:6.2} dB  MAE {:5.2}",
                parity_psnr, parity_mae
            );
        }
        Err(e) => {
            println!("\n[nlmeans] skipped FFmpeg parity check: {e}");
        }
    }

    // --- 3. CPU throughput benchmark ---
    println!("\n[throughput] hqdn3d single-threaded CPU:");
    let (fps_720, ms_720) = bench_hqdn3d(1280, 720, 30);
    println!("  720p  (1280x720):  {:7.1} FPS  ({:.2} ms/frame)", fps_720, ms_720);
    let (fps_1080, ms_1080) = bench_hqdn3d(1920, 1080, 20);
    println!("  1080p (1920x1080): {:7.1} FPS  ({:.2} ms/frame)", fps_1080, ms_1080);

    let (nw_b, nh_b) = (640, 360);
    let nl_bench_src = add_deterministic_noise(&build_synthetic_plane(nw_b, nh_b), 10.0, 77);
    let mut nl_bench_dst = vec![0u8; nw_b * nh_b];
    let t0 = Instant::now();
    nlmeans_plane_u8(
        &nl_bench_src,
        &mut nl_bench_dst,
        nw_b,
        nh_b,
        NlmeansParams {
            strength: 1.5,
            patch_radius: 2,
            research_radius: 4,
        },
    );
    let nl_360_ms = t0.elapsed().as_secs_f64() * 1000.0;
    println!("\n[throughput] nlmeans single-threaded CPU:");
    println!(
        "  360p  (640x360):   {:7.2} FPS  ({:.1} ms/frame)",
        1000.0 / nl_360_ms,
        nl_360_ms
    );
}

trait Hqdn3dCompat {
    fn new_default_compat() -> Self;
}

impl Hqdn3dCompat for Hqdn3dParams {
    fn new_default_compat() -> Self {
        Self::default()
    }
}
