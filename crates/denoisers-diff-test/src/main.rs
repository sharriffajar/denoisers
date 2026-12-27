//! Differential parity, realistic corpus, and throughput harness for `denoisers`.
//!
//! Targets FFmpeg `libavfilter/vf_hqdn3d.c`, `vf_nlmeans.c`, and `vf_bm3d.c`.

use std::io::Write;
use std::path::Path;
use std::process::{Command, Stdio};
use std::time::Instant;

use denoisers_core::{
    add_deterministic_noise, bm3d_plane_u8, mae_u8, nlmeans_plane_u8_with_scratch,
    noise_reduction_delta, psnr_u8, Bm3dParams, Hqdn3dFilter, Hqdn3dParams, NlmeansParams,
    NlmeansScratch, PlaneKind,
};

fn add_salt_and_pepper_noise(clean: &[u8], density: f64, seed: u64) -> Vec<u8> {
    let mut state = if seed == 0 { 0x517c_c1b7_2722_0a95 } else { seed };
    let mut next_u01 = || -> f64 {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        ((state >> 11) as f64) / ((1u64 << 53) as f64)
    };
    clean
        .iter()
        .map(|&v| {
            let r = next_u01();
            if r < density * 0.5 {
                0
            } else if r < density {
                255
            } else {
                v
            }
        })
        .collect()
}

fn generate_ffmpeg_lavfi(
    lavfi: &str,
    width: usize,
    height: usize,
    frames: usize,
) -> Result<Vec<Vec<u8>>, String> {
    let out = Command::new("ffmpeg")
        .args([
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            lavfi,
            "-frames:v",
            &frames.to_string(),
            "-f",
            "rawvideo",
            "-pix_fmt",
            "gray",
            "pipe:1",
        ])
        .output()
        .map_err(|e| format!("ffmpeg lavfi spawn failed: {e}"))?;
    if !out.status.success() {
        return Err(String::from_utf8_lossy(&out.stderr).into_owned());
    }
    let plane = width * height;
    Ok(out
        .stdout
        .chunks_exact(plane)
        .take(frames)
        .map(|c| c.to_vec())
        .collect())
}

fn decode_real_clip(
    path: &str,
    width: usize,
    height: usize,
    frames: usize,
) -> Result<Vec<Vec<u8>>, String> {
    let scale = format!("scale={width}:{height}");
    let out = Command::new("ffmpeg")
        .args([
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            path,
            "-vf",
            &scale,
            "-frames:v",
            &frames.to_string(),
            "-f",
            "rawvideo",
            "-pix_fmt",
            "gray",
            "pipe:1",
        ])
        .output()
        .map_err(|e| format!("ffmpeg decode spawn failed: {e}"))?;
    if !out.status.success() {
        return Err(String::from_utf8_lossy(&out.stderr).into_owned());
    }
    let plane = width * height;
    Ok(out
        .stdout
        .chunks_exact(plane)
        .take(frames)
        .map(|c| c.to_vec())
        .collect())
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
    let frames: Vec<Vec<u8>> = output
        .stdout
        .chunks_exact(plane_len)
        .map(|c| c.to_vec())
        .collect();
    if frames.len() != input_frames.len() {
        return Err(format!(
            "expected {} frames from ffmpeg, got {}",
            input_frames.len(),
            frames.len()
        ));
    }
    Ok(frames)
}

fn mean_interframe_mae(seq: &[Vec<u8>]) -> f64 {
    if seq.len() < 2 {
        return 0.0;
    }
    let mut total = 0.0;
    for pair in seq.windows(2) {
        total += mae_u8(&pair[0], &pair[1]);
    }
    total / (seq.len() - 1) as f64
}

fn run_corpus_case(
    name: &str,
    clean_seq: &[Vec<u8>],
    width: usize,
    height: usize,
    sigma: f64,
    salt_pepper: f64,
) {
    let noisy_seq: Vec<Vec<u8>> = clean_seq
        .iter()
        .enumerate()
        .map(|(i, frame)| {
            let g = add_deterministic_noise(frame, sigma, 3000 + i as u64 * 17);
            if salt_pepper > 0.0 {
                add_salt_and_pepper_noise(&g, salt_pepper, 9000 + i as u64 * 31)
            } else {
                g
            }
        })
        .collect();

    let mut hq_filter = Hqdn3dFilter::new(Hqdn3dParams::default());
    let mut rust_hq_seq = Vec::with_capacity(noisy_seq.len());
    for noisy in &noisy_seq {
        let mut out = vec![0u8; width * height];
        hq_filter.process_plane_u8(noisy, &mut out, width, height, PlaneKind::Luma);
        rust_hq_seq.push(out);
    }

    let last = noisy_seq.len() - 1;
    let rust_m = noise_reduction_delta(&clean_seq[last], &noisy_seq[last], &rust_hq_seq[last]);
    let stab_noisy = mean_interframe_mae(&noisy_seq);
    let stab_rust = mean_interframe_mae(&rust_hq_seq);

    let ff_line = match run_ffmpeg_raw_gray_filter(&noisy_seq, width, height, "hqdn3d=4:3:6:4.5") {
        Ok(ff_seq) => {
            let parity_psnr = psnr_u8(&ff_seq[last], &rust_hq_seq[last]);
            let parity_mae = mae_u8(&ff_seq[last], &rust_hq_seq[last]);
            format!("parity {parity_psnr:5.2} dB / MAE {parity_mae:.2}")
        }
        Err(e) => format!("ffmpeg skipped ({e})"),
    };

    let nl_w = width.min(160);
    let nl_h = height.min(120);
    let nl_crop = |frame: &[u8]| -> Vec<u8> {
        let mut out = Vec::with_capacity(nl_w * nl_h);
        for y in 0..nl_h {
            out.extend_from_slice(&frame[y * width..y * width + nl_w]);
        }
        out
    };
    let nl_clean = nl_crop(&clean_seq[0]);
    let nl_noisy = nl_crop(&noisy_seq[0]);
    let mut nl_rust = vec![0u8; nl_w * nl_h];
    let mut scratch = NlmeansScratch::new();
    let strength = (sigma / 10.0).max(0.8);
    nlmeans_plane_u8_with_scratch(
        &nl_noisy,
        &mut nl_rust,
        nl_w,
        nl_h,
        NlmeansParams {
            strength,
            patch_radius: 2,
            research_radius: 4,
        },
        &mut scratch,
    );
    let nl_gain = psnr_u8(&nl_clean, &nl_rust) - psnr_u8(&nl_clean, &nl_noisy);

    println!(
        "  {name:<24} sigma={sigma:4.1} sp={salt_pepper:.2} | hqdn3d: {np:5.2}->{dp:5.2} dB ({gain:+5.2}), {ff_line} | stab {stab_noisy:.2}->{stab_rust:.2} | nlmeans: {nl_gain:+5.2} dB",
        np = rust_m.noisy_psnr_db,
        dp = rust_m.denoised_psnr_db,
        gain = rust_m.psnr_gain_db,
    );
}

fn bench_hqdn3d(width: usize, height: usize, frames: usize) -> (f64, f64) {
    let clean: Vec<u8> = (0..(width * height)).map(|i| (i % 251) as u8).collect();
    let noisy = add_deterministic_noise(&clean, 10.0, 999);
    let mut dst = vec![0u8; width * height];
    let mut filter = Hqdn3dFilter::new(Hqdn3dParams::default());

    let start = Instant::now();
    for _ in 0..frames {
        filter.process_plane_u8(&noisy, &mut dst, width, height, PlaneKind::Luma);
    }
    let elapsed = start.elapsed().as_secs_f64();
    (frames as f64 / elapsed, (elapsed / frames as f64) * 1000.0)
}

fn main() {
    println!(
        "denoisers Phase 2/3 corpus & optimization harness (map node: {})",
        denoisers_core::MAP_ID
    );
    println!("Target FFmpeg surface: libavfilter/vf_hqdn3d.c, vf_nlmeans.c, vf_bm3d.c\n");

    let cw = 256;
    let ch = 192;
    let frames = 8;

    println!("[corpus] multi-frame sequences ({cw}x{ch} x{frames} frames):");
    if let Ok(seq) = generate_ffmpeg_lavfi(
        &format!("mandelbrot=size={cw}x{ch}:rate=30"),
        cw,
        ch,
        frames,
    ) {
        run_corpus_case("mandelbrot (gauss 6)", &seq, cw, ch, 6.0, 0.0);
        run_corpus_case("mandelbrot (gauss 12)", &seq, cw, ch, 12.0, 0.0);
        run_corpus_case("mandelbrot (gauss 20)", &seq, cw, ch, 20.0, 0.0);
        run_corpus_case("mandelbrot (g10+sp2%)", &seq, cw, ch, 10.0, 0.02);
    }
    if let Ok(seq) = generate_ffmpeg_lavfi(
        &format!("testsrc2=size={cw}x{ch}:rate=30"),
        cw,
        ch,
        frames,
    ) {
        run_corpus_case("testsrc2 (gauss 10)", &seq, cw, ch, 10.0, 0.0);
        run_corpus_case("testsrc2 (g10+sp2%)", &seq, cw, ch, 10.0, 0.02);
    }
    if let Ok(seq) = generate_ffmpeg_lavfi(
        &format!("gradients=size={cw}x{ch}:rate=30"),
        cw,
        ch,
        frames,
    ) {
        run_corpus_case("gradients (gauss 12)", &seq, cw, ch, 12.0, 0.0);
    }

    let real_clip = "/root/subass-rs/fixtures/sample.mp4";
    if Path::new(real_clip).exists() {
        if let Ok(seq) = decode_real_clip(real_clip, cw, ch, frames) {
            if seq.len() >= 2 {
                run_corpus_case("sample.mp4 (gauss 12)", &seq, cw, ch, 12.0, 0.0);
            }
        }
    }

    // Direct nlmeans parity check vs FFmpeg at matched h=10.0.
    if let Ok(seq) = generate_ffmpeg_lavfi("testsrc2=size=128x96:rate=30", 128, 96, 1) {
        let clean = &seq[0];
        let noisy = add_deterministic_noise(clean, 10.0, 2026);
        let mut rust_nl = vec![0u8; 128 * 96];
        let mut scratch = NlmeansScratch::new();
        let t0 = Instant::now();
        nlmeans_plane_u8_with_scratch(
            &noisy,
            &mut rust_nl,
            128,
            96,
            NlmeansParams {
                strength: 1.0,
                patch_radius: 2,
                research_radius: 4,
            },
            &mut scratch,
        );
        let nl_ms = t0.elapsed().as_secs_f64() * 1000.0;
        if let Ok(ff_nl) = run_ffmpeg_raw_gray_filter(
            std::slice::from_ref(&noisy),
            128,
            96,
            "nlmeans=s=10.0:p=5:r=9",
        ) {
            println!(
                "\n[nlmeans parity] testsrc2 128x96 (h=10.0 p=5 r=9, rust={nl_ms:.1} ms): rust={:.2} dB vs ffmpeg={:.2} dB | parity={:.2} dB / MAE={:.2}",
                psnr_u8(clean, &rust_nl),
                psnr_u8(clean, &ff_nl[0]),
                psnr_u8(&ff_nl[0], &rust_nl),
                mae_u8(&ff_nl[0], &rust_nl)
            );
        }
    }

    // Throughput benchmarks.
    println!("\n[throughput] hqdn3d single-threaded CPU:");
    let (fps_720, ms_720) = bench_hqdn3d(1280, 720, 40);
    println!("  720p  (1280x720):  {:7.1} FPS  ({:.2} ms/frame)", fps_720, ms_720);
    let (fps_1080, ms_1080) = bench_hqdn3d(1920, 1080, 30);
    println!("  1080p (1920x1080): {:7.1} FPS  ({:.2} ms/frame)", fps_1080, ms_1080);

    let (nw, nh) = (640, 360);
    let nl_src = add_deterministic_noise(&vec![128u8; nw * nh], 10.0, 77);
    let mut nl_dst = vec![0u8; nw * nh];
    let mut scratch = NlmeansScratch::new();
    let nl_params = NlmeansParams {
        strength: 1.5,
        patch_radius: 2,
        research_radius: 4,
    };
    // Warm up scratch buffers once.
    nlmeans_plane_u8_with_scratch(&nl_src, &mut nl_dst, nw, nh, nl_params, &mut scratch);
    let nl_frames = 3;
    let t0 = Instant::now();
    for _ in 0..nl_frames {
        nlmeans_plane_u8_with_scratch(&nl_src, &mut nl_dst, nw, nh, nl_params, &mut scratch);
    }
    let nl_ms = (t0.elapsed().as_secs_f64() / nl_frames as f64) * 1000.0;
    println!("\n[throughput] nlmeans single-threaded CPU (reused scratch):");
    println!("  360p  (640x360):   {:7.2} FPS  ({:.1} ms/frame)", 1000.0 / nl_ms, nl_ms);

    let (bw, bh) = (128, 96);
    let bm_src = add_deterministic_noise(&vec![128u8; bw * bh], 10.0, 55);
    let mut bm_dst = vec![0u8; bw * bh];
    let t1 = Instant::now();
    bm3d_plane_u8(&bm_src, &mut bm_dst, bw, bh, Bm3dParams::default());
    let bm_ms = t1.elapsed().as_secs_f64() * 1000.0;
    println!("\n[throughput] bm3d foundation single-threaded CPU:");
    println!("  128x96:            {:7.2} FPS  ({:.1} ms/frame)", 1000.0 / bm_ms, bm_ms);
}
