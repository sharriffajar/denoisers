# Design: denoisers

## 1. Objective

Pure-Rust and wgpu GPU-accelerated video denoiser targeting hqdn3d, nlmeans integral-image acceleration, and BM3D block-matching parity.

Target surface: `libavfilter/vf_hqdn3d.c, vf_nlmeans.c, vf_bm3d.c` (FFmpeg map node `flt-denoise`).

## 2. What It Eliminates

Massive single-threaded CPU stalls caused by nlmeans and bm3d in FFmpeg.

## 3. Architecture

4-crate workspace matching NVM Lab drop-in conventions:

1. `denoisers-core`: pure-Rust engine with `#![forbid(unsafe_code)]`.
2. `denoisers`: idiomatic safe Rust facade crate.
3. `denoisers-capi`: quarantined C ABI layer exporting locked `libdenoisers.so.0` symbols with `catch_unwind`.
4. `denoisers-diff-test`: differential parity & throughput benchmark runner against system reference binaries/libraries.

## 4. Verification Criteria

- Unit tests green across all crates.
- Zero `unsafe` outside `denoisers-capi`.
- Differential parity verified against system FFmpeg / C library.
- Clean `DT_NEEDED` without unnecessary C++ or OpenMP runtime libraries.
