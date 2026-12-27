# denoisers

**Pure-Rust & wgpu Temporal Video Denoising (hqdn3d / nlmeans / bm3d)**

Pure-Rust video denoiser targeting FFmpeg `hqdn3d`, integral-image accelerated `nlmeans`, and BM3D block-matching 3D collaborative shrinkage parity.

- **FFmpeg Map Target:** `flt-denoise` (`libavfilter/vf_hqdn3d.c, vf_nlmeans.c, vf_bm3d.c`)
- **Target SONAME:** `libdenoisers.so.0`
- **Design Doc:** [docs/designs/denoisers_pure_rust_engine.md](docs/designs/denoisers_pure_rust_engine.md)
- **Roadmap:** [docs/ROADMAP.md](docs/ROADMAP.md)
- **Locked ABI Symbols:** [docs/abi_symbols_lock.txt](docs/abi_symbols_lock.txt)
- **License:** Dual-licensed under MIT or Apache-2.0.

## Workspace Structure

- **`crates/denoisers`**: Public safe Rust facade crate (`#![forbid(unsafe_code)]`).
- **`crates/denoisers-core`**: Zero-dependency pure-Rust engine (`#![forbid(unsafe_code)]`) implementing `hqdn3d`, integral-image `nlmeans` (with reusable `NlmeansScratch`), BM3D block-matching 2D/3D shrink helpers (precomputed DCT-II basis), and PSNR/MAE metrics.
- **`crates/denoisers-capi`**: Quarantined C ABI layer (`cdylib` + `rlib`, `SONAME libdenoisers.so.0`). All `unsafe` code is isolated here with `catch_unwind` and null-pointer guards.
- **`crates/denoisers-diff-test`**: Dev-only differential parity, multi-clip corpus, and throughput harness against system FFmpeg.
- **`crates/denoisers-web` & `web/`**: Zero-dependency `wasm32-unknown-unknown` noisy-vs-denoised split-slider studio (`web/denoisers_web.wasm`, 55 KB).

## Phase 2 & 3 Corpus Parity & Stability (FFmpeg 6.1.1)

Measured across multi-frame sequences (`256x192` x8 frames) with Gaussian noise (`sigma=6, 10, 12, 20`) and 2% salt-and-pepper impulse noise:

| Sequence | Noise | `hqdn3d` PSNR (Noisy -> Out) | `hqdn3d` vs FFmpeg | Inter-frame MAE (Noisy -> Out) | `nlmeans` Gain |
| --- | --- | --- | --- | --- | --- |
| `mandelbrot` | Gaussian 6.0 | 32.55 -> 33.72 dB (+1.18) | 66.26 dB / MAE 0.02 | 7.80 -> 6.09 | +6.49 dB |
| `mandelbrot` | Gaussian 12.0 | 26.53 -> 26.74 dB (+0.21) | 67.76 dB / MAE 0.01 | 14.34 -> 13.39 | +7.54 dB |
| `mandelbrot` | Gaussian 20.0 | 22.10 -> 22.15 dB (+0.05) | 69.71 dB / MAE 0.01 | 23.17 -> 22.62 | +8.24 dB |
| `mandelbrot` | G10 + S&P 2% | 21.50 -> 21.57 dB (+0.07) | 67.58 dB / MAE 0.01 | 16.68 -> 15.59 | +2.17 dB |
| `testsrc2` | Gaussian 10.0 | 28.13 -> 28.48 dB (+0.36) | 67.56 dB / MAE 0.01 | 13.31 -> 12.17 | +8.50 dB |
| `testsrc2` | G10 + S&P 2% | 21.16 -> 21.23 dB (+0.07) | 67.75 dB / MAE 0.01 | 17.83 -> 16.74 | +0.98 dB |
| `gradients` | Gaussian 12.0 | 26.53 -> 26.76 dB (+0.23) | 68.01 dB / MAE 0.01 | 13.54 -> 12.54 | +15.92 dB |
| `sample.mp4` | Gaussian 12.0 | 26.54 -> 26.76 dB (+0.23) | 68.16 dB / MAE 0.01 | 13.54 -> 12.54 | +15.87 dB |

Direct `nlmeans` parity on `testsrc2` `128x96` (`h=10.0 p=5 r=9`, **9.3 ms**): `denoisers` **34.09 dB** vs FFmpeg **33.56 dB** (**39.38 dB PSNR / 1.44 MAE** parity).

## Optimization Pass: Before vs After (Single-Threaded Release CPU)

Pure-Rust safe optimizations: mask-indexed bounds-free `hqdn3d` LUTs with split row-zip loops and specialized first-frame paths; reusable `u32` summed-area table (`NlmeansScratch`) with clamping-free interior fast paths and direct `f32` exp-LUT indexing for `nlmeans`; precomputed 8x8 DCT-II basis and `select_nth_unstable` top-K matching for `bm3d`.

| Benchmark | Before (v0.1.0) | After (Phase 3) | Speedup |
| --- | --- | --- | --- |
| `hqdn3d` 720p (`1280x720`) | 85.9 FPS (11.64 ms) | **129.4 FPS (7.73 ms)** | **1.51x** |
| `hqdn3d` 1080p (`1920x1080`) | 38.0 FPS (26.33 ms) | **58.9 FPS (16.97 ms)** | **1.55x** |
| `nlmeans` `128x96` (`h=10 p=5 r=9`) | 16.3 ms | **9.3 ms** | **1.75x** |
| `nlmeans` 360p (`640x360`) | 3.23 FPS (309.6 ms) | **4.56 FPS (219.4 ms)** | **1.41x** |
| `bm3d` foundation (`128x96`) | n/a | **36.44 FPS (27.4 ms)** | baseline |

Clean `DT_NEEDED` for `libdenoisers.so.0`: `libgcc_s.so.1`, `libm.so.6`, `libc.so.6`, `ld-linux-x86-64.so.2`.

## Quick Check

```bash
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
cargo build --release -p denoisers-capi
cargo build --release --target wasm32-unknown-unknown -p denoisers-web
cargo run --release -p denoisers-diff-test
```
