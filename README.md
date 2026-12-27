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
- **`crates/denoisers-core`**: Zero-dependency pure-Rust engine (`#![forbid(unsafe_code)]`) implementing `hqdn3d`, integral-image `nlmeans`, BM3D block-matching 2D/3D shrink helpers, and PSNR/MAE metrics.
- **`crates/denoisers-capi`**: Quarantined C ABI layer (`cdylib` + `rlib`, `SONAME libdenoisers.so.0`). All `unsafe` code is isolated here with `catch_unwind` and null-pointer guards.
- **`crates/denoisers-diff-test`**: Dev-only differential parity and throughput harness against system FFmpeg.
- **`crates/denoisers-web` & `web/`**: Zero-dependency `wasm32-unknown-unknown` noisy-vs-denoised split-slider studio (`web/denoisers_web.wasm`, 51 KB).

## Verified Parity & Throughput (v0.1.0)

Measured against FFmpeg 6.1.1 on synthetic noisy planar gray sequences (`sigma=10.0`):

| Filter | Config | denoisers vs Clean | FFmpeg vs Clean | Parity vs FFmpeg |
| --- | --- | --- | --- | --- |
| `hqdn3d` | `256x192` x8 frames (`4:3:6:4.5`) | 28.52 dB (+0.38 dB, MAE 7.48) | 28.52 dB (+0.38 dB, MAE 7.48) | **67.25 dB PSNR, 0.01 MAE** |
| `nlmeans` | `128x96` (`h=10.0 p=5 r=9`, 16.3 ms) | 39.74 dB (+11.51 dB, MAE 1.84) | 37.25 dB (+9.01 dB, MAE 2.13) | **40.93 dB PSNR, 1.33 MAE** |

Single-threaded release CPU throughput:

- `hqdn3d` 720p (`1280x720`): **85.9 FPS** (11.64 ms/frame)
- `hqdn3d` 1080p (`1920x1080`): **38.0 FPS** (26.33 ms/frame)
- `nlmeans` 360p (`640x360`): **3.23 FPS** (309.6 ms/frame)

Clean `DT_NEEDED` for `libdenoisers.so.0`: `libgcc_s.so.1`, `libm.so.6`, `libc.so.6`, `ld-linux-x86-64.so.2`.

## Quick Check

```bash
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
cargo build --release -p denoisers-capi
cargo build --release --target wasm32-unknown-unknown -p denoisers-web
cargo run --release -p denoisers-diff-test
```
