# denoisers

**Pure-Rust & wgpu Temporal Video Denoising (hqdn3d / nlmeans / bm3d)**

Pure-Rust and wgpu GPU-accelerated video denoiser targeting hqdn3d, nlmeans integral-image acceleration, and BM3D block-matching parity.

- **FFmpeg Map Target:** `flt-denoise` (`libavfilter/vf_hqdn3d.c, vf_nlmeans.c, vf_bm3d.c`)
- **Target SONAME:** `libdenoisers.so.0`
- **Design Doc:** [docs/designs/denoisers_pure_rust_engine.md](docs/designs/denoisers_pure_rust_engine.md)
- **Roadmap:** [docs/ROADMAP.md](docs/ROADMAP.md)
- **Locked ABI Symbols:** [docs/abi_symbols_lock.txt](docs/abi_symbols_lock.txt)
- **License:** Dual-licensed under MIT or Apache-2.0.

## Workspace Structure

- **`crates/denoisers`**: Public facade crate (`#![forbid(unsafe_code)]`).
- **`crates/denoisers-core`**: Pure-Rust core engine (`#![forbid(unsafe_code)]`).
- **`crates/denoisers-capi`**: C ABI layer (`cdylib` + `rlib`, target SONAME `libdenoisers.so.0`). All `unsafe` code is isolated here with `catch_unwind` and null-pointer guards.
- **`crates/denoisers-diff-test`**: Dev-only differential parity and benchmark harness.

## Quick Check

```bash
cargo test --workspace
```
