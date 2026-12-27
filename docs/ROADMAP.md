# denoisers Roadmap

Target FFmpeg node: `flt-denoise` (`libavfilter/vf_hqdn3d.c, vf_nlmeans.c, vf_bm3d.c`).
Goal: Massive single-threaded CPU stalls caused by nlmeans and bm3d in FFmpeg.

## Phases

- [x] **Phase 0:** hqdn3d 3D spatial-temporal IIR filter with exact coefficient tables (66.26 to 69.71 dB PSNR / 0.01 to 0.02 MAE parity vs FFmpeg)
- [x] **Phase 1:** nlmeans with integral-image patch distance and symmetric weights (39.38 dB PSNR / 1.44 MAE parity vs FFmpeg on `testsrc2`, up to +15.92 dB gain)
- [x] **Phase 1.5:** Lightweight BM3D 8x8 block-matching and 2D DCT / 3D WHT hard-threshold shrink foundation (precomputed basis, 36.44 FPS at `128x96`)
- [x] **Phase 2 (Corpus & Validation):** Tested across FFmpeg `mandelbrot`, `testsrc2`, `gradients`, and real `sample.mp4` with Gaussian (`sigma=6..20`) and 2% salt-and-pepper noise
- [x] **Phase 3 (CPU Optimization + WASM Studio):** Safe pure-Rust optimizations (`hqdn3d` 1080p: 38.0 -> 58.9 FPS / 1.55x; `nlmeans` 360p: 3.23 -> 4.56 FPS / 1.41x) + split-slider studio (`web/denoisers_web.wasm`, 55 KB)
- [ ] **Phase 4 (GPU):** Optional wgpu compute shaders targeting 10x+ speedup on 1080p/4K clips
- [ ] **Release v0.1.0:** Differential parity green, corpus validated, WASM studio built; showcase page publication on `nvm.web.id/denoisers/` pending.
