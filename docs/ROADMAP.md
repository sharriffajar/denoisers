# denoisers Roadmap

Target FFmpeg node: `flt-denoise` (`libavfilter/vf_hqdn3d.c, vf_nlmeans.c, vf_bm3d.c`).
Goal: Massive single-threaded CPU stalls caused by nlmeans and bm3d in FFmpeg.

## Phases

- [x] **Phase 0:** hqdn3d 3D spatial-temporal IIR filter with exact coefficient tables (67.25 dB PSNR / 0.01 MAE parity vs FFmpeg)
- [x] **Phase 1:** nlmeans with integral-image patch distance and symmetric weights (40.93 dB PSNR / 1.33 MAE parity vs FFmpeg, +11.51 dB denoising gain)
- [x] **Phase 1.5:** Lightweight BM3D 8x8 block-matching and 2D DCT / 3D WHT hard-threshold shrink foundation
- [ ] **Phase 2:** wgpu compute shaders targeting 10x+ speedup on 1080p/4K clips
- [x] **Phase 3:** WASM noisy-vs-denoised split-slider studio + live PSNR telemetry (`web/denoisers_web.wasm`, 51 KB)
- [ ] **Release v0.1.0:** Differential parity green and WASM studio built; showcase page publication on `nvm.web.id/denoisers/` pending.
