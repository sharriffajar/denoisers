# denoisers Roadmap

Target FFmpeg node: `flt-denoise` (`libavfilter/vf_hqdn3d.c, vf_nlmeans.c, vf_bm3d.c`).
Goal: Massive single-threaded CPU stalls caused by nlmeans and bm3d in FFmpeg.

## Phases

- [ ] **Phase 0:** hqdn3d 3D spatial-temporal IIR filter with exact coefficient tables
- [ ] **Phase 1:** nlmeans with integral-image patch distance and separable weights
- [ ] **Phase 2:** wgpu compute shaders targeting 10x+ speedup on 1080p/4K clips
- [ ] **Phase 3:** WASM noisy-vs-denoised split-slider studio + PSNR/SSIM telemetry
- [ ] **Release v0.1.0:** Differential parity green, WASM studio demo built, showcase page published on `nvm.web.id/denoisers/`.
