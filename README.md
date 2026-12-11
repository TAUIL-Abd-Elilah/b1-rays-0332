# B1: windcon's rays on the team's PHerc0332 NTW fit (pre-registered test)

**Result, 9 Dec 2026: not promoted.** On both seeds, adding windcon's public winding-model ray store to the team's
current PHerc0332 base fit (NTW) lowered f025 slightly: -0.25 and -0.30 points, mean -0.27 (90 % CI -0.53 to -0.02),
by the team's own `promote.py`. Held patches -0.32 / -0.46, held fibre off -0.28 / -0.49 (lower is better there,
so a small gain, well inside noise). The registered bar was +1.0 f025 on every seed, or held fibre off -2.0.
Both controls reproduce the team's published NTW numbers on Windows with one RTX 3090.

## Question

Does windcon's public winding-model ray store (`store_core230`) raise the team's current PHerc0332 base fit
(NTW: FR20 settings with tracks off) enough for the team's own `promote.py` to say PROMOTE?

## Why it was open

- windcon (github.com/praysimanjuntak/windcon) fit all of PHerc0332 from rays alone: 57.0 % f025, level with the
  team's annotated fit of late November.
- The team's base has since reached about 60 % f025 (FR20, NTW). No public test of rays on top of that base was
  found (GitHub and Discord, 7 and 8 Dec).

## Design (pre-registered 7 Dec 2026, before any run)

- Control: NTW, seeds 1 and 2. Stage a = 10,000 steps from scratch; stage b = resumed to 25,000 steps.
- Treatment: NTW plus `store_core230` with windcon's ray keys, copied exactly from
  `experiments/annotation_free/configs/rays_pair36.json`: `dense_spacing_mode: winding_model`,
  `input_use_winding_inference: true`, `input_use_gradient_magnitude: false`, `loss_weight_dense_spacing: 36`,
  `loss_weight_dense_spacing_density: 0`, `shell_min_confidence: 0`. No other change.
- Both arms: the same fitter build, input store, cache and frozen scorer. Each fit runs once. No tuning on the
  51 slice lines.
- Repro gate, judged first: control stage b within 0.4 points f025 and 0.8 points held patches of the team's
  published NTW (seed 1: 59.86 / 75.64; seed 2: 59.78 / 75.89). Outside the gate, B1 stops.
- PASS = `promote.py` reports PROMOTE for the treatment against the control over both seeds. Anything else is
  reported as FAIL.
- Secondary (registered 8 Dec 06:21, before any stage-b ray number): slice-line winding jumps, paired over the
  51 lines; "rays cut jumps" only if both seeds at stage b have a 90 % CI below zero.

## Results (frozen scorer, points)

| arm | seed | stage | f025 | f05 | held patches | held fibre off | jumps / 1k |
|-----|------|-------|------|-----|--------------|----------------|------------|
| NTW | 1 | a (10k) | 55.86 | 85.57 | 72.81 | 19.17 | 0.97 |
| NTW | 1 | b (25k) | 59.82 | 87.87 | 75.65 | 17.29 | 1.02 |
| RAY | 1 | a (10k) | 55.74 | 85.43 | 72.73 | 18.98 | 0.79 |
| RAY | 1 | b (25k) | 59.57 | 87.71 | 75.32 | 17.01 | 0.95 |
| NTW | 2 | a (10k) | 56.56 | 85.92 | 72.86 | 19.57 | 0.92 |
| NTW | 2 | b (25k) | 59.93 | 88.00 | 75.80 | 17.23 | 1.08 |
| RAY | 2 | a (10k) | 56.27 | 85.73 | 72.62 | 19.90 | 0.79 |
| RAY | 2 | b (25k) | 59.63 | 87.70 | 75.34 | 16.74 | 0.98 |

- Repro gate: seed 1 f025 59.82 vs 59.86 (-0.04), held patches 75.65 vs 75.64 (+0.01); seed 2 f025 59.93 vs 59.78
  (+0.15), held patches 75.80 vs 75.89 (-0.09). Both pass.
- `promote.py`, RAY minus NTW, stage b, both seeds, 597 held patches, 22 held fibres (`results/promote_RAY_vs_NTW.txt`):

| metric | seed 1 | seed 2 | mean | 90 % CI |
|---|---|---|---|---|
| f025 | -0.25 | -0.30 | -0.27 | -0.53 to -0.02 |
| held patches | -0.32 | -0.46 | -0.39 | -1.23 to +0.49 |
| held fibre off (lower is better) | -0.28 | -0.49 | -0.39 | -1.03 to +0.23 |

  Verdict: **NOT PROMOTED**.
- Secondary, slice-line jumps at stage b: seed 1 144 vs 155 (CI90 of the total -26 to +4), seed 2 149 vs 165
  (-31 to -1). The bar needs both seeds below zero, so the call is "not shown". At stage a (10k steps) the rays cut
  jumps more clearly on seed 1 (120 vs 147, CI90 -40 to -14), but that gap shrank by 25k steps.
- Scale check: 15,000 more steps of the same control (stage a to b, seed 1) gives f025 +3.96 (CI90 3.40 to 4.46)
  and PROMOTE. The treatment's bar was a quarter of that.

## How this fits other results

- windcon: rays alone reach 57.0 % f025 on 0332, from no hand input. On top of NTW (fibres, anchors and the team's
  settings, about 60 %) the same rays add nothing measurable.
- SirProdigle/windings (MIT, 7-9 Dec; github.com/SirProdigle/windings) reports the same pattern with its own
  network-counted sheet constraints, on the same scroll, scorer and 597 held patches, at 10,000 steps:
  +4.2 / +3.7 f025 on a fit with no hand input (45.2 / 46.2 to 49.4 / 49.9), but only +1.2 / +0.8 on top of the
  team's WC21 recipe. B1 used a stronger base (NTW at 25,000 steps, about 59.9) and finds about -0.3.
- Reading: on 0332, model-derived winding constraints help most where the fit has no human winding information.
  Once the hand-traced fibres and anchors are in, these ray sources add little or nothing. A test of rays without
  hand input on the current NTW settings was not run here.
- The team's new winding surface model (villa #2922, `scrollprize/winding_surface_model`, 9 Dec) predicts a
  relative winding phase directly. It is a newer constraint source than the rays used here and was not tested.

## Running the team's fit on Windows with one RTX 3090

- Code: villa main 20d3626e9. The team's fitter commit 0bddf2757 does not compile on Windows; 20d3626e9 contains
  the Windows fixes of villa #2533. `spiral-fitting/config.py` is byte-identical between the two commits.
- Build: clang-cl 22 with MSVC 14.40 libraries (`scripts/build_b1.ps1`).
- Local patches (`patches/`), each logged in the file it touches:
  - `vc_reader` `validate.hpp`: `std::isfinite` only on floating types (clang-cl's MSVC STL has no integer overload).
  - `vc_object_store` `PackedTrackStore.cpp`: MSVC's `file_clock` has no `to_sys`; FILETIME is converted as
    Python's `st_mtime_ns` does. Not on the path these fits use (tracks off).
  - `fit_spiral.py`: settings JSON read from `FIT_SPIRAL_CONFIG_OVERRIDES_FILE`. Windows caps an environment value at
    32,767 characters, and the FR20 settings are about 33,000. Same JSON, same parse, same unknown-key check.
  - Speed patches in `fit_spiral.py`, `losses.py` and `spiral_helpers.py` (`b1_native_prefetch.py` is new): batch
    prefetch, int32 batches, parallel patch sampling, and vectorised line decimation and fibre control spans.
    During the fits each patch compares its output with the original code: the line helpers on every call in
    control stage a of seed 1 and on every 16th call after that, the batch and sampling patches on every 16th call.
    A mismatch raises an error and stops the fit; none of the eight fit logs has a traceback (about 23,000 decimation and 2,850 control-span checks per fit).
  - Memory patch in `fit_spiral.py`: before the final evaluation, release the theta crossing map, the DT caches and
    the optimiser state, as the team's `load_replacement_inputs` already does. The final checkpoint is written
    first, so results are unchanged.
- torch: spiral-fitting pins `torch<2.13`; this PC runs 2.13.0 (the fix below is also offered upstream as villa #2927). In 2.13, `Transform.inv` keeps a strong reference
  to its inverse, which creates a reference cycle. The fitter builds a new flow transform every step, so GPU memory
  ran out within 30 to 50 steps. `scripts/sitecustomize_fit.py` restores the 2.12 code (weak references) and caps
  the fit at 0.8 of the card.
- Memory: the final evaluation peaks at about 61 GB private on a 32 GB machine, with the page file growing to
  64 GiB. `scripts/mem_guard.py` stops a fit before the commit ceiling; `scripts/guard_chain.py` attaches it to
  every fit.
- Speed: about 72 s per 100 steps (control stage b). The card sits on PCIe Gen4 x1.
- Runner: `scripts/run_b1.py`, a port of the `fit` and `score` modes of the team's `run_main.sh`.

### Two more fixes for villa (`patches/upstream/`)

villa allows three open pull requests per contributor, and #2927, #2928 and #2929 are open, so these two are
published here as `git am` patches instead. Each is one commit on the `TAUIL-Abd-Elilah/villa` branch of the same
name, with its full description in the commit message. Both apply to villa main f182f60bd (11 Dec 2026) and to
20d3626e9.

- `villa-vc-reader-isfinite-windows.patch`: `vc_reader` builds on Windows again. `validate.hpp` calls
  `std::isfinite` on every element type, and with the MSVC STL that call is ambiguous for integers (8 errors with
  clang-cl 22, C2668 with cl 19.40). The loop now runs only for floating types; the line above already requires a
  float32/float64 reference, so behaviour is unchanged. This is the same change as the `validate.hpp` hunk of
  `villa-20d3626e9-b1-local.patch`, so apply one or the other, not both.
- `villa-spiral-native-import-error.patch`: when `vc_spiral.spiral_sampling` cannot be imported, the fit says why in
  its first log line and in the error. `fit_spiral.py` puts `spiral-fitting/` first on `sys.path`, and the source
  `vc_spiral/` folder (only `__init__.py`) hides a non-editable install; on our first PHerc0332 start the fit read
  its inputs for 3 h 12 min and then stopped with "rebuild and install", which does not help. Adds
  `tests/test_spiral_sampling_import_error.py` (3 passed on Windows).

```
git am /path/to/b1-rays-0332/patches/upstream/villa-spiral-native-import-error.patch
```

## Credit

- Ray store, core filter (radius 230) and ray weight 36: windcon (Pray Apostel), MIT.
- Fitter, FR20 and NTW settings, frozen scorer, `promote.py`, `held_ids.py`, `verify_held.py`: the Vesuvius
  Challenge team (villa and the PHerc0332 dataset release).

Built with AI assistance (Claude Code).

## License

MIT for the files in this repository. Patches apply to villa, under villa's license.
