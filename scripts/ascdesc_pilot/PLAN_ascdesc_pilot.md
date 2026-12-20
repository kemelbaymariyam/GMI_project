# STAIR-Tr with ascending/descending-separated targets + real local time

## Context

The project's current training data (`train_inpaint_tk2_70k.h5` / `val_inpaint_tk2_9k.h5`) blends ascending and descending passes into one "mixed" grid per day. We measured directly (this session, `diagnostics/asc_desc_test/`) that this blend is not harmless: 27.6% of the global grid gets real contributions from *both* passes on a given day, and where that happens, the two passes differ by a real, systematic **+1.5 to +3.3K** (not noise) — because GMI, unlike AMSR2, is **not sun-synchronous**, so "ascending" doesn't mean a fixed local time at all; within one day it's fairly consistent globally (~23.7h that day), but it still drifts day to day over the mission, and worse, the *mixed* grid itself has no single coherent time identity at all for the ~28% of pixels built from both passes.

Goal: retrain STAIR-Tr so the model predicts ascending and descending **separately** (never blended), conditioned on real per-pass local overpass time, using the pass-split diagnostic grids already built (123 days: Jan/Apr/Jul/Oct 2021, `diagnostics/asc_desc_test/grids/{asc,desc,mixed}/`). This is a cheap pilot — reusing existing data and the existing, unmodified STAIR-Tr architecture — before any decision to regenerate the full multi-year dataset this way (~5 days compute, ~1.3TB, estimated in the prior conversation).

**Decisions already made with the user, not open for re-litigation in execution:**
- Train/val split: **by month block** — train on Jan+Jul 2021, val on Apr+Oct 2021 (non-overlapping time periods, since we don't have multiple years for this pilot).
- Land fraction (FRLAND/FRLANDICE): **deferred**, not part of this pilot — keep the test isolated to one new variable.
- Reference days (t±2): **also split into ascending/descending** (not left as mixed) — the user chose the fuller, more expensive end-to-end version over the cheaper output-only isolation. This is a bundled test of two hypotheses together (asc/desc separation + per-pass time); if the result is negative, a follow-up isolating just the output side would be needed to know which half caused it. Flagged here, not re-decided.

## Verified facts this plan depends on

- Source grids confirmed byte-identical to production methodology (same grid def, `0<Tc<400` filter, scan-cell-fair averaging) — already proven this session.
- Per-day diagnostic `.nc` files contain, per swath (S1 9ch, S2 4ch): `{S1,S2}_Tc`, `_obs_count`, `_sunLocalTime` (circularly averaged, wraps 24h), `_has_both_passes` — confirmed via direct load this session.
- The original tk2 crop-sampling pipeline's generator script no longer exists on disk; its methodology was reconstructed and verified directly from H5 data + surviving logs + a sibling script (`GMI_project/scripts/build_train_h5.py`, read in full this session):
  - Candidate `(row, col)` positions shuffled per day; accept until a per-day quota is met.
  - Patch center must fall within **lat ∈ [-70°, 70°]**; reject if >30% of the patch itself falls outside that band.
  - Accept only if **≥70% of pixels have valid target data** (`np.any(np.isfinite(y_patch), axis=0)`, i.e. any-of-13-channels).
  - `X_gmi`/`Y` store **raw Kelvin, 0.0 as the missing-data sentinel** (not NaN); normalization stats computed separately, post-hoc, from the train split only, saved as a JSON sidecar — same convention as `norm_stats_config1b.json`.
  - `loss_mask = Y_valid_any(13ch nonzero) & (day-t input slot was hidden at that pixel)` — confirmed exact formula via direct pixel match on 2000 samples.
  - The "borrowed +1-day donor mask" mechanism itself (overlaying another day's real gap shape onto the target day's own input slot to manufacture extra checkable pixels) is **not preserved in any surviving code** — only its effect is visible in the data. This plan re-implements it explicitly (see below), generalized per-pass.
  - H5 writing must use `chunks=(1, *sample_shape)` (confirmed in `build_train_h5.py` with an explicit comment: without this, incremental appends become catastrophically slow at large patch sizes — directly relevant since our patches are 160px, same regime that comment warns about).
- `STAIRTr`'s `in_channels`/`out_channels` are already free constructor parameters (verified in `gmi/model.py`) — this plan needs **zero architecture code changes**, only different values passed in.

## Data pipeline design

### Input/output channel layout (the key new design decision)

- **Input** `X_gmi`: per temporal slot (5 slots, offsets `[-2,-1,0,1,2]`, target-first reorder as in all existing scripts), **28 channels**: 13 ascending Tc + 13 descending Tc + 1 ascending-local-time (broadcast scalar) + 1 descending-local-time (broadcast scalar). Shape `[N, 5, 28, 160, 160]`.
  - Rationale for broadcasting local time as two extra constant-valued channels (not a token-level additive embedding like `t_doy`): pass direction is folded into the channel axis before the encoder ever runs, so there's no clean per-pass injection point left at the token level afterward. Broadcasting as input channels lets the conv encoder learn to use it directly, and leaves `temporal_mode="learned"` (v1's own convention) completely untouched — isolating this change from the already-tested-and-failed calendar-embedding idea (v2-temporal).
- **Output** `Y`: target day only, **26 channels**: 13 ascending + 13 descending. Shape `[N, 26, 160, 160]`.
- **Model call**: `STAIRTr(in_channels=28, out_channels=26, n_temporal=5, patch_size=16, img_size=160, temporal_mode="learned", patch_mode="nonoverlap")` — the exact v1 architecture, just wider first/last layers. No new code in `gmi/model.py`.

### Per-pass donor mask ("extra_hide"), explicitly re-implemented

For each pass independently: pick a donor day within the same month block (target_day's own month, e.g. `target_day + 1`, falling back to `-1` near a block's end), take *that pass's* real gap pattern from its `has_both_passes`-adjacent grid, and overlay it onto the target day's same-pass input slot (AND the mask to NaN/0 at those pixels in the input, same as the current convention). `loss_mask[pass] = Y_valid_any_for_that_pass(13ch) & (that pass's day-t input slot is hidden there, including the newly punched-out donor pixels)`. Two independent masks, shape `[N, 2, 160, 160]`.

### Crop sampling

Reuse the verified thresholds exactly: lat band ±70°, min target-valid-fraction 0.70 (computed against the **mixed** grid's Y as the coverage gate, since that's the superset of what's physically observable that day — not against asc-only or desc-only individually, which would be a stricter, different criterion), per-day shuffled-candidate quota sampling, `chunks=(1,*sample_shape)` + `lzf` compression on write.

### Train/val split

Train days: all available days in `grids/{asc,desc,mixed}/2021/` for January and July. Val days: February... no — **April and October** (per the decision above). Exclude the first/last 2 calendar days of each month block from being *target* days (their t±2 neighbors may fall outside the 123-day diagnostic coverage); donor-day lookups should prefer the same relaxation.

### Normalization

Compute fresh per-channel `x_mean/x_std/y_mean/y_std` separately for the ascending-channel-block and descending-channel-block, from the **train split only**, same percentile/mean-std convention as `compute_normalization_stats.py`. Save as a new JSON sidecar (do not silently reuse `norm_stats_config1b.json` — the underlying pixel population differs now that passes aren't blended, so the stats should be re-derived, not assumed identical).

## Files to write

- `scratchpad/build_ascdesc_crops.py` — new crop-extraction script implementing the above (adapt the loop structure directly from `GMI_project/scripts/build_train_h5.py`, which was read in full this session and is the closest working reference for the shuffled-candidate/quota/chunking pattern).
- `scratchpad/compute_ascdesc_norm_stats.py` — small script, same convention as `preprocessing/compute_normalization_stats.py`.
- `scratchpad/train_stairtr_ascdesc_pilot.py` — clone of the existing `train_stairtr_v2a.py`/`v2b_skip.py` pattern (same hyperparameters: AdamW lr=1e-4, batch 8, early-stop patience 10, `--train_n` memory-safety cap), modified for: 28-channel input / 26-channel output, **two separate masked-MSE terms** (one per pass, each against its own 13-channel sub-block and its own mask in `loss_mask[:, {0,1}]`), summed for the total loss.

## Verification plan

1. **Crop extraction sanity**: for a handful of generated samples, re-derive `loss_mask` from the saved `X_gmi`/`Y` directly (same formula check used to confirm the original data: compare against a fresh independent computation from the source `.nc` grids) — confirm exact match, not just "looks right."
2. **Shape/backward-compat check**: instantiate `STAIRTr(in_channels=28, out_channels=26, ...)`, run one forward+backward pass on synthetic data, confirm no shape errors, confirm `STAIRTr(in_channels=13, out_channels=13, ...)` (v1's original call) is completely unaffected — same pattern used for every prior model change this session.
3. **Smoke run**: 1-2 epochs on a small `--train_n` before committing to a full run, same discipline as every prior launch this session (verify GPU placement is genuinely isolated, not shared, before leaving it running).
4. **Evaluation design — resolve this explicitly, it's a real gap otherwise**: this model predicts asc+desc separately, not a single mixed Tb, so its RMSE isn't directly comparable to v1's 7.053K out of the box. Report two numbers: (a) **native evaluation** — predicted-ascending vs. real ascending-only ground truth RMSE, predicted-descending vs. real descending-only RMSE, each independently (the honest, apples-to-apples number for what this model actually does); (b) **reconstructed-mixed sanity check** — average the model's own asc+desc predictions together and compare against v1's mixed-target RMSE, as a rough (not fully rigorous) cross-check against the existing leaderboard.
