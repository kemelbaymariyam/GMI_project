# GMI Gap-Filling — Research Log and Handoff

This is the permanent, durable record of this project: what it is, why it exists, every approach tried, every result, what's still open, and exactly where everything lives. It is written to survive the departure of the original researcher (Mariyam Kemelbay) from the lab — meant to be read by whoever continues this work, with no dependency on any particular account, chat history, or external link.

It consolidates three sources that otherwise existed only in scattered, harder-to-find places: the "Gap-Fill Ledger" (a Claude-artifact research log, not git-tracked, not guaranteed to survive account changes), three meeting-presentation decks (`21.10.2026.pptx`, `GMI Gap Filling Research Gap and Paper Review.pptx`, `GMI_gap_filling_weekly_update_13-10-2026_v4(2).pptx`, all in `/home/mariyam/`), and a direct inventory of every checkpoint directory on disk as of 2026-12-10.

---

## 1. The research question and why it's novel

**No published study reconstructs orbit gaps in GMI brightness temperature.** GMI appears in the literature only as the *target* of synthesis from geostationary infrared (e.g. Ortiz et al. 2023/2024, GOES ABI → GMI; GeoGMI 2026, GK-2A → 89GHz) or as an *input* to precipitation products (IMERG morphing) — never as the thing being gap-filled from its own history.

**Every existing TB (brightness temperature) swath/orbit gap-filling method is built for a sun-synchronous sensor** — a fixed local overpass time, day after day:

| Group | Example papers | Sensor | Fixed overpass? |
|---|---|---|---|
| PMW TB orbit/swath gap filling | PICL (Wang et al. 2025, IEEE TGRS); STSRF (Chen et al. 2026); Zhang P. et al. FY-3D (2026); Tong et al. SMAP (2022); MIDAS (2026) | AMSR2, SMAP, FY-3 MWRI | Yes, all of them |
| Synthetic PMW TB from other sensors | Ortiz et al. (2023/2024); GeoGMI (2026) | Geostationary IR → PMW | N/A — target is GMI, but synthesis, not gap-filling |
| PMW-derived products | Wu et al. 2022; SO-MTFC 2023; Ji et al. 2025; **Jang et al. 2024 (JAG)**; ESTD-Net (2026) | AMSR-E/FY-3D-derived LST, SMAP salinity | Yes |
| Other swath/coverage gaps | 4DVarNet-SSH (2023); IMERG morphing (2019); Appel 2022 (STpconv) | Altimetry, precipitation, Sentinel-5P CO | Yes (where applicable) |
| General remote sensing | STS-CNN (2018); **STAIR-Tr (2026)**; DiffCR | Landsat, MODIS | Yes |

**GMI's orbit is deliberately non-sun-synchronous (65° inclination, precessing)** — it observes each location at a *different* local time of day from one day to the next, and within a single day, ascending and descending passes occur at genuinely different local times. No method in the table above was designed for that. Three further gaps on top of the orbit mismatch:
- Frequency: published methods go up to 89GHz at most (where retrieval error is already largest); GMI adds 166 and 183GHz.
- Channels: every published method fills one channel at a time; GMI has 13 channels that should plausibly be filled jointly.
- Coverage: published methods are regional and land-only; GMI covers ~70°S-70°N, land and ocean.

This is the actual thesis-level contribution of the project, and the reason the asc/desc-separated pilot (§8 below) exists: **the project's own early work (Configs 1-2, STAIR-Tr, PICL, Conv3D) trained on a "mixed" asc+desc-averaged daily grid, which is itself a methodological choice that doesn't have precedent in the literature** — every other method's "day t" has one well-defined overpass time; this project's didn't, until the asc/desc pilot started fixing that.

Two papers were adapted directly as architectures in this project (see below) and are worth citing precisely for any future writeup:
- **STAIR-Tr**: Zhao, Guan, Zhou, Wang, Wang, Huang and Schwing, *IEEE JSTARS* 2026, DOI 10.1109/JSTARS.2026.3702922. Fills cloud gaps in Landsat before MODIS fusion; conv encoder → 16×16 patches → decoupled date/space attention → conv decoder; up to 6 reference dates, one band at a time, 256×256px crops.
- **PICL**: Wang, Zhou, Tang, Ma, Wang and Wang, *IEEE TGRS* 63, 5300615, 2025. Per-pixel CNN+LSTM on AMSR2 over the Tibetan Plateau, predicting today's TB from the past 5 days at the same pixel using physically-guided indicators (polarization ratio, snow-gradient, moisture-gradient) plus day-of-year.
- **Jang et al. 2024** (*JAG*): SMAP sea-surface-salinity gap filling, U-Net + GBRT bias correction — the architecture `UNetPaper` in `gmi/model.py` is a faithful reproduction of this paper's Fig. 5 topology (see §7).

---

## 2. Methodology conventions (apply to every learned model below unless noted)

- **Supervision protocol**: train only on real observed values, never a synthetic composite. A genuine missing-pixel pattern from a *different* day is borrowed and overlaid on top of a day's own real gaps (the "±1-day donor mask" / "extra_hide" convention); the model is scored only where the underlying pixel was actually, really observed. **This was a deliberate methodology change, not the project's starting point — see §2b.**
- **Why ±1 day specifically, as the donor mask offset** (measured directly, per-day, as % of Day A's valid pixels newly hidden by each candidate donor): +1 day hides 23-25%, +2 days 18-20%, +3 days 9-13%, a random far day 14-22% but unstable run-to-run. The closest neighbor day consistently hides the most real pixels, which is why ±1 day (randomly +1 or −1) was adopted as the standard train-time donor.

### 2b. An earlier, since-abandoned methodology: synthetic Gaussian-composite "pseudo ground truth"

Before "train only on real observed values" was adopted, the project's first dataset (built ~2026-09-20, predates Config 1) used a **synthetic pseudo-ground-truth target**, not a real single day: day t's target was a σ=0.5-day, ±2-day Gaussian-weighted composite (weighted by each scan's real `ScanTime`/`SecondOfDay` timestamp), and days t−5…t−2 were *also* Gaussian composites — only t−1 and t (as input, separately from the composite target) were real single-day "with-gaps" maps. Input was 78 channels (6 days × 13) **plus 2 static channels (FRLAND, FRLANDICE)** — this is the one place in the project's history where static land-fraction data was actually used as a model input, not merely proposed. Patches were 40×40px (stride 20), train = 2016-2019 (360k patches, 1,145 days), val = 2016-2019 (50k patches, 282 days), **test = all of 2020 held out entirely** (a temporal split, different from the 2016-2020/2021 split used everywhere later).

**This phase was explicitly, deliberately abandoned**: "The task is now pure inpainting: train on actually-observed GMI values only (no synthetic Gaussian composite used for training)" (project notes, dated 2026-09-01) — this is the exact transition into the methodology described at the top of this section, which Config 1 onward (and everything in §3-§9) uses.

**Why this distinction matters for anyone reading §7b below**: the masking/normalization ablation series, `UNetPaper`, and the 240px fine-tune (§7b) were all run *within this earlier pseudo-composite phase* — same U-Net architecture lineage, but scored against a synthetic composite target, not real observed values, and on 40×40px patches rather than 160×160. **Their RMSE numbers are a legitimate record of what was tried and learned (particularly the normalization/masking/gap-weighting lessons), but they are not tests of the current real-values-only methodology** and shouldn't be compared against §3's leaderboard as if they were. A real repeat of that ablation series under the current methodology has never been done.

One genuinely useful, still-relevant finding from this phase, independent of which target convention is used: **the network's receptive field (140px, computed layer-by-layer from the kernel/pooling structure) was already larger than the 40×40 training patch** — fine-tuning on larger 240×240 crops (the 240px fine-tune, §7b-D) gave the network room to actually use that receptive field, fixing both patch-level accuracy and a measured patch→full-map generalization gap (gap RMSE 4.92→4.25K, easy RMSE 4.32→3.90K). This receptive-field-vs-patch-size reasoning is worth keeping in mind for *any* architecture, including the real-values-only lineage's 160×160 patches.

A real, now-fixed bug from this same early phase, recorded for completeness: the original patch-extraction script capped each day at 250 patches; since 250 × 801 days already reached the 200,000-patch target, the script stopped after touching only 801 of 1,878 available days (43%) — 1,077 days were never sampled at all. Fixed (before any model was trained on the affected data) by scaling the per-day cap to the day-pool size instead (~112/day), raising day-coverage to 95.8%/92.9% (train/val).
- **Validity mask convention — load-bearing, has caused a real bug when violated (§6)**: a pixel is "valid" only when **all 13 channels are simultaneously finite** (`np.isfinite(day).all(axis=0)`), not a single representative channel. S1 (9 channels) and S2 (4 channels, 166/183GHz) have different swath geometries; a single-channel proxy mask misses ~4.5% of the grid where S2 is invalid but the proxy channel isn't.
- **t±2 is the fixed temporal window** for every architecture experiment from Config 2 onward — chosen deliberately after measuring that t±3/t±4 add negligible information (§5.3). Near-real-time delivery isn't required, so future days are fair game as model input, not just past days.
- **Patch size**: 160×160px training crops (the source paper's own figure for STAIR-Tr's data uses 256×256; 160 was this project's deliberate reduction, confirmed in the paper text as the project's own choice, not a mismatch — patch size is fixed at 16×16 regardless, so this only changes patch count per image, not architectural fidelity).

---

## 3. Leaderboard (patch-level, pooled across all 13 channels, same held-out 9,000-patch t±2 validation set unless noted)

| Model | Pooled RMSE | Params | Notes |
|---|---|---|---|
| **STAIR-Tr v1** | **7.053 K** | 3,378,573 | Best confirmed result. Checkpoint: `checkpoints_stairtr_v1_adaptation` / `checkpoints_stairtr`, epoch 31. |
| ConvNeXtV2-UNet | 7.231 K | — | Config 2 topology, ConvNeXtV2 blocks (Woo et al. 2023) replacing plain conv blocks. Not yet in any presentation deck — see §7. |
| Conv3D | 7.373 K | 1,186,773 | Genuine joint 3D convolution, shares Config 2's decoder. |
| Config 2 | 7.53 K (canonical re-eval: 7.534K) | ~491,000 | t±2 channel-stacked plain UNet. The headline win of the whole project (see §4). |
| PICL (global) | 8.09 K | 113,281/channel × 13 | Per-pixel CNN-LSTM, zero spatial modeling. |
| v3-global | 7.432 K | — | STAIR-Tr + bidirectional Earthformer-style global vectors. Worse than v1. |
| v2-temporal | 7.463 K | — | STAIR-Tr + real calendar day-of-year embedding (paper-faithful fix). Worse than v1 — a genuine negative result (§7). |
| v2a | 7.452 K | — | STAIR-Tr + overlapping patch embed/unembed (blockiness fix). Fixed the artifact, didn't improve accuracy (§7). |
| v2b-skip | 7.398 K | — | STAIR-Tr decoder + encoder-skip connection (Earthformer-style). Best of the v2 family but still behind v1. |
| v2-sharp | **unresolved** | — | Gradient-matching loss term added to MSE. Launched per the 13-Oct-2026 deck; checkpoint directory is empty, no log survives anywhere on disk. Never retried. Treat as a genuinely open loose end. |
| Config 1 | 14.05 K | — | Baseline UNet, day-t only, no temporal context. |
| Config 1b | 14.03 K | — | + z-score normalization (no real effect). |
| Config 1c | 15.09 K | — | + MAE loss (worse on RMSE, as expected). |
| Config 1d | 14.29 K | — | + 2D Partial Conv, crashed mid-training. |

**Non-learned temporal baselines** (same val set, same scale): mean_available 13.15K, temporal_median 13.18K, distance_weighted 13.20K, nearest_valid 14.09K — roughly double the learned models' error. Confirms the learned models aren't winning just because temporal context exists.

**Per-channel RMSE, patch-level** (Config 2 / STAIR-Tr / Conv3D / PICL; `*` = best for that channel):

| Channel | Config 2 | STAIR-Tr | Conv3D | PICL |
|---|---|---|---|---|
| S1_10V | 5.36 | 4.51 | 5.00 | 3.90* |
| S1_10H | 8.36 | 6.90 | 7.92 | 6.16* |
| S1_19V | 5.76 | 5.30* | 5.54 | 5.64 |
| S1_19H | 9.75 | 8.92* | 9.49 | 9.76 |
| S1_23V | 5.45 | 4.88* | 5.30 | 6.96 |
| S1_37V | 5.90 | 5.53* | 5.77 | 6.53 |
| S1_37H | 11.12 | 10.30* | 10.91 | 12.34 |
| S1_89V | 5.74 | 5.59* | 5.61 | 6.69 |
| S1_89H | 9.13 | 8.54* | 9.00 | 12.81 |
| S2_166V | 7.89 | 7.84* | 7.83 | 7.75 |
| S2_166H | 8.94 | 8.84* | 8.88 | 9.57 |
| S2_183±3V | 4.83* | 4.95 | 4.88 | 5.08 |
| S2_183±7V | 6.42 | 6.49 | 6.45 | 6.32* |

**Full-map pooled RMSE** (4 seasonal days, 2021-01-15/04-16/07-15/10-15, all 13 channels, borrowed +1-day donor mask, all-13-channel validity, ~18%/day of the globe scored): Config 2 — channel range 4.73-11.25K; STAIR-Tr wins 10 of 13 channels; PICL degrades substantially off-region at the low frequencies (see §6).

---

## 4. The headline result: t±2 temporal context (Config 2)

Plain UNet, identical recipe to Config 1, with 5 days (t−2…t+2) channel-stacked as extra input (65 data channels + 5 gap masks total). **RMSE roughly halved** (14.05K → 7.53K) — the single clearest, largest result in the whole project. Simple architecture-only changes (normalization, MAE loss, Partial Conv) had failed to move the number at all; this proved the bottleneck was the *input*, not the model.

Real engineering was required to get here: the full t±2 dataset needed ~1.9TB of RAM to load naively — didn't fit the shared 2TB node safely — so it was subsampled to **70k train / 9k val patches**, and the loader had to be redesigned around a measured 285ms/patch (random reads) vs. 17ms/patch (sequential reads) disk-I/O constraint.

---

## 5. Diagnostics that changed how to read the results above

### 5.1 Why does STAIR-Tr beat Config 2? Not for the reason you'd guess.
The natural hypothesis: attention wins by reaching across farther context to rescue the hardest, most data-starved pixels. Measured 8 ways on all 9,000 val patches — **3 of 8 say the opposite**:
- By gap-size quartile: advantage is **largest on the smallest gaps** (0.97K) and **shrinks** on the largest (0.35K).
- Interior vs. boundary: advantage is **2× bigger at easy gap boundaries** (0.95K) than deep in hard gap interiors (0.41K).
- By valid-neighbor count: advantage is **bigger with more context, not less** (0.60 vs. 0.53).
**Interpretation**: STAIR-Tr wins by being a better *local* interpolator given decent nearby evidence, not by long-range retrieval. This is the direct reason Earthformer (a 30-100× larger global-attention architecture) was deprioritized — a bigger global-attention model may not pay off proportionally if long-range retrieval isn't where the benefit lives.

### 5.2 PICL's region specialist collapses outside its region
The Tibetan-Plateau-trained PICL checkpoint, run unmodified on the global val set: **30.93K** (vs. 6.73K in-domain, 8.09K for the global-trained model). The collapse is concentrated almost entirely in the **surface/soil-moisture-sensitive low-frequency channels** (10/19GHz, 4.4-11.7× worse); the atmosphere-sensitive higher frequencies (37-183GHz) stay relatively robust even off-region. A region specialist beats a generalist only inside its specialty, with catastrophic cost outside it.

### 5.3 How far does spatial/temporal context actually help? (not in the Claude-artifact Ledger — only in the 13-Oct-2026 deck)
- **Spatial**: raw-brightness-temperature correlation stays misleadingly high even at 1600km (that's just large-scale climate zones). The anomaly correlation (geography removed) is the one that matters for gap-filling — it collapses to ~0 by 400-600km. Effective range: ~150km (89/166GHz window channels) to ~300km (10-37GHz, 183GHz). Confirmed at inference time: Config 2's RMSE goes completely flat past ~140km of available spatial context; STAIR-Tr keeps small gains to 300-400km, then also flattens. **Larger/global spatial attention (Earthformer, Swin) is not empirically justified by this data.**
- **Temporal**: raw level-correlation is misleading (10-19GHz stays >0.9 correlated even at 7 days — that's static surface persistence, not fresh information). Incremental cross-validated R² (predicting day-t from an expanding neighbor set) is the real test: **t±4 adds ≤0.008 R² in every single channel** — not supported anywhere; t±3 is selective (helps 23GHz+, redundant for 10-19GHz). This is why t±2 was fixed as the standard window for every architecture experiment.

### 5.4 Does regional restriction help because of homogeneity, or distance from a known baseline?
In the source PICL paper, the model beats a naive per-pixel baseline by ~2× consistently. Here, the naive baseline itself already sits at 5-11K (vs. the paper's 2.9-6.9K) before any model touches it, and PICL only improves on it modestly. **The raw day-to-day signal in this GMI product is intrinsically noisier than AMSR2's, even restricted to the paper's exact region** — a model can't learn autocorrelation that isn't there.

---

## 6. The full-map evaluation audit — a real bug, found, diagnosed wrong once, then fixed

A spot-check against an older slide caught a real discrepancy. The investigation is recorded in full because the wrong turn is as informative as the right one:

1. **What the old slide actually showed**: Config 1 (not Config 2) on one specific day, patch 8.10K vs. full-map 8.71K. Nothing had tested Config 2's full-map behavior before.
2. **A wrong diagnosis**: reproducing it first turned up catastrophic errors (up to 540K) concentrated at gap boundaries — reported as a genuine "severe tail-risk" in the models. **This was wrong.**
3. **The actual bug**: the audit script's validity mask used a single representative channel (`S1_10V`) instead of requiring **all 13 channels simultaneously finite**. 186,270 pixels (4.49% of the grid) were marked "valid" while S2 (166/183GHz) was actually invalid underneath — the model was told "this is real" while being fed zero-filled S2 channels. Re-running with the correct all-13-channel mask reproduced the old slide's 8.46K exactly. **The patch-level canonical evaluator used everywhere else in this log was never affected** — it reads the gap mask directly from the pre-built H5 files, not re-derived per-channel at evaluation time. This bug was specific to the ad-hoc full-map scripts.
4. **Corrected full-map comparison** (2021-05-10, S1_37V, +1-day donor): Config 1 8.77K, Config 2 6.01K, **STAIR-Tr 5.66K (best)**, PICL 7.35K. The severe tail disappeared entirely (frac >50K error dropped from 6.3%/0.4%/0.2% to 0.35%/0.03%/0.02%).
5. **The 16px blockiness, re-measured correctly**: a naive measurement conflated two different seams (every 160px tile boundary is also a 16px multiple). Separated: the genuine 16px intra-tile tokenization seam is real and STAIR-Tr-specific (1.35×, vs. 0.95-0.96× for Config 2/Conv3D); the 160px tile-to-tile seam is a separate artifact of this project's own non-overlapping inference tiling, **not a STAIR-Tr-specific or training-time issue** (Config 2 shows it worse, 5.69× vs. 4.33×).
6. **A genuine paper-fidelity gap, found by reading the actual PDF** (not web search, which had failed earlier — the PDF was in the home directory the whole time): the paper's Eq. 4 specifies `Tₜ = day-of-year/366`, a real calendar-derived value — this implementation used a purely learned per-slot embedding with zero connection to the real date. Confirmed via direct text comparison: everything else (4-conv encoder 1→128→8, 16×16 patches, 6 attention blocks, batch 8, AdamW 1e-4 ×0.5/10ep, patience 10, target slot taken before final conv) matches the paper exactly. The decoder in this implementation is 2 conv layers + Tanh; the paper specifies just 1 conv + Tanh — one extra layer, also caught in this audit.
7. **Conv3D as a second negative control**: re-confirms the 16px artifact is tokenization-specific, not shared-decoder or shared-pipeline — Conv3D (zero tokenization) lands at 0.953×, essentially identical to Config 2's 0.957×, nowhere near STAIR-Tr's 1.351×.

---

## 7. The STAIR-Tr v2 family — isolated, single-variable retrains against v1

Each of these changes exactly one thing vs. v1, same architecture/data/optimizer/schedule otherwise, so the comparison is clean:

| Variant | The one change | Result | Verdict |
|---|---|---|---|
| **v2-temporal** | Real calendar day-of-year embedding (paper's own Eq. 4), replacing the learned per-slot embedding | 7.463K (worse in **all 13/13 channels**, uniformly +0.17 to +0.61K) | Negative. Matching the paper's spec made this adaptation worse, not better — plausibly because the narrow, fixed t−2…t+2 window only ever needs to encode "which of 4 fixed offsets," a job the learned embedding does better than a season-scale real value. **v1's learned embedding remains the reference.** |
| **v2a** | Overlapping patch embed/unembed (kernel 24, stride 16, with overlap-count normalization) — directly breaks the zero-weight-sharing property that causes the 16px blockiness | 7.452K (worse in all 13/13 channels, +0.40K pooled) | The blockiness genuinely disappears (gradient ratio 1.44×→0.97×, visually confirmed), **but it didn't help accuracy.** The blockiness and the accuracy gap to Config 2 are not the same lever. |
| **v2b-skip** | Decoder gets a skip connection from the matching encoder-level features (Earthformer-style `CuboidCross`), doubling decoder input channels | 7.398K, epoch 39 | Best of the v2 family, still behind v1. Training log shows it reached epoch 43 then stopped without a clean early-stop message (patience wasn't yet exhausted) — likely an external interruption, not natural convergence; never resumed. |
| **v2-sharp** | Masked gradient-matching loss term added alongside MSE (targets blurry-within-patch detail, not the block seam) | **No result — see §3.** Launched per the 13-Oct-2026 deck ("training overnight"); checkpoint directory exists but is completely empty, no log anywhere on disk. Likely crashed before its first checkpoint save. Never retried or investigated further. | **Open loose end — worth re-running if continuing this line of work.** |
| **v3-global** | Bidirectional Earthformer-style global vectors added | 7.432K, epoch 26 | Worse than v1. |

**Code location of every one of these architectures**: `gmi/model.py`, class `STAIRTr` (`use_skip_decoder`, `use_global`/`n_global` constructor flags cover v2b-skip and v3-global; v2a's overlapping-patch behavior is the `patch_mode` argument; v2-temporal is `temporal_mode="calendar"` vs. `"learned"`). **This file is currently uncommitted in git — see §10, this is the single most urgent action item in this whole document.**

---

## 7b. Three more architecture experiments from the earlier pseudo-composite phase (§2b), plus one real result from the current methodology

**A-C below all belong to the earlier, since-abandoned synthetic Gaussian-composite phase described in §2b** — 40×40px patches, pseudo-ground-truth target, FRLAND/FRLANDICE included as static input. They were real, substantive, completed experiments with no existing writeup anywhere before this document (not in the Claude-artifact Ledger, not in any presentation deck). They use a *different* task/metric convention (gap RMSE/easy RMSE on held-out masked pixels within a patch) than the real-values-only t±2 inpainting lineage in §3-§7 (7-15K pooled RMSE) — **the numbers below are not directly comparable to §3's leaderboard, and are not a test of the current methodology.** Only item D is from the current, real-values-only methodology and belongs in §3's leaderboard directly.

**A. Masking/normalization ablation series** (the original/"current" UNet architecture, in this early phase's own numbering: Config 0→1→2→3): `checkpoints_ablation_0_baseline` ("Config 0," raw MSE, no norm, no mask: gap/easy RMSE 6.46K/5.25K) → `checkpoints_ablation_1_norm` ("Config 1," +normalization: 4.84K/3.77K — the single largest improvement of the four) → `checkpoints_ablation_2_mask_uniform` ("Config 2," +mask, uniform gap-weight: 4.64K/3.52K — a smaller further improvement) → `checkpoints_masked_v1` ("Config 3," +4× gap-weighting, the "full objective": 4.37K/4.07K patch-level, but 4.92K/4.32K on full-map — a real patch→full-map generalization gap). Note the gap-weighting tradeoff measured directly: it improves gap-pixel accuracy but makes non-gap pixels *worse* (buys balance between the two, not a free win).

**B. `UNetPaper`** (new class in `gmi/model.py`, uncommitted) — a faithful reproduction of Jang et al. 2024's Fig. 5 topology (3 encoder levels at 8/16/32 filters + a 4th 64-filter stage that IS the bottleneck with Dropout(0.5), no extra pooling/channel-doubling stage that this project's own `UNet` class adds beyond the paper). This comparison exists because **no comment or note in the original code ever explained the extra pooling layer or the wider bottleneck** — it was written that way in the very first commit and never checked against the paper's own figure until this investigation. `checkpoints_ablation_4a_paper_baseline` ("Config 4a," baseline objective: 5.74K/4.23K patch, 6.86K/6.95K full-map — **worse full-map generalization than the current architecture**, and was still improving when training stopped at epoch 100 — likely undertrained) vs. `checkpoints_ablation_4b_paper_full` ("Config 4b," full objective: 4.15K/3.81K patch, 4.19K/3.67K full-map — **generalizes to full-map essentially as well as patch-level**, unlike baseline). `train.py` has `--architecture {current,paper}` to select this.

**C. 240px fine-tune**: `checkpoints_240ft_v1`, initialized from `checkpoints_masked_v1`'s ("Config 3") weights and fine-tuned on 240px crops specifically to fix that model's patch→full-map degradation, motivated directly by the receptive-field finding in §2b (140px receptive field > 40px training patch). Result: patch 4.16K/3.98K, full-map 4.25K/3.90K — the fix worked.

**D. ConvNeXtV2-UNet** (current, real-values-only methodology) (`experiments_convnextv2/`, standalone, not integrated into `train.py`): Config 2's exact macro topology (4 encoder levels + bottleneck, same filter widths, same skip pattern) with each plain conv block replaced by a ConvNeXtV2 block (Woo et al. 2023: depthwise 7×7 conv, LayerNorm, inverted-bottleneck MLP, GELU, GRN). Downsampling via strided conv instead of MaxPool. **Result: 7.231K pooled RMSE** (early-stopped cleanly at epoch 80, patience 15, best epoch 65) — beats Conv3D (7.373K) and Config 2 (7.53K), still behind STAIR-Tr v1 (7.053K). **This belongs in the §3 leaderboard directly** (same t±2 inpainting task/metric) and is a genuinely new, clean result nobody had written down anywhere before this document.

Also attempted, not completed: **PartialConv3D / STpconv** (`checkpoints_pconv3d`) — only 1 epoch recorded (8.98K), no log, no explanation on disk for why it stopped; this is the "genuine partial-conv 3D" idea flagged as "training overnight" in the 13-Oct-2026 deck and never followed up. **Static land-fraction channel variant** (`checkpoints_masked_static_v1`/`_v2`, `--use-static` flag) was tried on the current architecture; `_v2` (epoch 68) is marginally better than `_v1` (epoch 34) and should be treated as canonical if only one is kept.

---

## 8. The asc/desc-separated pilot — now has real, completed results

**Motivation**: every model in §3-§7 was trained on a "mixed" grid where ascending and descending passes are averaged into one daily value per pixel. This has no precedent in the literature (§1) and was directly measured to be a real problem: in a sample high-overlap region, ascending and descending Tb differ by a genuine, systematic **+1.5 to +3.3K** (not noise) across 4 channels — and 27.6% of the global grid gets contributions from *both* passes on a given day, meaning the "mixed" value for those pixels has no single coherent local-time identity at all.

**Two independent attempts exist. The first was abandoned; the second is the real, complete body of work.**

### 8a. First attempt (2026-11-04, abandoned) — `scripts/ascdesc_pilot/`
Built a 28ch/slot design (13 asc Tc + 13 desc Tc + 2 real per-pixel sunLocalTime channels), 26ch output, with data at `data_ascdesc_pilot/{train_ascdesc_15k.h5,val_ascdesc_3k.h5}`. **No training script was ever written for this, and no model was ever trained on it** — it was dropped after the data-build step, apparently in favor of restarting the idea from scratch two days later (§8b). The normalization stats for this data also have a known, never-fixed bug: the ascending sunLocalTime channel wraps at midnight (confirmed via histogram), so its stored arithmetic mean (16.59h) is meaningless — moot now, since nothing trains on this data, but flagged in case anyone resumes it instead of using §8b's data.

### 8b. Second attempt (2026-11-06 through 2026-11-18, complete) — `/lustre/home/mariyam/diagnostics/asc_desc_test/stairtr_pilot/`
A fully independent reimplementation (no code or data shared with 8a), carried through to real, converged results across 9 training runs. All runs: STAIR-Tr architecture, lr=1e-4, batch=8, AdamW, weight_decay=0.01, StepLR (step 10, γ=0.5), early-stop patience 10, seed 42 — only the ablated factor changes between runs, each confirmed to have stopped via normal early-stopping (none crashed).

**Three successive data-build iterations** (v1 "pilot" → "fixed" → "v3", 2026-11-06/08/09) — v3 is described in its own scripts as the "corrected" version (donor-overlay masking); the two earlier iterations' underlying data no longer exists on disk (overwritten by the v3 rebuild) and should be treated as superseded debugging steps, not independent results:

| Variant | Best epoch | val RMSE (own checkpoint) | Canonical full-val-set RMSE |
|---|---|---|---|
| mixed_pilot_v3 (13ch in, single-output, mixed target) | 52 | 7.125K | **7.4788K** (pooled, canonical evaluator) |
| ascdesc_pilot_v3 (26ch in — richer asc+desc input, but still a 13ch *mixed* target/output) | 52 | 7.133K | **7.4244K** |

**The actual answer to "does separating asc/desc help?" (canonical evaluator, full 2,016-patch val set): yes, but only by 0.054K pooled, and it is not a uniform win.** S2 channels (166V/H, 183±3/7V) and 23V/37H genuinely improve; most S1 channels (10V/H, 19V/H, 37V, 89V/H) get slightly *worse* — worst case 19H, +0.345K. Land and ocean both improve marginally (land 6.75→6.67K, ocean 7.24→7.10K). This is a real, measured, channel-dependent result — not the clean, large win the motivating +1.5-3.3K bias measurement might have suggested, because richer input alone doesn't force the model to actually *use* the asc/desc distinction.

**That "doesn't force the model to use it" problem was then tested directly and confirmed.** `train_stairtr_dual.py` reframed the task to *predict* ascending and descending separately (26ch out, not just richer input to a mixed target), using "Approach-B masking" (a single donor-overlay-shaped hidden region applied identically to both the asc-half and desc-half of each target slot, so coverage requires both passes to be jointly checkable — this is why `data_dual/` has fewer patches, 8,090 train/1,430 val, than `data/`'s 11,466/2,016). Result: `checkpoints_ascdesc_dual/`, best epoch 75, **8.638K pooled** — clearly worse in raw terms than the mixed-target runs above, because `check_ascdesc_separation.py` revealed why: the model's predicted asc-vs-desc contrast has only **38% of the magnitude of the real contrast** (ratio 0.382), with especially poor correlation on S1 channels (10-89GHz, corr 0.05-0.20) vs. partial recovery on S2 (166/183GHz, corr 0.39-0.61). **The model was collapsing toward predicting one averaged value for both passes even when explicitly asked for two** — a direct, measured confirmation of the original "temporal smearing" concern, now showing up as a *learning* difficulty, not just a data-construction one.

**A targeted architecture fix for exactly that collapse, and it works.** `model_chantoken.py` (`STAIRTrChanToken`) adds a third decoupled self-attention axis over *channels* (alongside the existing temporal and spatial axes) — direct response to the fact that plain `STAIRTr` merges all 26 channels via an early conv encoder before any attention runs, so attention never gets a chance to reason about channel identity at all. Trained identically to the plain dual run (only the model class differs — a controlled comparison): `checkpoints_ascdesc_chantoken/`, best epoch 36, **7.719K pooled — beats plain dual (8.691K canonical) on every single one of the 26 asc+desc channels**, by roughly 0.7-1.1K each. The separation-collapse metric improves substantially too: predicted-contrast ratio jumps from 0.382 to **0.795**, with much better correlation (e.g. 10V corr 0.09→0.31, 89H corr 0.13→0.70) — channel-as-token attention measurably, though not completely, fixes the collapse.

**One promising, genuinely incomplete thread**: narrowing to a single frequency (37V only, 2ch in/out, plain dual architecture — deliberately *not* chantoken, to isolate "does narrowing help" from "does channel-attention help") gives `checkpoints_ascdesc_dual_37V/`, best epoch 41, **6.514K** — the best raw number of any checkpoint in this whole pilot. But this was never run through a full quantitative val-set evaluator (only qualitative 4-way visual comparisons exist, dated 2026-11-18) and **single-channel + chantoken together was never tried** — this is the clearest next step if continuing this work.

Source diagnostic grids both attempts read from: `/lustre/home/mariyam/diagnostics/asc_desc_test/grids/{asc,desc,mixed}/2021/` (123 days: Jan/Apr/Jul/Oct 2021), built by `pass_split_gridding.py`, verified byte-identical to the production pipeline's own methodology for the mixed case.

---

## 9. Open questions, in priority order

1. **v2-sharp never produced a result** (§7) — worth re-running if continuing the STAIR-Tr blockiness/accuracy line of work; the idea (gradient-matching loss) was never actually tested, only attempted.
2. **The asc/desc pilot's most promising combination has never been tried** (§8b): single-frequency narrowing (37V, 6.514K, the best raw number in the whole pilot) and channel-as-token attention (which fixes the asc/desc collapse, 0.382→0.795 separation ratio) were each tested in isolation, never together. Also no full quantitative val-set evaluator was ever run on the 37V result — only qualitative visuals.
3. **Whether the 16px blockiness is the STAIR-Tr paper's own problem or this adaptation's** — the paper doesn't specify its own un-patchify method; the equivalence proof (§6) means any per-token-independent reconstruction carries the same risk. Can't be resolved without the paper's own output figures or code.
4. **PartialConv3D/STpconv** (`checkpoints_pconv3d`) — abandoned after 1 epoch, never diagnosed or retried.
5. **Why PICL still runs 2-5× worse than its source paper even in-region** — diurnal-timing effects were tested and ruled out (correlation to error: 0.023, 0.012). Untested candidates: instrument noise-floor differences; whether this GMI product applies any quality-flag filtering at all (the paper filters AMSR2 to QA>0.5, no equivalent found here).
6. **Whether a region-restricted Config 2/STAIR-Tr would show PICL's same catastrophic off-region collapse** (§5.2) — untested either way; convolution's shared spatial prior is a plausible but unverified reason it might not.
7. **Whether random patch sampling is actually representative** — raised, never measured, in the project's own early notes: patches are sampled at fully random locations/days (after the 43%-day-coverage bug in §2b was fixed). Should selection be more deliberate — stratified by season, latitude, or gap-depth — to guarantee diversity? Never tested whether random sampling is silently leaving out a systematic case.
8. **ConvNeXtV2's result (7.231K) is genuinely competitive** and was never compared head-to-head with STAIR-Tr on the full diagnostic suite (gap-size breakdown, boundary/interior split, SSIM, blockiness) the way Config2/Conv3D/PICL were — worth doing before concluding STAIR-Tr's attention is the best available mechanism.

---

## 10. URGENT — code state and what needs to be committed

As of 2026-12-10, `git status` on `/lustre/home/mariyam/GMI_project` (branch `repository-cleanup`, remote `https://github.com/kemelbaymariyam/GMI_project.git`) shows:

**Uncommitted, modified**: `gmi/model.py` (+758 lines — adds `UNetPaper`, `PartialConv2d`/`PartialConvUNet`, `PICLModel`, the entire `STAIRTr` family, `Conv3DUNet`, `PartialConv3DUNet` — **every architecture used since late September exists only in this uncommitted file**), `train.py` (+353 lines — adds `--architecture {current,paper}`, `--dropout`, `--init-weights`), `scripts/build_train_h5.py` and `scripts/build_val_h5.py` (HDF5 chunking performance fix: explicit `chunks=(1, *sample_shape)` instead of h5py's auto-heuristic, which was "catastrophically slow at 240px" per the code's own comment).

**Never committed at all**: `experiments_convnextv2/`, `data_ascdesc_pilot/` (note: contains two files >25GB and >130GB — do **not** attempt to git-add these; they belong in `.gitignore` alongside `checkpoints*/`), `scripts/ascdesc_pilot/`, `preprocessing/compute_normalization_stats.py`, `preprocessing/derive_masks_and_stats.py`, three `scripts/orchestrate_*.sh` files, and `gmi/model.py.bak_before_conv3d`.

**Already permanently lost** (not recoverable from git, since never committed): the actual run/training scripts for the PICL/STAIR-Tr-family/Conv3D/PartialConv3D experiments. Only the model *class definitions* survive (in the still-uncommitted `gmi/model.py`) — the CLI orchestration, data loading, and training-loop code for those specific runs is gone. (The earlier May-June UNet lineage's scripts *are* still recoverable via `git show <commit-before-6b13c6a>:<filename>`, since they were committed before being deleted in cleanup commit `6b13c6a`.)

**Immediate recommendation**: commit `gmi/model.py`, `train.py`, `scripts/build_train_h5.py`, `scripts/build_val_h5.py` now, before anything else happens to this working directory. Then commit the never-tracked small files (exclude the two large pilot H5 files). This is the single highest-value action remaining for making this project's code actually survive past this researcher's departure.

There is also one stray, almost-certainly-accidental untracked file at the repo root, literally named `"ource files ===\""` — looks like a shell-redirection typo, not real content. Safe to delete, should not be committed.

---

## 11. Where everything lives

- **Code**: `/lustre/home/mariyam/GMI_project` (git remote: `https://github.com/kemelbaymariyam/GMI_project.git`, branch `repository-cleanup`)
  - `gmi/model.py` — every model class (see §10 on commit status)
  - `scripts/ascdesc_pilot/` — the new pilot's crop-extraction script, norm-stats script, and full design plan
  - `experiments_convnextv2/` — standalone ConvNeXtV2 experiment, not yet integrated into `train.py`
- **Conda env with torch/GPU support**: `/lustre/home/mariyam/miniconda3/envs/gmi_torch_new/bin/python3` (the bare system `python3` has no torch; it does have `python-pptx`, useful for re-extracting any future presentation deck's text)
- **Production training/val data** (t±2, mixed asc/desc): `/lustre/home/mariyam/GMI_1C-R/inpainting_fixed/train_inpaint_tk2_70k.h5` (+ `_masks.h5`), `val_inpaint_tk2_9k.h5` (+ `_masks.h5`), norm stats `norm_stats_config1b.json`
- **Asc/desc pilot, first/abandoned attempt (§8a)**: `/lustre/home/mariyam/GMI_project/data_ascdesc_pilot/` and `/lustre/home/mariyam/GMI_project/scripts/ascdesc_pilot/` (in git)
- **Asc/desc pilot, second/complete attempt (§8b) — the one with real results**: `/lustre/home/mariyam/diagnostics/asc_desc_test/stairtr_pilot/` (**not in git** — scripts, checkpoints, data, and figures all live only here; consider committing at least the `.py` scripts before this directory is at any risk)
- **Asc/desc diagnostic source grids**: `/lustre/home/mariyam/diagnostics/asc_desc_test/grids/{asc,desc,mixed}/2021/`
- **Raw daily gridded product** (real swath gaps, full-map work): `/lustre/home/mariyam/GMI_1C-R/gmi_daily_gridded_gaps/{year}/GMI_dailyGriddedWithGaps_YYYYMMDD.nc`
- **Checkpoints**: `/lustre/home/mariyam/GMI_project/checkpoints_<name>/best_<name>.pt` — each stores its own `args`, `epoch`, and a val-RMSE key (name varies: `val_rmse_kelvin`, `val_rmse_K`, or just `val_loss` for the earliest runs) — always check these directly rather than assume which run produced a number
- **Reference papers** (real PDFs, kept on disk — these are public literature, not meeting records): `/home/mariyam/*.pdf`, including `STAIR-Tr_Transformer-Based_Gap_Filling_for_Multiso.pdf`, `earthformer.pdf`, the PICL paper (`A_Time_Series_Method_With_Physically_Guided_Selection_...pdf`), the STpconv paper (`2208.08781v1.pdf`), and two more cited in §1 (SMAP salinity, `remotesensing-18-02256.pdf`)
- **Meeting decks**: all content from every meeting presentation (2026-09-01 through 2026-12-10) has been read and consolidated into this document — §1 and §5.3 come from the two most recent decks, §2/§2b/§7b from the earliest ones (the original methodology-change and ablation-series decks). The source `.pptx` files themselves are not preserved separately after this consolidation — this document is the durable record of their content.
- **The Gap-Fill Ledger** (Claude artifact, richer visual gallery/global-map images than this document, but tied to a Claude account — treat this markdown file as the one guaranteed to survive): `https://claude.ai/artifact/GhRHK8zA6br19gsCtUxJE3`
