# INPEFA well-correlation session log — 2026-12-07

Second working session with Claude Code on `INPEFA_modified`, continuing from
`logs/2026-12-04_inpefa_session.md` (that file also has short per-step notes for today in §6–§12).
The full raw transcript is kept by Claude Code in
`~/.claude/projects/-home-rianr-pypro-myvenv-INPEFA-modified/b7f98e7e-0f78-4a76-9440-7d48bc463186.jsonl`.

State at the end of the session:
- Committed by the user as `7ba3560 streamlining codes`: the refactored `src/` pipeline, README
  section, deletions of old scripts, the 4 Dec log, literature PDFs.
- Not committed: `src_trend_dtw/` (experimental copy), two new PDFs in `literature/`
  (Wheeler 2015, Baville 2022), today's log updates.
- `backup/2026-12-07_before_single_only/` (gitignored) holds the only copy of earlier code
  (l1 solver, wavelet module, depth-shift version, method comparison script).

---

## 1. Requests and outcomes, in order

| # | Request | Outcome |
|---|---------|---------|
| 1 | Pull out the earlier INPEFA conversation | Summarized from the 4 Dec log and memory. |
| 2 | Compare our INPEFA with Boyd's l1 trend filter and the GitHub version; put all wells in one figure | GitHub `PyNPEFAmain.inpefa()` runs l1 trend filtering in a cascade and uses GR **minus** the trends (high-pass) — opposite of what long-term INPEFA needs. Combined side-by-side figure replaced per-well figures. |
| 3 | Add the l1 option and compare with median | Boyd's primal-dual interior-point solver ported (matches cvxopt within 0.005 API, 0.02 s/well). Curves about equally good, but l1 breaks the PEFA spike test (piecewise-linear trend has no steps): tie points 99 → 57, field-wide surfaces 13 → 6. Median kept. |
| 4 | Fundamental difference l1 vs median; is median still INPEFA; cite sources | Both are pre-smoothers before the PEF; median keeps steps, l1 keeps kinks. **Correction found:** none of the papers builds INPEFA levels from smoothed logs — Ghosh & Banerjee use median filters only for spike persistence; Li et al., Ghosh, Yuan read the orders as nested trends in ONE INPEFA of the raw log. |
| 5 | Fix docstrings, add single-curve mode | Done. Single mode best per well (wavelet confirmation 34% vs 19% chance) but no well correlated. |
| 6 | Add a depth-shift step: delete outputs, single only, DTW only, Li et al. only for meanings, scrap surface correlation | Rebuilt pipeline: per-pair constant shift scan ±1,000 ft, scan-corrected noise null, joint offsets with loop closure. No pair passed q < 0.10; borderline sta-12 / sta-17rd3 / sta-38. |
| 7 | Depths are MD, not TVDSS — no shift; DTW similarity as confusion matrix like the original; use the four Li characteristics; scrap outputs | MD DTW matrix (distance + z vs noise), four characteristics labelled. No pair q < 0.10; best sta-12 vs sta-17rd3 (p 0.008). |
| 8 | Would a per-pair depth shift be wise? | Only for datum/structure offsets larger than the band; costs power; TVDSS conversion or one marker per well is better. Not added. |
| 9 | Scrap CSVs, add the four remarks to each well CSV, refactor and clean up | `src/` = `mainpefa.py`, `inpefa.py`, `dtw_similarity.py`, `plots.py`. Per-well CSV has, per scale, characteristic + geological meaning. Removed obsolete scripts and committed `__pycache__`. Kept `app.py` + root `PyNPEFAmain.py` (deployed Streamlit app). Results identical. User committed (`7ba3560`). |
| 10 | Can trends + inflection points be correlated with DTW, per the paper? | Li et al. correlate visually with seismic + cores; no paper pairs INPEFA trends with DTW. Literature search: Smith & Waterman 1980, Lineman et al. 1987, Wheeler 2015, Baville 2022, Lallier/Caumon; INPEFA multi-well: Nio et al. 1997, Semai Basin (ITB), CycloLog. |
| 11 | Suggestion → read Wheeler and Baville; work in a copy | Papers saved to `literature/`. `src/` copied to `src_trend_dtw/` (outputs to `csv_out/trend_dtw/`, `image_output/trend_dtw/`). |
| 12 | Trend DTW (marker level) | Markers = inflection points; same-kind only (Edwards 2017: transgressive ≠ regressive); thickness cost; gap cost (Baville); noise null; triple consistency (Wheeler). Nothing significant; consistency = chance. |
| 13 | Matched markers sta-8 vs sta-14 | Upper 6,150–6,700 ft: two SB–FS pairs within ~60 ft, near-identical interval thicknesses. 6,900–8,300 ft: opposite trends, no ties. |
| 14 | All-well correlation instead of pairs (one channel or separate tanks?) | Panel in DTW similarity order (LAS headers have no coordinates). |
| 15 | Use similarity order; link only connected wells, a well may link to several | Network: any pair with p < 0.10 linked; groups = connected components; arc diagrams. |
| 16 | Show medium-term panel → make two-well panels | Medium-term ties jumped ±200 ft within a pair (band too wide for ~100 ft marker spacing). |
| 17 | Add offset-change penalty and narrower band, rerun | Offsets now steady. Results in §3. |
| 18 | Show long-term panel | Described below; found a display inconsistency (§4). |

---

## 2. Current code

**`src/` (committed, the main pipeline)** — run `python src/mainpefa.py`:
- `inpefa.py`: INPEFA of raw GR (Burg PEF order 32, predicted from below, integrated from the
  base, normalized), inflection points at three scales (`SCALES`: long 300 ft / 0.10,
  medium 100 ft / 0.05, short 40 ft / 0.03), Li et al. 2023 Table 2 labels.
- `dtw_similarity.py`: banded DTW (±300 ft) on MD over shared depths, z / p / BH q vs noise.
- `plots.py`: `inpefa_wells.png`, `dtw_matrix.png`.
- Outputs: `csv_out/<well>.csv` (DEPTH, GR, PEFA, INPEFA, per scale `<scale>` and
  `<scale>_meaning`), `csv_out/dtw_similarity.csv`.

**`src_trend_dtw/` (not committed, experimental)** — run `python src_trend_dtw/mainpefa.py`:
- Everything in `src/`, plus `trend_dtw.py` (marker DTW) and `multiwell.py` (similarity order,
  links, groups, correlation lines); extra plots in its `plots.py`.
- Settings in its `mainpefa.py`: `TREND_SCALES`, `GAP_COST` 0.25, `TREND_BAND_FT` 150,
  `OFFSET_COST` 0.0025/ft (100 ft offset change = one skipped marker), `TREND_TRIALS` 1000,
  `P_LINK` 0.10, `PANEL_SCALES`.
- Outputs (`csv_out/trend_dtw/`, `image_output/trend_dtw/`): `trend_dtw_pairs.csv`,
  `trend_dtw_matches.csv`, `trend_dtw_consistency.csv`, `panel_links_<scale>.csv`,
  `panel_correlation_lines_<scale>.csv`, `trend_dtw_matrix.png`,
  `correlation_panel_<scale>.png`, `link_network_<scale>.png`, `pairs/<scale>/<a>_vs_<b>.png`.

Cost choices that are ours, not from the papers: thickness cost scaling (factor 4 = 1), gap
cost 0.25, offset cost 0.0025/ft, trend band 150 ft, picking thresholds.

---

## 3. Results (6,000–9,000 ft MD)

**Curve DTW (`src/`):** no pair q < 0.10. Most similar: sta-12 – sta-17rd3 (z −1.91, p 0.008),
sta-12 – sta-38 (p 0.024), sta-8 – sta-14 (p 0.056). Least similar: snt-1 1 with sta-14 /
sta-16 / sta-17rd3, sta-12 – sta-28, sta-17rd3 – sta-28.

**Trend DTW, final settings (offset penalty, 150 ft band):**
- Long-term: 5 links of 78 (~8 expected by chance): sta-8 – sta-14 (5 ties, p 0.006, q 0.47,
  z −3.74), sta-12 – sta-16 (p 0.029), sta-2 – sta-28 (p 0.041), sta-12 – sta-38 (p 0.080),
  snt-5 – sta-14 (p 0.096). Groups {sta-16, sta-12, sta-38}, {sta-8, sta-14, snt-5},
  {sta-28, sta-2}; unlinked snt-1 1, sta-10, sta-1st, sta-17rd3, sta-15.
- Medium-term: 11 links (~8 by chance), one 10-well group (unlinked sta-12, sta-15, snt-1 1);
  best sta-2 – sta-17rd3 (p 0.013).
- Triple consistency equals noise (46 vs 44% long-term; 39 vs 39% medium-term).

**Long-term panel (similarity order snt-1 1 – sta-10 – sta-16 – sta-12 – sta-38 – sta-8 –
sta-14 – snt-5 – sta-1st – sta-28 – sta-2 – sta-17rd3 – sta-15):**
- Blue group ties only below ~8,000 ft: SB 8,558 / FS 8,613 ft (sta-12) through sta-16 (8,459 /
  8,540) and sta-38 (8,439 / 8,507); sta-16 and sta-38 ~100 ft shallower than sta-12.
- Orange group ties the top 700 ft: SB–FS pairs at ~6,070–6,260 ft and ~6,560–6,750 ft through
  sta-8, sta-14, snt-5; plus SB sta-8 8,341 – sta-14 8,404.
- Green group: sta-2 6,956 / 7,528 / 7,576 ft – sta-28 7,082 / 7,662 / 7,725 ft (~130 ft
  deeper).
- No surface runs through more than three wells.

**Conclusions so far:**
- Only robust pair: **sta-8 – sta-14**, linked at both scales with similar offsets (+34 ft
  long-term, +68 ft medium-term), top or near top in every method; still not significant after
  correction for 78 pairs.
- **snt-1 1** is unlike almost every other well in every method.
- Groups are at chance level; with GR-INPEFA alone the data cannot decide between one
  connected body and separate tanks. INPEFA shows stratigraphic continuity, not pressure
  connectivity (sta-2 is pressure-isolated per the user's pressure data).

---

## 4. Known issue (not fixed)

Markers are re-picked on each pair's shared depth range, while the panel draws markers picked
on the whole well. Where a partner well is short, the picking threshold drops and extra
markers appear: e.g. the snt-5 – sta-14 tie at sta-14 7,621.5 ft, where the panel shows no
sta-14 long-term marker. Statistics are not biased (noise wells are picked the same way), but
the figure is misleading there. Proposed fix (awaiting the user's go-ahead): pick each well's
markers once on the whole well, cut to the shared range only for comparison, and treat the
noise wells identically.

---

## 5. Open items

1. Fix the per-pair re-picking (§4) and rerun the trend DTW.
2. Inputs that would settle the question: well coordinates or order along the field (none in
   the LAS headers), pressure groups, one trusted marker per well (to anchor DTW, as Baville
   anchors top and base markers), or TVDSS conversion (deviation surveys + KB).
3. Decide whether to commit `src_trend_dtw/` and the two new PDFs.
4. `literature/` is committed; check the PDF licences before pushing to a public repo.
5. Nio et al. 2005 (First Break 23(4)) and Edwards 2017 / Edwards et al. 2018 (Computers &
   Geosciences 111) not yet read.

## 6. References used today

- Li, W., Zhang, J., Xie, J., Xia, Y., He, Y. (2023). ACS Omega 8, 3441–3451.
  doi:10.1021/acsomega.2c07367 — INPEFA definition (sec. 3.1), Table 2.
- Ghosh, A., Banerjee, T. ONGC (SPG 2023 expanded abstract) — median smoothing for PEFA spikes.
- Yuan, R. et al. (2018). Open Geosciences 10, 79–86. doi:10.1515/geo-2018-0007.
- Kim, S.-J., Koh, K., Boyd, S., Gorinevsky, D. (2009). ℓ1 trend filtering. SIAM Review 51(2).
- Smith, T.F., Waterman, M.S. (1980). J. Geology 88(4), 451–457. doi:10.1086/628528.
- Wheeler, L. (2015). Automatic and simultaneous correlation of multiple well logs. MSc thesis,
  Colorado School of Mines. Wheeler & Hale (2014), SEG Expanded Abstracts,
  doi:10.1190/segam2014-0227.1.
- Baville, P. (2022). PhD thesis, Université de Lorraine; Baville et al. (2022), Marine and
  Petroleum Geology (HAL hal-03928044).
- Edwards, J. (2017). PhD thesis, Université de Lorraine (tel-01836225) — as cited by Baville.
- Lineman, Mendelson, Toksöz (1987), MIT ERL — dynamic depth warping.
