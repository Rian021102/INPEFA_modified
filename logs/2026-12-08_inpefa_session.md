# INPEFA well-correlation session log — 2026-12-08

Third working session with Claude Code on `INPEFA_modified`, continuing from
`logs/2026-12-07_inpefa_session.md`. The full raw transcript is kept by Claude Code in
`~/.claude/projects/-home-rianr-pypro-myvenv-INPEFA-modified/6f4d2af2-ec2d-4ed1-9b4c-4fc8a7c54392.jsonl`.

State at the end of the session:
- Work now focuses only on the original `src/` pipeline.
- Not committed: `src/motifs.py` (new), changes to `src/mainpefa.py`, `src/plots.py`,
  `README.md`; the session logs; two PDFs in `literature/` (Wheeler 2015, Baville 2022).
- `backup/` (gitignored) now also holds `2026-12-08_before_marker_fix/` (trend-DTW code before
  the marker-picking fix) and `2026-12-08_src_trend_dtw/` (the whole experimental folder after
  the fix).

---

## 1. Requests and outcomes, in order

| # | Request | Outcome |
|---|---------|---------|
| 1 | Pull out yesterday afternoon's conversation | Summarized 7 Dec 14:54–16:55 (log items 4–18) from the 7 Dec log and transcript. |
| 2 | Scrap the correlation, go ahead with the marker picking | First read as: remove the multi-well panel / link network / groups (`multiwell.py`) and fix the per-pair marker re-picking in `src_trend_dtw/`. Done and rerun: markers picked once per whole well, cut to each pair's shared range (thickness capped at the range edge), noise wells treated the same; all 785 ties on whole-well markers; long-term sta-8 – sta-14 p 0.007; triple consistency 64% vs 48% chance (long-term). |
| 3 | "I meant scrap `src_trend_dtw` and focus on the original `src`" | `src_trend_dtw/` moved to `backup/2026-12-08_src_trend_dtw/`; `csv_out/trend_dtw/`, `image_output/trend_dtw/` deleted. The re-picking issue does not exist in `src/` (markers picked once per whole well in `well_table`; the DTW compares curves, not markers). `src/` outputs regenerated; results unchanged (best pair sta-12 – sta-17rd3, p 0.008, q 0.62). |
| 4 | Would adding Emery & Myers GR motifs (cylindrical, funnel, bell, symmetrical, serrated) be a good idea? | Yes, if the motif is read on **GR** inside INPEFA intervals, not on the INPEFA curve (integration turns a block into a ramp and removes serration). Use medium/short-term intervals (motifs are tens of ft). Gives a check of the INPEFA labels (positive trend ≈ bell, negative ≈ funnel) and adds cylinder / symmetrical / serrated. Caveats: GR shape ≠ grain size; thresholds are ours; does not change DTW; it relaxes the "Li et al. only" condition, so kept in a separate column. |
| 5 | Add it as a separate column | `src/motifs.py`; `<scale>_motif` columns for medium- and short-term; check printed per run. |
| 6 | Add the motifs to the wells figure | Motif track (M / S halves) between GR and INPEFA in `inpefa_wells.png`; separate legend. |
| 7 | Save this conversation to the session log | This file. |

---

## 2. GR motifs (`src/motifs.py`)

Reference: Emery, D. & Myers, K. J. (eds.) (1996). *Sequence Stratigraphy*. Blackwell Science,
Oxford.

- Intervals: between neighbouring INPEFA inflection points at each scale in
  `MOTIF_SCALES = ("medium_term", "short_term")`; every sample gets its interval's motif.
- GR scaled by the well's 5th–95th percentile range; quadratic fit over height in the interval:
  `trend` (top minus base of the straight-line part), `bow` (bulge at a turning point in the
  middle 60%), `rough` (std of GR about the fit).
- Rules: |bow| ≥ `BOW_MIN` 0.25 and |bow| > |trend|/2 → symmetrical; trend ≤ −`TREND_MIN` 0.20
  → funnel; ≥ +0.20 → bell; else rough ≥ `ROUGH_MIN` 0.20 → serrated; else mean GR below the
  well median → cylindrical; else `none` (flat shale). Fewer than `MIN_SAMPLES` 8 → `none`.
- Thresholds are our own (the book shows shapes, no numbers), chosen by comparing three
  settings on the 13 wells (0.15/0.12 made ~a third of intervals symmetrical and most flat ones
  serrated, because median roughness here is 0.15–0.19).
- Sharp top/base contacts of a cylinder are not checked.

Check (share of samples, printed by `motif_check` in `mainpefa.py`):

| Scale | INPEFA trend | Motifs |
|---|---|---|
| medium | positive (expect bell) | serrated 36%, none 25%, bell 21%, symmetrical 8%, funnel 7%, cylindrical 3% |
| medium | negative (expect funnel) | funnel 31%, symmetrical 28%, serrated 20%, cylindrical 15%, bell 6% |
| short | positive (expect bell) | none 36%, bell 31%, symmetrical 15%, serrated 9%, cylindrical 5%, funnel 4% |
| short | negative (expect funnel) | funnel 43%, symmetrical 24%, cylindrical 18%, serrated 8%, bell 3%, none 3% |

Bells sit almost only in positive trends and funnels in negative trends: supports the upward
reading of Li et al. Table 2. Medium-term positive trends are often serrated or flat shale;
short-term intervals separate the motifs better.

Figure: `image_output/inpefa_wells.png` — per well GR | motif (M = medium, S = short) | INPEFA.
Colours: cylindrical gold, funnel orange, bell purple, symmetrical teal, serrated grey, blank =
none. INPEFA ticks now ±0.5. Visible example: upper sta-17rd3 (to ~6,850 ft) mostly blank at
medium-term (flat shaly GR).

## 3. Current `src/` layout

`mainpefa.py` (settings, run, `motif_check`), `inpefa.py` (INPEFA, Li et al. Table 2),
`motifs.py` (Emery & Myers motifs), `dtw_similarity.py` (banded MD DTW vs noise), `plots.py`
(`inpefa_wells.png`, `dtw_matrix.png`). Per-well CSV columns: DEPTH, GR, PEFA, INPEFA, per scale
`<scale>`, `<scale>_meaning`, then `medium_term_motif`, `short_term_motif`. README updated.

## 4. Open items

1. Commit `src/motifs.py`, `src/mainpefa.py`, `src/plots.py`, `README.md` and the logs (user to
   decide); decide on the two new PDFs.
2. Motif thresholds may need tuning against core / cuttings descriptions if available.
3. Still useful from 7 Dec: well coordinates, pressure groups, one trusted marker per well, or
   TVDSS conversion.
