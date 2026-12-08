"""
INPEFA well correlation: run this.

  python src/mainpefa.py [folder with .las files]      (default: data/)

For every well: GR between TOP_FT and BASE_FT (measured depth) -> INPEFA ->
Li et al. (2023) Table 2 characteristic of every sample at three scales
(inpefa.py), and the Emery & Myers (1996) gamma-ray motif of every
medium- and short-term INPEFA interval, read on the GR log (motifs.py). Then every pair of wells is compared by banded DTW over the
depths both share and scored against noise (dtw_similarity.py).

Outputs
  csv_out/<well>.csv            DEPTH, GR, PEFA, INPEFA, and per scale
                                (long_term, medium_term, short_term) the
                                characteristic and its geological meaning;
                                per scale in MOTIF_SCALES the GR motif
                                (<scale>_motif)
  csv_out/dtw_similarity.csv    one row per pair of wells
  image_output/inpefa_wells.png all wells side by side
  image_output/dtw_matrix.png   well-by-well DTW matrix
"""

import re
import sys
from pathlib import Path

import lasio
import numpy as np

from dtw_similarity import depth_grid, noise_curves, pairwise_similarity, to_grid
from inpefa import POS_INFL, NEG_INFL, NEG_TREND, POS_TREND, SCALES, well_table
from motifs import BELL, FUNNEL, MOTIF_SCALES, motifs
from plots import plot_dtw_matrix, plot_wells

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
CSV_DIR = ROOT / "csv_out"
IMAGE_DIR = ROOT / "image_output"

TOP_FT, BASE_FT = 6000.0, 9000.0   # interval, measured depth; cut BEFORE INPEFA
GR_NAMES = ("GR", "GAMMA")         # gamma-ray mnemonics accepted, any case

GRID_FT = 10.0                     # DTW depth grid spacing
BAND_FT = 300.0                    # Sakoe-Chiba band, +/- ft
MIN_SHARED_FT = 500.0              # pairs sharing less depth are not compared
NOISE_CURVES = 400                 # noise INPEFA curves behind the reference
NOISE_TRIALS = 1000                # noise pairs per shared length
Q_MAX = 0.10                       # a pair is "similar" at BH q below this
SEED = 0


def find_wells(folder):
    """{well name: path} for every .las in the folder, natural order
    (WELL-2 before WELL-10); a trailing _Logs is dropped from the name."""
    def key(p):
        return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", p.stem)]
    paths = sorted((p for p in Path(folder).iterdir() if p.suffix.lower() == ".las"), key=key)
    if not paths:
        raise FileNotFoundError(f"No .las files in {folder}")
    return {re.sub(r"_logs$", "", p.stem, flags=re.IGNORECASE): p for p in paths}


def load_gr(path):
    """DEPTH and GR between TOP_FT and BASE_FT: nulls and values outside
    0-300 API dropped, sorted by depth."""
    df = lasio.read(path).df().reset_index()
    names = {str(c).upper(): c for c in df.columns}
    gr = next((names[n] for n in GR_NAMES if n in names), None)
    if gr is None:
        raise KeyError(f"{Path(path).name}: no gamma-ray curve among {list(df.columns)}")
    df = df.rename(columns={gr: "GR"})[["DEPTH", "GR"]].dropna()
    df = df[df["GR"].between(0, 300) & df["DEPTH"].between(TOP_FT, BASE_FT)]
    if df.empty:
        raise ValueError(f"{Path(path).name}: no GR between {TOP_FT:g} and {BASE_FT:g} ft")
    return df.sort_values("DEPTH").reset_index(drop=True)


def motif_check(tables):
    """Share of the samples in INPEFA positive / negative trends that carry
    each GR motif: a positive trend (GR above its prediction going up)
    should mostly be a bell, a negative trend a funnel."""
    for scale in MOTIF_SCALES:
        print(f"\nGR motifs in {scale} INPEFA trends (share of samples):")
        for trend, expect in ((POS_TREND, BELL), (NEG_TREND, FUNNEL)):
            m = np.concatenate([t.loc[t[scale] == trend, f"{scale}_motif"].to_numpy()
                                for t in tables.values()])
            vals, n = np.unique(m, return_counts=True)
            share = "  ".join(f"{v} {c / len(m):.0%}" for v, c in
                              sorted(zip(vals, n), key=lambda x: -x[1]))
            print(f"  {trend:<15s} (expect {expect}): {share}")


def main(folder=DATA_DIR):
    CSV_DIR.mkdir(exist_ok=True)
    IMAGE_DIR.mkdir(exist_ok=True)
    wells = find_wells(folder)
    print(f"{len(wells)} wells, {TOP_FT:g}-{BASE_FT:g} ft MD")

    tables, steps = {}, []
    for well, path in wells.items():
        df = load_gr(path)
        step = float(np.median(np.diff(df["DEPTH"])))
        steps.append(step)
        tables[well] = t = well_table(df["DEPTH"].to_numpy(), df["GR"].to_numpy(), step)
        for scale in MOTIF_SCALES:
            t[f"{scale}_motif"] = motifs(t["DEPTH"], t["GR"], t["INPEFA"].to_numpy(), step, scale)
        t.to_csv(CSV_DIR / f"{well}.csv", index=False)
        counts = "  ".join(f"{s}: {t[s].isin([POS_INFL, NEG_INFL]).sum()}" for s in SCALES)
        print(f"  {well:>10s} {t['DEPTH'].iloc[0]:.0f}-{t['DEPTH'].iloc[-1]:.0f} ft, "
              f"inflection points  {counts}")
    plot_wells(tables, TOP_FT, BASE_FT, IMAGE_DIR / "inpefa_wells.png")
    motif_check(tables)

    grid = depth_grid(TOP_FT, BASE_FT, GRID_FT)
    on_grid = {w: to_grid(t["DEPTH"], t["INPEFA"], grid) for w, t in tables.items()}
    step = float(np.median(steps))
    raw_depth = np.arange(TOP_FT, BASE_FT + step / 2, step)
    pool = noise_curves(NOISE_CURVES, len(raw_depth), raw_depth, grid, SEED)
    pairs = pairwise_similarity(on_grid, grid, pool, radius=int(round(BAND_FT / GRID_FT)),
                                min_samples=int(round(MIN_SHARED_FT / GRID_FT)) + 1,
                                trials=NOISE_TRIALS, seed=SEED)
    pairs["similar"] = pairs["q"] < Q_MAX
    pairs.to_csv(CSV_DIR / "dtw_similarity.csv", index=False)
    plot_dtw_matrix(list(tables), pairs, BAND_FT, Q_MAX, IMAGE_DIR / "dtw_matrix.png")

    print(f"\nDTW similarity, most similar first (similar = q < {Q_MAX:g}):")
    for _, r in pairs.dropna(subset=["z_vs_noise"]).sort_values("z_vs_noise").head(10).iterrows():
        print(f"  {r['well_a']:>10s} - {r['well_b']:<10s} {r['shared_ft']:5.0f} ft shared  "
              f"z {r['z_vs_noise']:+.2f}  p {r['p']:.3f}  q {r['q']:.3f}"
              f"{'  SIMILAR' if r['similar'] else ''}")
    print(f"\nWrote {CSV_DIR} and {IMAGE_DIR}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else DATA_DIR)
