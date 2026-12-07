"""
INPEFA of a well log and its characteristics after Li et al. (2023).

Reference: Li, W., Zhang, J., Xie, J., Xia, Y. & He, Y. (2023). Application of
the Wavelet Transform and INPEFA in Sequence Stratigraphy. ACS Omega 8,
3441-3451. https://doi.org/10.1021/acsomega.2c07367

INPEFA (sec. 3.1):
  (1) maximum entropy spectral analysis (MESA) predicts each log value;
  (2) PEFA = real value - MESA estimate;
  (3) INPEFA = PEFA integrated.
The MESA prediction is a Burg prediction-error filter of order PEF_ORDER,
applied to the unsmoothed log. Our own choices, not stated in the paper:
each sample is predicted from the samples below it, the error is integrated
from the base upward, and the curve is scaled to max |INPEFA| = 1.

Characteristics and their meaning (Table 2), read going up the hole -- our
assumption, the table gives no direction. (The table prints "infection
point"; read here as inflection point.)
  positive trend             value increasing        the process of water entering
  negative inflection point  value reaches maximum   possible flooding surface
  negative trend             value decreasing        the process of water retreat
  positive inflection point  value reaches minimum   sequence boundary

Inflection points are picked at three scales (SCALES); the trend between two
neighbouring inflection points is positive or negative.
"""

import numpy as np
import pandas as pd
from scipy import signal
from scipy.signal import find_peaks
from spectrum.burg import _arburg2

PEF_ORDER = 32

POS_TREND = "positive trend"
NEG_INFL = "negative inflection point"
NEG_TREND = "negative trend"
POS_INFL = "positive inflection point"

# characteristic -> (mathematical meaning, geological meaning), Li et al. Table 2
TABLE2 = {
    POS_TREND: ("logging response value increasing", "the process of water entering"),
    NEG_INFL: ("logging response value reaches maximum value", "possible flooding surface"),
    NEG_TREND: ("logging response value decreasing", "the process of water retreat"),
    POS_INFL: ("logging response value reaches minimum value", "sequence boundary"),
}

# Picking scales: (minimum spacing between two inflection points of the same
# kind, ft; minimum swing as a fraction of the curve's range). Tuned on the
# wells in data/ to give about 3 / 11 / 25 inflection points per 1000 ft.
# These are picking settings, not values from the paper.
SCALES = {"long_term": (300.0, 0.10),
          "medium_term": (100.0, 0.05),
          "short_term": (40.0, 0.03)}


def meaning(characteristic):
    """'positive trend (the process of water entering)' etc."""
    return f"{characteristic} ({TABLE2[characteristic][1]})"


def pefa_inpefa(log, order=PEF_ORDER):
    """
    PEFA and INPEFA of one log in top-first depth order. Each sample is
    predicted by a causal Burg filter from the `order` samples below it; the
    first `order` errors (too little history) are set to 0. Returns
    (pefa, inpefa), INPEFA scaled to max |INPEFA| = 1.
    """
    x = np.asarray(log, dtype=float)
    base_first = (x - x.mean())[::-1]
    a = _arburg2(base_first, order)[0].real          # [1, a1, ..., ap]
    pe = signal.lfilter(a, [1.0], base_first)
    pe[:order] = 0.0
    inp = np.cumsum(pe)
    inp /= np.abs(inp).max() + 1e-12
    return pe[::-1], inp[::-1]


def inflection_points(curve, step_ft, scale):
    """
    Indices and kinds of the inflection points of one scale: a maximum is a
    negative inflection point, a minimum a positive one. They alternate: of
    two neighbours of the same kind only the more extreme is kept.
    """
    spacing_ft, swing = SCALES[scale]
    distance = max(1, int(round(spacing_ft / step_ft)))
    prominence = swing * (curve.max() - curve.min())
    picks = []
    for kind, sign in ((NEG_INFL, 1.0), (POS_INFL, -1.0)):
        idx, _ = find_peaks(sign * curve, prominence=prominence, distance=distance)
        picks += [(i, kind) for i in idx]
    kept = []
    for i, kind in sorted(picks):
        if kept and kept[-1][1] == kind:
            j = kept[-1][0]
            if (curve[i] > curve[j]) if kind == NEG_INFL else (curve[i] < curve[j]):
                kept[-1] = (i, kind)
            continue
        kept.append((i, kind))
    return kept


def characteristics(curve, step_ft, scale):
    """
    One Table 2 characteristic per sample at one scale: the inflection
    point's kind at the inflection samples, elsewhere the trend of the
    interval the sample sits in (INPEFA rising upward = positive trend).
    """
    n = len(curve)
    points = inflection_points(curve, step_ft, scale)
    out = np.empty(n, dtype=object)
    bounds = [0] + [i for i, _ in points] + [n - 1]
    for top, base in zip(bounds[:-1], bounds[1:]):
        rising_up = curve[top] > curve[base]            # top is shallower
        out[top:base + 1] = POS_TREND if rising_up else NEG_TREND
    for i, kind in points:
        out[i] = kind
    return out


def well_table(depth, gr, step_ft):
    """
    The per-well output table: DEPTH, GR, PEFA, INPEFA, and for every scale
    the characteristic of each sample and its geological meaning.
    """
    pefa, inp = pefa_inpefa(gr)
    table = pd.DataFrame({"DEPTH": depth, "GR": gr, "PEFA": pefa, "INPEFA": inp})
    for scale in SCALES:
        ch = characteristics(inp, step_ft, scale)
        table[scale] = ch
        table[f"{scale}_meaning"] = [TABLE2[c][1] for c in ch]
    return table
