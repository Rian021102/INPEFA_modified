"""
Gamma-ray log motifs (Emery & Myers 1996) within INPEFA intervals.

Reference: Emery, D. & Myers, K. J. (eds.) (1996). Sequence Stratigraphy.
Blackwell Science, Oxford. Gamma-ray log shapes:
  cylindrical  blocky: GR low and steady, no trend
  funnel       GR decreasing upward (cleaning / coarsening upward)
  bell         GR increasing upward (fining upward)
  symmetrical  GR decreasing then increasing upward, or the reverse
  serrated     GR spiky about a steady mean (interbedded sand and shale)
Emery & Myers caution that GR responds to clay (and K-feldspar, mica,
uranium), not grain size: a motif suggests a depositional setting, it does
not prove one.

The motif is read on the GR log, not on INPEFA: integration turns a block
into a ramp and smooths out serration. INPEFA only supplies the intervals:
the GR between two neighbouring inflection points of one scale (inpefa.py)
gets one motif. Intervals thinner than MIN_SAMPLES samples get NO_MOTIF.

Classification (our own; the book shows example shapes, no numbers). GR is
scaled by the well's GR range (5th-95th percentile) and a quadratic in
height above the interval base is fitted:
  trend  = fitted GR at the top minus at the base (straight-line part)
  bow    = how far the quadratic bulges from that straight line at its
           turning point, if the turning point is in the middle 60%
  rough  = standard deviation of GR about the quadratic
  1. |bow| >= BOW_MIN and |bow| > |trend| / 2       -> symmetrical
  2. trend <= -TREND_MIN                             -> funnel
     trend >= +TREND_MIN                             -> bell
  3. no trend, rough >= ROUGH_MIN                    -> serrated
  4. no trend, smooth, mean GR below the well median -> cylindrical
  5. no trend, smooth, shaly                         -> NO_MOTIF (flat shale)
"""

import numpy as np

from inpefa import inflection_points

CYLINDRICAL, FUNNEL, BELL, SYMMETRICAL, SERRATED = (
    "cylindrical", "funnel", "bell", "symmetrical", "serrated")
NO_MOTIF = "none"
MOTIF_SCALES = ("medium_term", "short_term")   # Emery & Myers motifs are tens of ft

MIN_SAMPLES = 8
TREND_MIN = 0.20     # fraction of the well's GR range
BOW_MIN = 0.25
ROUGH_MIN = 0.20  # median roughness on these wells is ~0.15-0.19


def classify(depth, gr, scale_lo, scale_hi, clean_cut):
    """Motif of one interval (depth increasing downward) and its numbers."""
    if len(gr) < MIN_SAMPLES:
        return NO_MOTIF, np.nan, np.nan, np.nan
    g = (np.asarray(gr, float) - scale_lo) / (scale_hi - scale_lo)
    h = (depth.max() - np.asarray(depth, float)) / (depth.max() - depth.min())  # 0 base, 1 top
    c2, c1, c0 = np.polyfit(h, g, 2)
    trend = c1 + c2                                   # fit(top) - fit(base)
    rough = float(np.std(g - np.polyval([c2, c1, c0], h)))
    bow = 0.0
    if c2 != 0:
        hv = -c1 / (2 * c2)                           # turning point
        if 0.2 <= hv <= 0.8:
            bow = np.polyval([c2, c1, c0], hv) - (c0 + trend * hv)
    if abs(bow) >= BOW_MIN and abs(bow) > abs(trend) / 2:
        motif = SYMMETRICAL
    elif trend <= -TREND_MIN:
        motif = FUNNEL
    elif trend >= TREND_MIN:
        motif = BELL
    elif rough >= ROUGH_MIN:
        motif = SERRATED
    elif np.mean(gr) < clean_cut:
        motif = CYLINDRICAL
    else:
        motif = NO_MOTIF
    return motif, trend, bow, rough


def motifs(depth, gr, inpefa, step_ft, scale):
    """
    One motif per sample at one scale: every sample gets the motif of the
    interval between the two inflection points around it (an inflection
    sample belongs to the interval below it; the ends of the log count as
    interval bounds).
    """
    depth, gr = np.asarray(depth, float), np.asarray(gr, float)
    lo, hi = np.percentile(gr, [5, 95])
    clean_cut = np.median(gr)
    bounds = [0] + [i for i, _ in inflection_points(inpefa, step_ft, scale)] + [len(gr)]
    out = np.full(len(gr), NO_MOTIF, dtype=object)
    for top, base in zip(bounds[:-1], bounds[1:]):
        if base > top:
            out[top:base] = classify(depth[top:base], gr[top:base], lo, hi, clean_cut)[0]
    return out
