# Integrated Prediction Error Filter Analysis (INPEFA)

## Please note, this is not my original work, this work belongs to Gabriel Powericho Luo DaelyView,
whose work, I simply forked from his repository https://github.com/daeIy/PyNPEFA . Please refer his work here, and I think he's done awsome jobs. His work also based on  based on l1 trend filtering algorithm by
    Kwangmoo Koh, Seung-Jean Kim and Stephen Boyd.
    https://web.stanford.edu/~boyd/papers/l1_trend_filter.html , please spare time visiting the link I'm sharing here. 

So what's my contribution? Just provided the streamlit application. So you can use this apps easliy and you can use multiple LAS files that automatically processed and the result can be downloaded as csv file. You can access it here:
https://pyinpefa.streamlit.app/




## INPEFA well correlation (`src/`)

Computes one INPEFA curve per well from the gamma-ray log, labels every sample with the INPEFA
characteristics of Li et al. (2023), and measures how similar the wells are to each other by
dynamic time warping (DTW).

```
python src/mainpefa.py            # all .las files in data/
python src/mainpefa.py other/dir  # another folder
```

| File | What it does |
|---|---|
| `src/mainpefa.py` | Settings (depth interval, DTW band, ...), LAS loading, the run |
| `src/inpefa.py` | INPEFA (Burg prediction-error filter -> PEFA -> integrated) and the Table 2 characteristics |
| `src/motifs.py` | Emery & Myers gamma-ray motif of each medium- and short-term INPEFA interval, read on GR |
| `src/dtw_similarity.py` | Banded DTW between wells on measured depth, scored against noise |
| `src/plots.py` | The two figures |

Outputs:

- `csv_out/<well>.csv`: DEPTH, GR, PEFA, INPEFA and, for the long-, medium- and short-term scale,
  each sample's characteristic and geological meaning (Li et al. 2023, Table 2):
  positive trend (the process of water entering), negative inflection point (possible flooding
  surface), negative trend (the process of water retreat), positive inflection point (sequence
  boundary). For the medium- and short-term scale also `<scale>_motif`: the gamma-ray log
  motif (Emery & Myers 1996) of the INPEFA interval the sample sits in: cylindrical, funnel,
  bell, symmetrical, serrated, or none (too thin, or flat shale). The motif is read on GR, not
  INPEFA; the thresholds are our own (see `src/motifs.py`).
- `csv_out/dtw_similarity.csv`: per pair of wells, the depth they share, DTW distance, z-score
  against noise curves of the same length, p-value and Benjamini-Hochberg q.
- `image_output/inpefa_wells.png`: all wells side by side.
- `image_output/dtw_matrix.png`: well-by-well DTW matrix, read like a confusion matrix.

Reference: Li, W., Zhang, J., Xie, J., Xia, Y. & He, Y. (2023). Application of the Wavelet
Transform and INPEFA in Sequence Stratigraphy. *ACS Omega* 8, 3441-3451.
https://doi.org/10.1021/acsomega.2c07367
Emery, D. & Myers, K. J. (eds.) (1996). *Sequence Stratigraphy*. Blackwell Science, Oxford.

`app.py` and `PyNPEFAmain.py` are the Streamlit app above (original l1-trend-filter INPEFA); the
correlation in `src/` does not use them.
