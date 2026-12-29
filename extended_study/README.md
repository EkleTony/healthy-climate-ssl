# Extended study (20 datasets, fair baselines, ablations)

NumPy re-implementation of GeoModRank plus the controls reported in the paper.
Requires numpy, scipy, scikit-learn, matplotlib. No PyTorch needed.

    python geo.py                 # finite-difference gradient check
    python study.py 0             # even seeds (0, 2, ..., 18)
    python study.py 1             # odd seeds
    python stats.py               # Wilcoxon tests with Holm correction
    python make_table_figure.py   # main table and label-budget figure

`results/` holds the saved output for seeds 0-19. `study.py` skips seeds that already have a file there.
