# SC663 project: Parts A and B

Sparse Gaussian network estimation: graphical lasso (own ADMM) vs neighbourhood selection (own lasso).

## Setup
    pip install numpy scipy scikit-learn pandas matplotlib pytest
    pip install -e .

## Run
    pytest -q                          # 29 tests
    python scripts/check_glasso.py     # own ADMM vs sklearn agreement
    python scripts/run_partA.py        # full Part A, ~18 min, writes results/
    python scripts/run_partB.py        # Part B on Sachs data, ~15 s
    python scripts/run_partA.py --quick   # 3 reps, debugging only

## Layout
- src/ggm/generate.py     ER and hub graphs, two precision-matrix methods, sampling
- src/ggm/metrics.py      TPR, FPR, F1
- src/ggm/glasso.py       ADMM graphical lasso (weights supported)
- src/ggm/nbhd.py         coordinate-descent lasso, neighbourhood selection (OR/AND)
- src/ggm/experiments.py  ROC averaging, figures
- src/ggm/real.py         Part B: Sachs loader, stability selection, matched simulation
- data/sachs/             pooled Sachs data (log(x+10)) and ground-truth graph
- results/                partA.json, partA_roc.png, partA_roc_zoom.png, partA_strengths.png, partB.json, partB_freq.png
- docs/                   spec and implementation plan
