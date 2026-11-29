"""Run all of Part A.  `python scripts/run_partA.py` reproduces the report."""
import sys
from pathlib import Path

sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[1] / "src")
)

import argparse
import numpy as np
from ggm.experiments import run_partA

ap = argparse.ArgumentParser()
ap.add_argument("--p", type=int, default=40)
ap.add_argument("--n_rep", type=int, default=20)
ap.add_argument("--out", default="results")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--quick", action="store_true", help="debug only: 3 reps")
a = ap.parse_args()
np.random.seed(a.seed)          # generate.* use the global RNG
run_partA(p=a.p, n_rep=3 if a.quick else a.n_rep, out_dir=a.out)
