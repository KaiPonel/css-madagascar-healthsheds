#!/usr/bin/env python3
"""
Run all hypothesis experiments.

Usage:
    python3 run_all.py
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from shared.config import HEALTHSHED_DATASET

def main():
    if not HEALTHSHED_DATASET.exists():
        print("ERROR: Dataset not found. Run build_dataset.py first.")
        sys.exit(1)

    print("=" * 70)
    print("RUNNING ALL HYPOTHESIS EXPERIMENTS")
    print("=" * 70)
    start = time.time()

    # Stage 1
    print("\n\n>>> STAGE 1: H1 — Wealth and Infectious Disease <<<")
    from stage1.h01_wealth_infectious import main as h1
    h1()

    print("\n\n>>> STAGE 1: H2/H3/H4 — Wealth, Malnutrition, Maternal, Mediation <<<")
    from stage1.h02_h03_h04_wealth_health import main as h234
    h234()

    print("\n\n>>> STAGE 1: H5/H6/H7/H8 — Climate and Interaction <<<")
    from stage1.h05_h06_h07_h08_climate import main as h5678
    h5678()

    # Stage 2
    print("\n\n>>> STAGE 2: Clustering + H9 + H10 <<<")
    from stage2.clustering_h09_h10 import main as stage2
    stage2()

    elapsed = time.time() - start
    print(f"\n\n{'='*70}")
    print(f"ALL EXPERIMENTS COMPLETE ({elapsed:.1f}s)")
    print(f"{'='*70}")

if __name__ == "__main__":
    main()
