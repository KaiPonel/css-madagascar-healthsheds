#!/usr/bin/env python3
"""
Build the healthshed-level dataset by running the full data pipeline.
Run this once before running any hypothesis scripts.

Usage:
    python3 build_dataset.py
"""
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent))

from shared.data_loader import build_full_dataset

if __name__ == "__main__":
    df = build_full_dataset()
    print(f"\n{'='*70}")
    print("BUILD COMPLETE")
    print(f"{'='*70}")
    print(f"Dataset shape: {df.shape}")
    print(f"\nKey column statistics:")
    key_cols = ["population", "iwi", "annual_mean_temp", "malaria_rate",
                "diarrhea_rate", "ari_rate", "malnutrition_rate"]
    for col in key_cols:
        if col in df.columns:
            vals = df[col].dropna()
            print(f"  {col}: mean={vals.mean():.2f}, median={vals.median():.2f}, "
                  f"std={vals.std():.2f}, n_valid={len(vals)}")
