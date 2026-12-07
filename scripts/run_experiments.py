"""Run the research experiments: python scripts/run_experiments.py --mode fast|standard|full [--only e04_monte_carlo ...]"""

import argparse

from systemic_risk.reporting.experiments import run

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="standard", choices=["fast", "standard", "full"])
    ap.add_argument("--only", nargs="*")
    a = ap.parse_args()
    run(a.mode, a.only)
