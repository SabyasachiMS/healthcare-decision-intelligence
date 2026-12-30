"""Reproduce Paper 03 benchmark experiments using the installed hdi.mmm library.

Usage:
    python benchmarks/run_paper03_experiments.py --exp deep_dives --reps 60
    python benchmarks/run_paper03_experiments.py --exp quick_demo
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from hdi.mmm import (
    AdaptivePowerPriorMMM,
    AuditRegressionCalibrator,
    MMMScenarioConfig,
    PUAOptimizer,
    build_true_evaluator,
    generate_panel_data,
    optimize_budget_allocation,
)
from hdi.mmm.deep_dives import run_exp6_deep_dives


def run_quick_demo():
    cfg = MMMScenarioConfig(shift_severity=1.0, shift_type="heterogeneous")
    panel = generate_panel_data(cfg, seed=42)

    eb = AdaptivePowerPriorMMM(mode="scalar_eb").fit_panel(panel, cfg, x_key="x_true")
    ca = AdaptivePowerPriorMMM(mode="channel_adaptive").fit_panel(panel, cfg, x_key="x_true")
    opt_pua = PUAOptimizer(risk_aversion_eta=1.0).optimize(eb, panel, cfg, x_key="x_true")

    ev_true = build_true_evaluator(panel, cfg)
    s_oracle, _ = optimize_budget_allocation(ev_true, cfg)
    p0 = ev_true.three_year_gross_profit(cfg.base_spend_m)
    p_oracle = ev_true.three_year_gross_profit(s_oracle)
    p_pua = ev_true.three_year_gross_profit(opt_pua.spend_optimal_m)

    print("=== Healthcare Decision Intelligence (hdi.mmm) Quickstart Benchmark ===")
    print(f"Scalar EB-PP-MMM calibrated weight a_0_hat: {eb.borrowing_weights_[0]:.3f}")
    print(f"Pillar CA-PP-MMM calibrated weights (Personal, Digital, DTC): {np.round(ca.borrowing_weights_, 3)}")
    print(f"True Oracle 3-Yr Profit Gain:     +${p_oracle - p0:.2f}M")
    print(f"EB-PP-MMM+PUA Realized 3-Yr Gain: +${p_pua - p0:.2f}M ({100*(p_pua - p0)/(p_oracle - p0):.1f}% of Oracle)")
    print("\nRecommended Budget-Neutral Reallocation ($M):")
    print(opt_pua.reallocation_table().to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description="Run Paper 03 HDI-MMM benchmarks.")
    parser.add_argument("--exp", choices=["quick_demo", "deep_dives"], default="quick_demo")
    parser.add_argument("--reps", type=int, default=60)
    args = parser.parse_args()

    if args.exp == "quick_demo":
        run_quick_demo()
    elif args.exp == "deep_dives":
        out_dir = Path(__file__).resolve().parent / "results"
        res = run_exp6_deep_dives(out_dir, n_reps=args.reps, n_workers=4)
        print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
