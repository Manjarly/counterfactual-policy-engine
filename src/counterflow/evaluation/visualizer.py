"""
Causal & Policy Evaluation Visualizer.

Generates publication-ready diagnostic charts for CATE curves, OPE policy value bounds,
and revenue bake-off trajectories.
"""

from __future__ import annotations

from typing import Dict, List, Optional

import matplotlib.pyplot as plt
import numpy as np

from counterflow.causal.elasticity import ElasticityCurve
from counterflow.evaluation.benchmark import BenchmarkReport
from counterflow.policy.ope import OPEResult


class CausalVisualizer:
    """
    Creates clean, publication-grade analytical figures.
    """

    @staticmethod
    def plot_elasticity_and_revenue_curve(
        curve: ElasticityCurve,
        output_path: Optional[str] = None,
    ) -> plt.Figure:
        fig, ax1 = plt.subplots(figsize=(9, 5), dpi=300)

        color_conv = "#2563EB"
        color_rev = "#059669"

        ax1.set_xlabel("Surge Multiplier", fontsize=12, fontweight="bold")
        ax1.set_ylabel("Predicted Conversion Rate", color=color_conv, fontsize=12, fontweight="bold")
        ax1.plot(curve.surge_multipliers, curve.predicted_conversion_rates, color=color_conv, lw=2.5, label="Conversion Rate P(Y=1|T)")
        ax1.tick_params(axis="y", labelcolor=color_conv)
        ax1.grid(True, alpha=0.3, linestyle="--")

        ax2 = ax1.twinx()
        ax2.set_ylabel("Expected Revenue ($ / Request)", color=color_rev, fontsize=12, fontweight="bold")
        ax2.plot(curve.surge_multipliers, curve.predicted_expected_revenues, color=color_rev, lw=2.5, linestyle="--", label="Expected Revenue")
        ax2.tick_params(axis="y", labelcolor=color_rev)

        ax2.scatter(
            [curve.optimal_surge_multiplier],
            [curve.max_expected_revenue],
            color="#DC2626",
            s=120,
            zorder=5,
            label=f"Optimal Surge ({curve.optimal_surge_multiplier:.2f}x)",
        )

        plt.title("Counterflow: Causal Price Elasticity & Optimal Revenue Curve", fontsize=14, fontweight="bold", pad=15)
        fig.tight_layout()

        if output_path:
            plt.savefig(output_path, dpi=300, bbox_inches="tight")
        return fig

    @staticmethod
    def plot_benchmark_comparison(
        report: BenchmarkReport,
        output_path: Optional[str] = None,
    ) -> plt.Figure:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5), dpi=300)

        policies = ["Naive Heuristic", "Confounded ML", "Counterflow Causal-RL"]
        revenues = [
            report.naive_metrics.total_revenue,
            report.confounded_ml_metrics.total_revenue,
            report.counterflow_metrics.total_revenue,
        ]
        conversions = [
            report.naive_metrics.conversion_rate * 100,
            report.confounded_ml_metrics.conversion_rate * 100,
            report.counterflow_metrics.conversion_rate * 100,
        ]
        colors = ["#94A3B8", "#F59E0B", "#10B981"]

        bars1 = ax1.bar(policies, revenues, color=colors, width=0.55, edgecolor="black", linewidth=1.2)
        ax1.set_title("Total Marketplace Revenue ($)", fontsize=13, fontweight="bold")
        ax1.set_ylabel("Revenue ($)", fontsize=11)
        ax1.grid(axis="y", alpha=0.3, linestyle="--")
        for bar in bars1:
            yval = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2, yval + (max(revenues)*0.02), f"${yval:,.0f}", ha="center", va="bottom", fontweight="bold")

        bars2 = ax2.bar(policies, conversions, color=colors, width=0.55, edgecolor="black", linewidth=1.2)
        ax2.set_title("Marketplace Fulfillment Rate (%)", fontsize=13, fontweight="bold")
        ax2.set_ylabel("Conversion Rate (%)", fontsize=11)
        ax2.grid(axis="y", alpha=0.3, linestyle="--")
        for bar in bars2:
            yval = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width()/2, yval + 1.0, f"{yval:.1f}%", ha="center", va="bottom", fontweight="bold")

        fig.suptitle("Policy Bake-Off: Revenue & Market Efficiency Comparison", fontsize=15, fontweight="bold", y=1.03)
        fig.tight_layout()

        if output_path:
            plt.savefig(output_path, dpi=300, bbox_inches="tight")
        return fig
