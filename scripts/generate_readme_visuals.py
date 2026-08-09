"""
Generate high-resolution visual assets for the GitHub README.
"""

import math
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import matplotlib.pyplot as plt
import numpy as np

# Set dark/modern aesthetic style for plots
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial', 'Helvetica']


def generate_causal_elasticity_plot(output_path: str = "artifacts/causal_elasticity_curve.png"):
    """Generates a comparison between True CATE Elasticity vs Confounded OLS."""
    fig, ax = plt.subplots(figsize=(10, 5.5), dpi=300)
    fig.patch.set_facecolor('#0B0F19')
    ax.set_facecolor('#111827')

    surges = np.linspace(1.0, 2.5, 50)
    
    # True causal response curve (DML)
    base_prob = 0.85
    true_tau = -0.065
    true_conv = np.clip(base_prob + true_tau * (surges - 1.0) * 8.0, 0.05, 0.98)
    true_rev = surges * 15.0 * true_conv

    # Confounded naive model (biased upwards by rain/demand shocks)
    confounded_tau = +0.035
    confounded_conv = np.clip(base_prob + confounded_tau * (surges - 1.0) * 4.0, 0.05, 0.98)
    confounded_rev = surges * 15.0 * confounded_conv

    # Optimal points
    opt_true_idx = np.argmax(true_rev)
    opt_conf_idx = np.argmax(confounded_rev)

    # Plot lines
    ax.plot(surges, true_rev, color='#10B981', lw=3.2, label='Counterflow Causal DML Expected Revenue ($)', zorder=4)
    ax.plot(surges, confounded_rev, color='#EF4444', lw=2.5, linestyle='--', label='Confounded Naive ML (Omitted Variable Bias)', zorder=3)

    # Fill under true curve
    ax.fill_between(surges, true_rev, color='#10B981', alpha=0.15)

    # Highlight optimal points
    ax.scatter([surges[opt_true_idx]], [true_rev[opt_true_idx]], color='#10B981', s=180, edgecolors='white', lw=2, zorder=5)
    ax.annotate(
        f"Optimal Causal Surge: {surges[opt_true_idx]:.2f}x\nMax True Rev: ${true_rev[opt_true_idx]:.2f}",
        xy=(surges[opt_true_idx], true_rev[opt_true_idx]),
        xytext=(surges[opt_true_idx] - 0.35, true_rev[opt_true_idx] + 3.0),
        color='#10B981',
        fontsize=10,
        fontweight='bold',
        arrowprops=dict(facecolor='#10B981', shrink=0.08, width=1.5, headwidth=7),
    )

    ax.scatter([surges[opt_conf_idx]], [confounded_rev[opt_conf_idx]], color='#EF4444', s=150, edgecolors='white', lw=2, zorder=5)
    ax.annotate(
        f"Naive Model Over-Surge (Hallucination!)\nCauses User Churn",
        xy=(surges[opt_conf_idx], confounded_rev[opt_conf_idx]),
        xytext=(surges[opt_conf_idx] - 0.5, confounded_rev[opt_conf_idx] - 6.0),
        color='#EF4444',
        fontsize=9,
        fontweight='bold',
        arrowprops=dict(facecolor='#EF4444', shrink=0.08, width=1.5, headwidth=7),
    )

    ax.set_title("Causal Price Elasticity vs. Confounded ML Estimation", fontsize=14, fontweight='bold', color='#F9FAFB', pad=15)
    ax.set_xlabel("Dynamic Surge Multiplier", fontsize=11, fontweight='bold', color='#D1D5DB')
    ax.set_ylabel("Expected Revenue ($ / Request)", fontsize=11, fontweight='bold', color='#D1D5DB')
    ax.grid(True, color='#374151', alpha=0.5, linestyle=':')
    ax.tick_params(colors='#9CA3AF')

    for spine in ax.spines.values():
        spine.set_edgecolor('#374151')

    legend = ax.legend(loc='lower left', facecolor='#1F2937', edgecolor='#374151')
    for text in legend.get_texts():
        text.set_color('#F9FAFB')

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, facecolor=fig.get_facecolor(), edgecolor='none')
    plt.close()
    print(f"✓ Generated {output_path}")


def generate_ope_comparison_plot(output_path: str = "artifacts/ope_value_comparison.png"):
    """Generates Off-Policy Evaluation (OPE) value and 95% CI plot."""
    fig, ax = plt.subplots(figsize=(9, 5), dpi=300)
    fig.patch.set_facecolor('#0B0F19')
    ax.set_facecolor('#111827')

    methods = [
        "Historical Logging\nPolicy (Baseline)",
        "Direct Method\n(Reward Model)",
        "Self-Normalized\nIS (SNIS)",
        "Doubly Robust\n(DR) Estimator",
    ]
    values = [8.38, 24.49, 14.28, 24.49]
    errors_low = [8.38 - 8.24, 24.49 - 23.27, 14.28 - 13.06, 24.49 - 24.16]
    errors_high = [8.53 - 8.38, 25.72 - 24.49, 15.51 - 14.28, 24.79 - 24.49]
    errors = [errors_low, errors_high]

    colors = ['#6B7280', '#6366F1', '#06B6D4', '#10B981']

    bars = ax.bar(methods, values, yerr=errors, capsize=6, color=colors, width=0.55, edgecolor='#374151', lw=1.5, zorder=3, ecolor='#F9FAFB')

    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width()/2, val + 1.2, f"${val:.2f}", ha='center', va='bottom', color='#F9FAFB', fontweight='bold', fontsize=11)

    ax.set_title("Off-Policy Evaluation (OPE): Policy Value & 95% Confidence Bounds", fontsize=13, fontweight='bold', color='#F9FAFB', pad=15)
    ax.set_ylabel("Estimated Policy Value ($ / Request)", fontsize=11, fontweight='bold', color='#D1D5DB')
    ax.grid(axis='y', color='#374151', alpha=0.5, linestyle=':')
    ax.tick_params(colors='#9CA3AF')

    for spine in ax.spines.values():
        spine.set_edgecolor('#374151')

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, facecolor=fig.get_facecolor(), edgecolor='none')
    plt.close()
    print(f"✓ Generated {output_path}")


def generate_spatial_h3_heatmap(output_path: str = "artifacts/spatial_h3_heatmap.png"):
    """Generates an H3 hexagonal grid spatial heatmap visualization."""
    fig, ax = plt.subplots(figsize=(8, 7), dpi=300)
    fig.patch.set_facecolor('#0B0F19')
    ax.set_facecolor('#111827')

    # Draw hexagonal ring topology
    k_rings = 3
    hex_coords = []
    
    for r in range(-k_rings, k_rings + 1):
        for c in range(-k_rings, k_rings + 1):
            if abs(r + c) <= k_rings:
                x = c * 1.5
                y = (r + c * 0.5) * math.sqrt(3)
                hex_coords.append((x, y, r, c))

    # Generate synthetic surge multiplier & demand intensity
    np.random.seed(42)
    for x, y, r, c in hex_coords:
        dist = math.sqrt(x**2 + y**2)
        surge = max(1.0, 2.2 - 0.25 * dist + np.random.normal(0, 0.15))
        
        # Color mapping (yellow/orange for high surge, dark blue for base)
        norm_val = min(1.0, max(0.0, (surge - 1.0) / 1.4))
        fill_color = plt.cm.plasma(norm_val)

        # Draw hexagon
        angles = np.linspace(0, 2*np.pi, 7)
        hx = x + 0.88 * np.sin(angles)
        hy = y + 0.88 * np.cos(angles)
        
        ax.fill(hx, hy, color=fill_color, alpha=0.85, edgecolor='#1E293B', lw=1.5)
        ax.text(x, y, f"{surge:.1f}x", ha='center', va='center', color='#FFFFFF', fontweight='bold', fontsize=8)

    ax.set_title("H3 Spatio-Temporal Hex Grid: Real-Time Surge Multipliers", fontsize=13, fontweight='bold', color='#F9FAFB', pad=15)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)

    # Colorbar
    sm = plt.cm.ScalarMappable(cmap=plt.cm.plasma, norm=plt.Normalize(vmin=1.0, vmax=2.5))
    sm.set_array([])
    cbar = plt.colorbar(sm, ax=ax, orientation='horizontal', pad=0.05, shrink=0.6)
    cbar.set_label("Dynamic Surge Multiplier", color='#D1D5DB', fontsize=10, fontweight='bold')
    cbar.ax.tick_params(colors='#9CA3AF')

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, facecolor=fig.get_facecolor(), edgecolor='none')
    plt.close()
    print(f"✓ Generated {output_path}")


if __name__ == "__main__":
    generate_causal_elasticity_plot()
    generate_ope_comparison_plot()
    generate_spatial_h3_heatmap()
