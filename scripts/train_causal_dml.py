"""
CLI script to train Robinson Double Machine Learning for price elasticity and run refutation tests.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import numpy as np
import polars as pl
from rich.console import Console
from rich.panel import Panel

from counterflow.causal.dml import DoubleMLEstimator, DMLConfig
from counterflow.causal.elasticity import CausalElasticityModel
from counterflow.causal.diagnostics import CausalDiagnostics
from counterflow.spatial.simulator import MarketplaceSimulator, SimulationConfig
from counterflow.streaming.polars_pipeline import PolarsStreamingPipeline

console = Console()


def main():
    parser = argparse.ArgumentParser(description="Train Double Machine Learning Elasticity Model")
    parser.add_argument("--data", type=str, default=None, help="Optional pre-existing Parquet file path")
    parser.add_argument("--splits", type=int, default=5, help="K-Fold cross-fitting splits")
    args = parser.parse_args()

    console.print(f"[bold magenta]🔬 Training Robinson Double Machine Learning (DML) Model...[/bold magenta]")

    if args.data and Path(args.data).exists():
        df = pl.read_parquet(args.data)
    else:
        console.print("[dim]Generating fresh simulation logs for training...[/dim]")
        sim = MarketplaceSimulator(SimulationConfig(num_timesteps=150, seed=42))
        sim.run_simulation()
        df = PolarsStreamingPipeline.process_event_batch(sim.logged_trajectories)

    features = PolarsStreamingPipeline.prepare_training_features(df)
    
    config = DMLConfig(n_splits=args.splits, nuisance_model_y="gradient_boosting", nuisance_model_t="gradient_boosting")
    dml = DoubleMLEstimator(config)
    
    result = dml.fit(
        y=features["y"],
        t=features["t"],
        w=features["w"],
        x=features["x"],
        feature_names=["user_price_sensitivity"],
    )

    console.print(Panel(result.summary(), title="[bold cyan]Double Machine Learning Statistical Estimates[/bold cyan]", expand=False))

    # Run Diagnostics
    console.print("\n[bold yellow]🧪 Running Causal Sensitivity Diagnostics...[/bold yellow]")
    diag = CausalDiagnostics(random_state=42)
    placebo = diag.run_placebo_treatment_test(features["y"], features["t"], features["w"], result)
    confounder_test = diag.run_random_confounder_test(features["y"], features["t"], features["w"], result)

    console.print(f"  • {placebo.test_name}: [{'green' if placebo.is_passed else 'red'}]{placebo.interpretation}[/]")
    console.print(f"  • {confounder_test.test_name}: [{'green' if confounder_test.is_passed else 'red'}]{confounder_test.interpretation}[/]")

    # Optimal Pricing Schedule
    elasticity_model = CausalElasticityModel(dml)
    curve = elasticity_model.calculate_elasticity_curve()
    console.print(f"\n[bold green]🎯 Optimal Base Surge Multiplier: {curve.optimal_surge_multiplier:.2f}x (Max Revenue: ${curve.max_expected_revenue:.2f}/req)[/bold green]")


if __name__ == "__main__":
    main()
