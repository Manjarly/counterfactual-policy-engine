"""
CLI script to execute full policy bake-off benchmark and save diagnostic comparison plots.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from rich.console import Console

from counterflow.evaluation.benchmark import MarketplaceBenchmark
from counterflow.evaluation.visualizer import CausalVisualizer

console = Console()


def main():
    parser = argparse.ArgumentParser(description="Run 3-Way Policy Bakeoff Benchmark")
    parser.add_argument("--timesteps", type=int, default=150, help="Evaluation timesteps per policy")
    parser.add_argument("--output-plot", type=str, default="artifacts/benchmark_results.png", help="Path to save chart")
    args = parser.parse_args()

    console.print("[bold cyan]🏁 Launching Full Policy Bakeoff Benchmark...[/bold cyan]")
    bench = MarketplaceBenchmark(num_timesteps=args.timesteps, seed=42)
    report = bench.run_benchmark()

    console.print(f"\n{report.summary()}\n")

    # Generate plot
    out_path = Path(args.output_plot)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    CausalVisualizer.plot_benchmark_comparison(report, output_path=str(out_path))
    console.print(f"[bold green]✓ Benchmark diagnostic plot saved to {out_path}[/bold green]")


if __name__ == "__main__":
    main()
