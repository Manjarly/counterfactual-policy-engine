"""
CLI script to execute spatio-temporal market simulation and generate offline log dataset.
"""

import argparse
import sys
from pathlib import Path

# Add src to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from rich.console import Console
from rich.table import Table

from counterflow.spatial.simulator import MarketplaceSimulator, SimulationConfig
from counterflow.streaming.polars_pipeline import PolarsStreamingPipeline

console = Console()


def main():
    parser = argparse.ArgumentParser(description="Run Spatio-Temporal Marketplace Simulator")
    parser.add_argument("--timesteps", type=int, default=150, help="Simulation timesteps")
    parser.add_argument("--agents", type=int, default=120, help="Number of supply agents")
    parser.add_argument("--output", type=str, default="data/marketplace_logs.parquet", help="Parquet output file")
    args = parser.parse_args()

    console.print(f"[bold cyan]🚀 Initializing Counterflow Spatio-Temporal Simulator...[/bold cyan]")
    config = SimulationConfig(
        num_timesteps=args.timesteps,
        num_supply_agents=args.agents,
        seed=42,
    )
    sim = MarketplaceSimulator(config)
    
    console.print(f"[dim]Simulating {args.timesteps} timesteps with {len(sim.hex_ids)} H3 zones and {args.agents} agents...[/dim]")
    history = sim.run_simulation()
    
    total_rev = sum(s.total_revenue for s in history)
    total_req = len(sim.logged_trajectories)
    total_ful = sum(s.total_fulfilled for s in history)

    table = Table(title="Simulation Summary Results")
    table.add_column("Metric", style="cyan", justify="left")
    table.add_column("Value", style="green", justify="right")

    table.add_row("Total Timesteps", str(args.timesteps))
    table.add_row("H3 Zones Simulated", str(len(sim.hex_ids)))
    table.add_row("Total Demand Requests", f"{total_req:,}")
    table.add_row("Total Fulfilled Trips", f"{total_ful:,}")
    table.add_row("Market Conversion Rate", f"{(total_ful/total_req)*100:.1f}%")
    table.add_row("Gross Marketplace Revenue", f"${total_rev:,.2f}")

    console.print(table)

    # Save to parquet
    df = PolarsStreamingPipeline.process_event_batch(sim.logged_trajectories)
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.write_parquet(str(out_path))
    console.print(f"[bold green]✓ Successfully exported {len(df)} logged transitions to {out_path}[/bold green]")


if __name__ == "__main__":
    main()
