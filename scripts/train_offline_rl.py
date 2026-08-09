"""
CLI script to train Conservative Q-Learning (CQL) and run Off-Policy Evaluation (OPE).
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import polars as pl
from rich.console import Console
from rich.table import Table

from counterflow.policy.cql import ConservativeQLearner, CQLConfig
from counterflow.policy.dataset import OfflineTransitionDataset
from counterflow.policy.ope import OffPolicyEvaluator
from counterflow.spatial.simulator import MarketplaceSimulator, SimulationConfig

console = Console()


def main():
    parser = argparse.ArgumentParser(description="Train CQL Offline RL Agent")
    parser.add_argument("--epochs", type=int, default=20, help="Training epochs")
    parser.add_argument("--batch-size", type=int, default=64, help="Batch size")
    args = parser.parse_args()

    console.print(f"[bold cyan]🧠 Generating Offline Dataset & Training CQL Agent...[/bold cyan]")
    sim = MarketplaceSimulator(SimulationConfig(num_timesteps=150, seed=42))
    sim.run_simulation()
    
    dataset = OfflineTransitionDataset.from_simulator_trajectories(sim.logged_trajectories)
    console.print(f"[dim]Loaded {len(dataset)} transitions into replay buffer.[/dim]")

    cql = ConservativeQLearner(CQLConfig(num_epochs=args.epochs, batch_size=args.batch_size))
    history = cql.train_dataset(dataset)
    
    final_m = history[-1]
    console.print(f"[bold green]✓ CQL Training Complete (Epoch {args.epochs}) | Total Loss: {final_m['total_loss']:.4f} | Avg Q: {final_m['avg_q1']:.2f}[/bold green]")

    # Run Off-Policy Evaluation (OPE)
    console.print("\n[bold magenta]📊 Running Off-Policy Evaluation (Doubly Robust, SNIS, DM)...[/bold magenta]")
    states_np = dataset.states.numpy()
    target_probs = cql.get_policy_action_probs(states_np)

    evaluator = OffPolicyEvaluator(num_actions=7, n_bootstraps=100, random_state=42)
    ope_results = evaluator.evaluate_all(
        states=states_np,
        logged_actions=dataset.actions.numpy(),
        rewards=dataset.rewards.numpy(),
        target_action_probs=target_probs,
        logging_propensities=dataset.propensities.numpy(),
    )

    table = Table(title="Off-Policy Evaluation (OPE) Summary")
    table.add_column("Estimator", style="cyan", justify="left")
    table.add_column("Policy Value ($)", style="green", justify="right")
    table.add_column("95% Conf. Interval", style="yellow", justify="center")
    table.add_column("Estimated Uplift", style="magenta", justify="right")

    for key, res in ope_results.items():
        table.add_row(
            res.method_name,
            f"${res.estimated_value:.2f}",
            f"[{res.ci_lower:.2f}, {res.ci_upper:.2f}]",
            f"{res.relative_uplift_pct:+.1f}%" if res.relative_uplift_pct != 0.0 else "Baseline",
        )

    console.print(table)


if __name__ == "__main__":
    main()
