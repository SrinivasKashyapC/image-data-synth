"""
main.py — Entry point for the LangGraph multi-agent synthetic image evaluator.

Usage:
    python main.py --dataset /path/to/images
    python main.py --dataset /path/to/images --intent "GAN face dataset, evaluating diversity"
    python main.py --dataset /path/to/images --output my_report.json

Environment variables (set via .env):
    OPENROUTER_API_KEY    — required
    OPENROUTER_MODEL      — default: anthropic/claude-3.5-sonnet
    MAX_REFLECTIONS       — default: 3
    LOG_LEVEL             — default: INFO
"""

from __future__ import annotations

import io
import sys

# Force UTF-8 stdout on Windows to avoid cp1252 UnicodeEncodeError
if sys.platform == "win32":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

import argparse
import json
import os
import sys
import time
from pathlib import Path

from dotenv import load_dotenv
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich import box

# Load .env before importing anything that uses env vars
load_dotenv()

# Now import project modules (they read env vars at import time)
from state import initial_state
from graph import compile_graph

console = Console()


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="LangGraph multi-agent synthetic image dataset evaluator",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default=os.getenv("DATASET_PATH", ""),
        help="Path to the image dataset directory",
    )
    parser.add_argument(
        "--intent",
        type=str,
        default="Evaluate this synthetic image dataset for quality, diversity, and suitability for training.",
        help="User intent / context for the evaluation",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=os.getenv("REPORT_OUTPUT_PATH", "eval_report.json"),
        help="Path to write the JSON evaluation report",
    )
    return parser.parse_args()


# ─────────────────────────────────────────────────────────────────────────────
# Pretty-print helpers
# ─────────────────────────────────────────────────────────────────────────────

VERDICT_STYLES = {
    "GOOD": "bold green",
    "BAD": "bold red",
    "MIXED": "bold yellow",
    "NEEDS REVIEW": "bold magenta",
}

VERDICT_EMOJIS = {
    "GOOD": "✅",
    "BAD": "❌",
    "MIXED": "⚠️",
    "NEEDS REVIEW": "🔍",
}


def print_banner() -> None:
    console.print(Panel.fit(
        "[bold cyan][ Synthetic Image Dataset Evaluator ][/bold cyan]\n"
        "[dim]LangGraph | ReAct | Reflexion | Multi-Agent[/dim]",
        border_style="cyan",
    ))


def print_config(args: argparse.Namespace) -> None:
    table = Table(box=box.SIMPLE, show_header=False, padding=(0, 2))
    table.add_row("[dim]Dataset[/dim]", f"[white]{args.dataset}[/white]")
    table.add_row("[dim]Intent[/dim]", f"[white]{args.intent[:80]}[/white]")
    table.add_row("[dim]Model[/dim]", f"[white]{os.getenv('OPENROUTER_MODEL', 'anthropic/claude-3.5-sonnet')}[/white]")
    table.add_row("[dim]Max Reflections[/dim]", f"[white]{os.getenv('MAX_REFLECTIONS', '3')}[/white]")
    table.add_row("[dim]Output[/dim]", f"[white]{args.output}[/white]")
    console.print(table)


def print_verdict(report: dict) -> None:
    verdict = report.get("final_verdict", "NEEDS REVIEW")
    confidence = report.get("confidence_score", 0.0)
    style = VERDICT_STYLES.get(verdict, "bold white")
    prefix = {"GOOD": "[GOOD]", "BAD": "[BAD]", "MIXED": "[MIXED]", "NEEDS REVIEW": "[NEEDS REVIEW]"}.\
        get(verdict, "[?]")

    console.print()
    console.print(Panel.fit(
        f"{prefix}  [{style}]{verdict}[/{style}]   "
        f"[dim](confidence: {confidence:.0%})[/dim]",
        title="[bold]Final Verdict[/bold]",
        border_style=style.split()[-1],
    ))

    console.print()
    console.print("[bold]Reasoning:[/bold]")
    console.print(report.get("final_reasoning", ""), style="dim")

    if report.get("key_evidence"):
        console.print()
        console.print("[bold]Key Evidence:[/bold]")
        for ev in report["key_evidence"]:
            console.print(f"  - {ev}", style="dim")

    if report.get("critical_issues"):
        console.print()
        console.print("[bold red]Critical Issues:[/bold red]")
        for issue in report["critical_issues"]:
            console.print(f"  ! {issue}", style="red")

    if report.get("recommendations"):
        console.print()
        console.print("[bold]Recommendations:[/bold]")
        for rec in report["recommendations"]:
            console.print(f"  >> {rec}", style="cyan")

    if report.get("limitations"):
        console.print()
        console.print("[bold yellow]Limitations:[/bold yellow]")
        for lim in report["limitations"]:
            console.print(f"  * {lim}", style="yellow")

    meta = report.get("evaluation_metadata", {})
    console.print()
    console.print(
        f"[dim]Evaluation metadata: "
        f"model={meta.get('embedding_model')} | "
        f"images={meta.get('n_images')} | "
        f"clusters={meta.get('n_clusters')} | "
        f"tools_run={meta.get('tools_executed')} | "
        f"reflections={meta.get('reflection_loops')}[/dim]"
    )


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    print_banner()
    args = parse_args()

    # ── Validate inputs ────────────────────────────────────────────────────────
    if not args.dataset:
        console.print(
            "[red]Error: --dataset is required. "
            "Pass a directory path or set DATASET_PATH in .env[/red]"
        )
        sys.exit(1)

    if not Path(args.dataset).exists():
        console.print(f"[red]Error: Dataset path does not exist: {args.dataset}[/red]")
        sys.exit(1)

    if not os.getenv("OPENROUTER_API_KEY"):
        console.print(
            "[red]Error: OPENROUTER_API_KEY is not set. "
            "Copy .env.example → .env and fill in your key.[/red]"
        )
        sys.exit(1)

    print_config(args)
    console.print()
    console.print("[bold cyan]Starting evaluation…[/bold cyan]")
    console.print()

    # ── Build initial state ────────────────────────────────────────────────────
    state = initial_state(
        dataset_path=str(Path(args.dataset).resolve()),
        user_intent=args.intent,
    )

    # ── Compile + run graph ────────────────────────────────────────────────────
    app = compile_graph()
    start_time = time.time()

    try:
        final_state = app.invoke(state, config={"recursion_limit": 50})
    except Exception as exc:
        console.print(f"[bold red]Graph execution failed: {exc}[/bold red]")
        raise

    elapsed = time.time() - start_time
    console.print(f"\n[dim]Evaluation completed in {elapsed:.1f}s[/dim]")

    # ── Display results ────────────────────────────────────────────────────────
    report = final_state.get("eval_report", {})
    if not report:
        report = {
            "final_verdict": final_state.get("final_verdict", "NEEDS REVIEW"),
            "confidence_score": final_state.get("confidence_score", 0.0),
            "final_reasoning": final_state.get("final_reasoning", ""),
            "key_evidence": [],
            "critical_issues": [],
            "recommendations": [],
            "limitations": final_state.get("limitations", []),
            "evaluation_metadata": {},
        }

    print_verdict(report)

    # ── Save report ────────────────────────────────────────────────────────────
    # Remove non-serialisable numpy arrays before saving
    report_serializable = _make_serializable(report)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(report_serializable, f, indent=2, ensure_ascii=False)
    console.print(f"\n[green]Report saved to: {output_path.resolve()}[/green]")


def _make_serializable(obj):
    """Recursively convert non-JSON-serializable objects."""
    import numpy as np
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, dict):
        return {k: _make_serializable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_make_serializable(v) for v in obj]
    return obj


if __name__ == "__main__":
    main()
