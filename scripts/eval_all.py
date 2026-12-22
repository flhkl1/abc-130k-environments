"""Evaluate all 5 trained RL policies, generate comparison charts, videos, and Markdown report."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "abc"))

from abc_rl.eval_suite import run_full_eval_suite
from abc_rl.task_adapters import SUPPORTED_TASKS

SHORT_LABELS = {
    "put_plastic_bottles_in_bin": "Bottles\nin Bin",
    "turn_mug_right_side_up": "Mug\nFlip",
    "sort_lego_blocks": "LEGO\nSort",
    "sort_nuts_and_bolts": "Nuts &\nBolts",
    "sweep_away_paper_scraps_from_table": "Sweep\nScraps",
}


def generate_plots(results: dict, curves_dir: Path, plots_dir: Path) -> list[Path]:
    plots_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []

    # 1. Benchmark Comparison Bar Chart (Success Rate & Max Progress across Random, Scripted, PPO-RL)
    tasks = [t for t in SUPPORTED_TASKS if t in results["tasks"]]
    x = np.arange(len(tasks))
    w = 0.25

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.8), dpi=160)
    rand_sr = [results["tasks"][t]["random_standard"]["success_rate"] * 100 for t in tasks]
    scr_sr = [results["tasks"][t]["scripted_standard"]["success_rate"] * 100 for t in tasks]
    ppo_sr = [results["tasks"][t].get("ppo_standard", {}).get("success_rate", 0.0) * 100 for t in tasks]

    ax1.bar(x - w, rand_sr, width=w, label="Random", color="#9aa0a6")
    ax1.bar(x, scr_sr, width=w, label="Scripted Expert", color="#fbbc04")
    ax1.bar(x + w, ppo_sr, width=w, label="Trained PPO-RL (Ours)", color="#1a73e8")
    ax1.set_xticks(x)
    ax1.set_xticklabels([SHORT_LABELS[t] for t in tasks], fontsize=9)
    ax1.set_ylabel("Strict Official Success Rate (%)")
    ax1.set_ylim(0, 110)
    n_std = results.get("eval_config", {}).get("n_standard_episodes", 20)
    ax1.set_title(f"Strict Task Success Rate ({n_std} Unseen Seeds, 0% OmniReset)")
    ax1.grid(axis="y", alpha=0.3)
    ax1.legend(frameon=False, fontsize=8.5)

    rand_p = [results["tasks"][t]["random_standard"]["mean_max_progress"] * 100 for t in tasks]
    scr_p = [results["tasks"][t]["scripted_standard"]["mean_max_progress"] * 100 for t in tasks]
    ppo_p = [results["tasks"][t].get("ppo_standard", {}).get("mean_max_progress", 0.0) * 100 for t in tasks]
    clut_p = [results["tasks"][t].get("ppo_full_clutter", {}).get("mean_max_progress", 0.0) * 100 for t in tasks]

    w2 = 0.20
    ax2.bar(x - 1.5 * w2, rand_p, width=w2, label="Random", color="#9aa0a6")
    ax2.bar(x - 0.5 * w2, scr_p, width=w2, label="Scripted Expert", color="#fbbc04")
    ax2.bar(x + 0.5 * w2, ppo_p, width=w2, label="PPO-RL (Standard)", color="#1a73e8")
    ax2.bar(x + 1.5 * w2, clut_p, width=w2, label="PPO-RL (Full Clutter Zero-Shot)", color="#34a853")
    ax2.set_xticks(x)
    ax2.set_xticklabels([SHORT_LABELS[t] for t in tasks], fontsize=9)
    ax2.set_ylabel("Mean Max Official Task Progress (%)")
    ax2.set_ylim(0, 110)
    ax2.set_title("Official Task Progress & Zero-Shot Clutter Scaling")
    ax2.grid(axis="y", alpha=0.3)
    ax2.legend(frameon=False, fontsize=8)

    fig.tight_layout()
    p1 = plots_dir / "benchmark_comparison.png"
    fig.savefig(p1)
    plt.close(fig)
    saved.append(p1)

    # 2. Training Learning Curves across all 5 tasks
    fig, axes = plt.subplots(1, len(tasks), figsize=(3.2 * len(tasks), 3.6), dpi=160, sharey=True)
    if len(tasks) == 1:
        axes = [axes]
    for ax, task in zip(axes, tasks):
        cfile = curves_dir / f"{task}.json"
        if cfile.exists():
            hist = json.loads(cfile.read_text())
            steps = [h["timesteps"] / 1000.0 for h in hist]
            srs = [h["strict_success_rate"] * 100 for h in hist]
            progs = [h["mean_max_progress"] * 100 for h in hist]
            ax.plot(steps, srs, marker="o", ms=3.5, lw=2.0, color="#1a73e8", label="Strict SR (%)")
            ax.plot(steps, progs, marker="s", ms=3.0, lw=1.6, ls="--", color="#34a853", label="Progress (%)")
        ax.set_title(SHORT_LABELS[task].replace("\n", " "), fontsize=10)
        ax.set_xlabel("PPO Steps (k)", fontsize=8.5)
        ax.set_ylim(-5, 108)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("Strict Eval Performance (%)")
    axes[0].legend(loc="lower right", fontsize=7.5, frameon=False)
    fig.suptitle("PPO + OmniReset Strict Held-Out Learning Curves", fontsize=11)
    fig.tight_layout()
    p2 = plots_dir / "learning_curves.png"
    fig.savefig(p2)
    plt.close(fig)
    saved.append(p2)
    return saved


def write_markdown_report(results: dict, alignment_path: Path, report_path: Path) -> None:
    align = json.loads(alignment_path.read_text())["summary"] if alignment_path.exists() else {}
    lines = [
        "# ABC-130K Sim-to-Real RL Benchmark & Policy Quality Report",
        "",
        "## 1. Real-to-Sim Trajectory Alignment Audit",
        "",
    ]
    if align:
        lines.extend(
            [
                f"- **Real ABC-130K episodes audited:** {align['num_real_episodes_audited']} (`put_the_plastic_bottles_in_the_bin`, 30 Hz YAM hardware)",
                f"- **Open-loop arm joint tracking RMSE (real -> MuJoCo YAM):** `{align['real_mean_arm_joint_rmse_deg']:.2f}°` across 12 arm joints",
                f"- **Open-loop fingertip TCP RMSE (real -> MuJoCo YAM):** `{align['real_mean_left_tcp_rmse_mm']:.1f} mm` (left), `{align['real_mean_right_tcp_rmse_mm']:.1f} mm` (right)",
                f"- **Open-loop sim-episode replay RMSE:** `{align['sim_mean_arm_joint_rmse_deg']:.2f}°` (`{align['sim_mean_tcp_rmse_mm']:.1f} mm` TCP)",
                "",
            ]
        )

    n_std = results.get("eval_config", {}).get("n_standard_episodes", 20)
    lines.extend(
        [
            f"## 2. Policy Quality Evaluation Across All 5 Tasks ({n_std} Held-Out Seeds, 0% OmniReset)",
            "",
            "| Task | Random SR | Scripted SR | **PPO-RL SR (95% CI)** | **PPO Progress** | **Time to Success** | **Throughput** | **Sat %** | **Wrong Bin** | **Quality Score** |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for task, entry in results["tasks"].items():
        rnd = entry["random_standard"]
        scr = entry["scripted_standard"]
        ppo = entry.get("ppo_standard", {})
        ci = ppo.get("success_ci95", [0, 0])
        tts = f"{ppo['mean_time_to_success_s']:.1f}s" if ppo.get("mean_time_to_success_s") is not None else "—"
        lines.append(
            f"| `{task}` | {rnd['success_rate']*100:.0f}% | {scr['success_rate']*100:.0f}% | "
            f"**{ppo.get('success_rate', 0)*100:.0f}%** [{ci[0]*100:.0f}–{ci[1]*100:.0f}%] | "
            f"{ppo.get('mean_max_progress', 0)*100:.1f}% | {tts} | "
            f"{ppo.get('throughput_objs_per_min', 0):.1f}/min | "
            f"{ppo.get('actuator_sat_pct', 0):.1f}% | {ppo.get('wrong_bin_rate', 0)*100:.0f}% | "
            f"**{ppo.get('composite_quality_score', 0):.1f}/100** |"
        )

    lines.extend(
        [
            "",
            "## 3. Zero-Shot Full-Clutter Scaling vs Published ABC-DiT-XL (8GB BC) Reference",
            "",
            "| Task | PPO-RL Full-Clutter SR | PPO-RL Full-Clutter Progress | PPO Throughput | Published ABC-DiT-XL BC SR | Published ABC-DiT-XL Progress |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for task, entry in results["tasks"].items():
        clut = entry.get("ppo_full_clutter", {})
        ref = entry.get("published_abc_dit_ref", {})
        ref_sr = f"{ref['success_rate']*100:.1f}%" if ref.get("success_rate") is not None else "N/A"
        ref_p = f"{ref['mean_max_progress']*100:.1f}%" if ref.get("mean_max_progress") is not None else "N/A"
        lines.append(
            f"| `{task}` | {clut.get('success_rate', 0)*100:.0f}% | {clut.get('mean_max_progress', 0)*100:.1f}% | "
            f"{clut.get('throughput_objs_per_min', 0):.1f}/min | {ref_sr} | {ref_p} |"
        )

    lines.append("")
    report_path.write_text("\n".join(lines))


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate all trained ABC-130K RL policies.")
    parser.add_argument("--tasks", nargs="+", default=list(SUPPORTED_TASKS), choices=list(SUPPORTED_TASKS))
    parser.add_argument("--n-standard", type=int, default=20)
    parser.add_argument("--n-clutter", type=int, default=10)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    out_dir = PROJECT_ROOT / "outputs"
    results = run_full_eval_suite(
        checkpoint_root=PROJECT_ROOT / "checkpoints",
        output_dir=out_dir,
        tasks=tuple(args.tasks),
        n_standard_episodes=args.n_standard,
        n_clutter_episodes=args.n_clutter,
        max_workers=args.workers,
    )
    generate_plots(results, out_dir / "learning_curves", out_dir / "plots")
    write_markdown_report(results, out_dir / "alignment_report.json", out_dir / "EVAL_REPORT.md")
    print(f"\nEvaluation complete! Report written to {out_dir / 'EVAL_REPORT.md'}")


if __name__ == "__main__":
    main()
