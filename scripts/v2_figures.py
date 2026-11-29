"""Figures for the v2 experiments (reads run directories and report.json; needs matplotlib).

landscape_<screen>.png   base per-cell accuracy on the 4-D grid (held-out cells boxed)
dynamics_<model>.png     informative-group rate and training reward vs sampled tokens
allocation_<model>.png   where each curriculum spent its samples, over training
curves_<model>.png       held-out macro accuracy vs sampled tokens (periodic evals)
gains_<model>.png        per-cell final accuracy minus base accuracy, per arm
budget-effects.png/.pdf  paired seed-0 accuracy differences on the original or fresh puzzles
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

SCRATCH = Path("/nfs/roberts/scratch/pi_jks79/yd456/acg-v2")
OOD = {"L2S5NO8", "L2S6RO0", "L3S4NO8", "L3S5RO0", "L4S4RO8", "L4S5NO0"}
ARM_ORDER = ["uniform", "scalar", "factorized", "joint", "joint_lr", "static", "joint+mask"]
COLORS = {
    "uniform": "#6b7280",
    "scalar": "#d97706",
    "factorized": "#2563eb",
    "joint": "#dc2626",
    "joint_lr": "#7c3aed",
    "static": "#059669",
    "joint+mask": "#f472b6",
}
LENGTHS, SYMBOLS = (2, 3, 4), (3, 4, 5, 6)
VARIANTS = (("R", 0), ("R", 8), ("N", 0), ("N", 8))


def load_jsonl(path):
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def arm_label(config):
    """Arm name plus any non-default knobs (overlong masking, exploration, learning rate)."""
    label = config.get("arm", "?")
    if config.get("mask_truncated"):
        label += "+mask"
    if config.get("sel_exploration", 0.1) != 0.1:
        label += f"+eps{config['sel_exploration']:g}"
    if config.get("lr", 2e-5) != 2e-5:
        label += f"+lr{config['lr']:g}"
    return label


def cell_acc(eval_dir):
    summary = eval_dir / "summary.json"
    if not summary.exists():
        return None
    return {n: c["acc"] for n, c in json.loads(summary.read_text())["cells"].items()}


def grid_panel(ax, values, title, vmin, vmax, cmap):
    """4 blocks (repeats x overlap) of length x symbols."""
    image = np.full((len(LENGTHS), len(SYMBOLS) * 4 + 3), np.nan)
    for b, (rep, ov) in enumerate(VARIANTS):
        for i, length in enumerate(LENGTHS):
            for j, sym in enumerate(SYMBOLS):
                name = f"L{length}S{sym}{rep}O{ov}"
                if name in values:
                    image[i, b * 5 + j] = values[name]
    im = ax.imshow(image, vmin=vmin, vmax=vmax, cmap=cmap, aspect="auto")
    for b, (rep, ov) in enumerate(VARIANTS):
        for i, length in enumerate(LENGTHS):
            for j, sym in enumerate(SYMBOLS):
                name = f"L{length}S{sym}{rep}O{ov}"
                if name not in values:
                    continue
                ax.text(b * 5 + j, i, f"{values[name]:.2f}", ha="center", va="center", fontsize=6)
                if name in OOD:
                    ax.add_patch(
                        plt.Rectangle(
                            (b * 5 + j - 0.5, i - 0.5), 1, 1, fill=False, lw=1.5, ec="black"
                        )
                    )
    ax.set_yticks(range(len(LENGTHS)), [f"len {n}" for n in LENGTHS])
    ticks, labels = [], []
    for b, (rep, ov) in enumerate(VARIANTS):
        for j, sym in enumerate(SYMBOLS):
            ticks.append(b * 5 + j)
            labels.append(str(sym))
        ax.text(
            b * 5 + 1.5,
            -0.85,
            f"{'repeats' if rep == 'R' else 'no repeats'}, overlap {ov / 10:.1f}",
            ha="center",
            fontsize=7,
        )
    ax.set_xticks(ticks, labels, fontsize=7)
    ax.set_xlabel("symbols (black box = held-out cell)", fontsize=7)
    ax.set_title(title, fontsize=9, pad=24)
    return im


def runs_by_model():
    out = defaultdict(dict)
    for run in sorted((SCRATCH / "runs").glob("v2-*")):
        config_path = run / "config.json"
        if not config_path.exists() or not (run / "train_log.jsonl").exists():
            continue
        config = json.loads(config_path.read_text())
        arm = arm_label(config)
        out[config["model"].split("/")[-1]][arm] = run
    return out


def rolling(values, k=5):
    values = np.asarray(values, dtype=float)
    if len(values) < k:
        return values
    kernel = np.ones(k) / k
    head = [values[: i + 1].mean() for i in range(k - 1)]
    return np.concatenate([head, np.convolve(values, kernel, mode="valid")])


def budget_effects(bundle, *, fresh=False):
    """Show every recorded answer budget for the two high-LR model-size contrasts."""
    if fresh:
        report = json.loads((bundle / "results.json").read_text())
        if not report["complete"]:
            raise ValueError("The fresh comparison requires all four saved policies")
        pairs = {f"Qwen/Qwen3-{size}": report["contrasts"][size.lower()] for size in ("8B", "14B")}
        budgets = sorted(map(int, report["contrasts"]["14b minus 8b"]))
        title = "Adaptive curriculum effects on fresh Mastermind puzzles"
    else:
        report = json.loads((bundle / "report.json").read_text())
        pairs = {
            p["model"]: p["contrasts"]
            for p in report["matched_pairs"]
            if p["seed"] == 0 and p["lr"] == 5e-5
        }
        budgets = sorted(map(int, report["exploratory_interaction"]))
        title = "Adaptive curriculum effects across answer budgets"
    with plt.rc_context({"font.size": 10, "pdf.fonttype": 42, "savefig.facecolor": "white"}):
        fig, ax = plt.subplots(figsize=(6.8, 3.7), layout="constrained")
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#e4e7e8", linewidth=0.65)
        ax.axhline(0, color="#43505a", linewidth=1)
        ax.spines[["top", "right"]].set_visible(False)
        for size, color, marker in (("14B", "#17527d", "D"), ("8B", "#a24719", "o")):
            name = f"Qwen3-{size}"
            scores = pairs[f"Qwen/{name}"]
            if {int(c) for c in scores} != set(budgets):
                raise ValueError(f"{name} has a different set of scored answer budgets")
            point, low, high = (
                100 * np.array([scores[str(cap)][key] for cap in budgets])
                for key in ("estimate", "lo", "hi")
            )
            ax.errorbar(
                budgets,
                point,
                yerr=[point - low, high - point],
                fmt=marker,
                color=color,
                markersize=5,
                capsize=3.5,
                elinewidth=1.3,
            )
            ax.annotate(
                name,
                (budgets[-1], point[-1]),
                xytext=(9, 0),
                textcoords="offset points",
                va="center",
                color=color,
                weight="bold",
            )
        ax.set_xticks(budgets, [f"{cap:,}" for cap in budgets])
        ax.set_yticks(np.arange(-15, 16, 5))
        ax.set_xlim(budgets[0] - 1100, budgets[-1] + (5600 if fresh else 3200))
        ax.margins(y=0.08)
        ax.set_xlabel("Answer budget (generated tokens)")
        ax.set_ylabel("Adaptive minus uniform accuracy\n(percentage points)")
        ax.set_title(title, loc="left", fontsize=12, weight="bold", pad=10)
        fig.supxlabel(
            "Training seed 0  ·  144 puzzles  ·  4 responses per puzzle and policy  ·  "
            "95% paired bootstrap intervals",
            fontsize=8,
            color="#43505a",
        )
        fig.savefig(bundle / "budget-effects.png", dpi=300)
        fig.savefig(
            bundle / "budget-effects.pdf",
            metadata={"Title": title, "CreationDate": None, "ModDate": None},
        )
        plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=SCRATCH / "figures")
    panel = p.add_mutually_exclusive_group()
    panel.add_argument("--closeout", type=Path, help="Render the original budget comparison")
    panel.add_argument("--fresh", type=Path, help="Render a completed fresh-saved comparison")
    args = p.parse_args()
    if args.closeout or args.fresh:
        budget_effects(args.closeout or args.fresh, fresh=bool(args.fresh))
        return
    args.out.mkdir(parents=True, exist_ok=True)

    screens = {}
    for screen in sorted((SCRATCH / "runs").glob("screen-*")):
        acc = cell_acc(screen / "eval")
        if acc:
            screens[screen.name] = acc
            fig, ax = plt.subplots(figsize=(11, 3.0))
            im = grid_panel(ax, acc, f"{screen.name}: base accuracy", 0, 1, "viridis")
            fig.colorbar(im, ax=ax, fraction=0.02)
            fig.tight_layout()
            fig.savefig(args.out / f"landscape_{screen.name}.png", dpi=160)
            plt.close(fig)

    for model, arms in runs_by_model().items():
        extra = sorted(a for a in arms if a not in ARM_ORDER)
        ordered = [a for a in ARM_ORDER if a in arms] + extra
        logs = {}
        for arm in ordered:
            log = {r["step"]: r for r in load_jsonl(arms[arm] / "train_log.jsonl")}
            logs[arm] = [log[k] for k in sorted(log)]
        base = screens.get(f"screen-{model.lower()}")

        # Dynamics: informative-group rate and reward vs sampled tokens.
        fig, axes = plt.subplots(1, 3, figsize=(13, 3.4))
        for arm in ordered:
            rows = logs[arm]
            if not rows:
                continue
            x = [r["tokens"] / 1e6 for r in rows]
            inf = [r["informative_groups"] / sum(r["sampled"].values()) for r in rows]
            grad = [r["trained_tokens"] / r["step_tokens"] for r in rows]
            kw = dict(color=COLORS.get(arm), label=arm, lw=1.4)
            axes[0].plot(x, rolling(inf), **kw)
            axes[1].plot(x, rolling(grad), **kw)
            axes[2].plot(x, rolling([r["reward"] for r in rows]), **kw)
        axes[0].set_ylabel("informative groups / prompts")
        axes[1].set_ylabel("gradient tokens / sampled tokens")
        axes[2].set_ylabel("training reward (selected cells)")
        for ax in axes:
            ax.set_xlabel("sampled tokens (M)")
            ax.grid(alpha=0.3)
        axes[0].legend(fontsize=7)
        fig.suptitle(f"{model}: training dynamics (5-step rolling mean)", fontsize=10)
        fig.tight_layout()
        fig.savefig(args.out / f"dynamics_{model}.png", dpi=160)
        plt.close(fig)

        # Allocation: share of prompts per cell in equal-token windows.
        cells = sorted(
            {c for rows in logs.values() for r in rows for c in r["probs"]},
            key=lambda c: -(base or {}).get(c, 0),
        )
        if cells:
            fig, axes = plt.subplots(1, len(ordered), figsize=(2.3 * len(ordered) + 1, 7))
            axes = np.atleast_1d(axes)
            for ax, arm in zip(axes, ordered, strict=True):
                rows = logs[arm]
                windows = 10
                total = rows[-1]["tokens"] if rows else 1
                share = np.zeros((len(cells), windows))
                for r in rows:
                    w = min(windows - 1, int(windows * (r["tokens"] - 1) / total))
                    for c, n in r["sampled"].items():
                        share[cells.index(c), w] += n
                share /= np.maximum(1, share.sum(axis=0, keepdims=True))
                ax.imshow(share, aspect="auto", cmap="magma", vmin=0, vmax=0.25)
                ax.set_title(arm, fontsize=9)
                ax.set_xlabel("training decile", fontsize=7)
                ax.set_xticks([])
                if ax is axes[0]:
                    labels = [f"{c} ({(base or {}).get(c, float('nan')):.2f})" for c in cells]
                    ax.set_yticks(range(len(cells)), labels, fontsize=5)
                else:
                    ax.set_yticks([])
            fig.suptitle(
                f"{model}: share of prompts per cell (rows sorted by base accuracy)", fontsize=10
            )
            fig.tight_layout()
            fig.savefig(args.out / f"allocation_{model}.png", dpi=160)
            plt.close(fig)

        # Held-out learning curves from periodic evals (+ final eval at its own budget).
        fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
        for arm in ordered:
            run = arms[arm]
            log = {r["step"]: r for r in logs[arm]}
            points = []
            for summary in sorted((run / "eval").glob("step_*/summary.json")):
                step = int(summary.parent.name.split("_")[1])
                acc = cell_acc(summary.parent)
                train = [v for c, v in acc.items() if c not in OOD]
                ood = [v for c, v in acc.items() if c in OOD]
                tokens = log.get(step, {}).get("tokens", 0) / 1e6
                points.append((tokens, np.mean(train), np.mean(ood)))
            if points:
                xs, tr, od = zip(*points, strict=True)
                axes[0].plot(xs, tr, "o-", color=COLORS.get(arm), label=arm, ms=3)
                axes[1].plot(xs, od, "o-", color=COLORS.get(arm), label=arm, ms=3)
        axes[0].set_title("training cells (8 puzzles x 2 samples per cell)", fontsize=9)
        axes[1].set_title("held-out cells", fontsize=9)
        for ax in axes:
            ax.set_xlabel("sampled tokens (M)")
            ax.set_ylabel("macro accuracy")
            ax.grid(alpha=0.3)
        axes[0].legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(args.out / f"curves_{model}.png", dpi=160)
        plt.close(fig)

        # Per-cell final gains over the base model.
        finals = {a: cell_acc(arms[a] / "eval" / "final") for a in ordered}
        finals = {a: v for a, v in finals.items() if v}
        if base and finals:
            fig, axes = plt.subplots(len(finals), 1, figsize=(11, 2.4 * len(finals)))
            axes = np.atleast_1d(axes)
            for ax, (arm, acc) in zip(axes, finals.items(), strict=True):
                gain = {c: acc[c] - base[c] for c in acc if c in base}
                mean_train = np.mean([v for c, v in gain.items() if c not in OOD])
                mean_ood = np.mean([v for c, v in gain.items() if c in OOD])
                title = f"{arm}: final - base (train {mean_train:+.3f}, held-out {mean_ood:+.3f})"
                im = grid_panel(ax, gain, title, -0.4, 0.4, "RdBu")
            fig.colorbar(im, ax=axes, fraction=0.02)
            fig.savefig(args.out / f"gains_{model}.png", dpi=160, bbox_inches="tight")
            plt.close(fig)
    print(f"figures in {args.out}: {sorted(p.name for p in args.out.glob('*.png'))}")


if __name__ == "__main__":
    main()
