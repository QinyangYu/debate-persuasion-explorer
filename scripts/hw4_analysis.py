"""Results, figures, and test examples for the HW4 experiments.

    python -m training.hw4_experiments      # 5 variants x 5 seeds
    python -m training.export_hw4_models    # app models + primary model
    python scripts/hw4_analysis.py

Reads outputs/hw4/runs/*.json, outputs/hw4/models/*.pt, and backend/model/models.json.
Writes outputs/hw4/summary.json (shown in the app), outputs/hw4/results.md,
outputs/hw4/examples.md, and figures 2-4 in outputs/hw4/figures/. The test examples and the
voter-propensity failure analysis need backend/model/models.json and the exported models.
"""

from __future__ import annotations

import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import torch  # noqa: E402

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from training.belief_encoder import SiameseBeliefMLP  # noqa: E402
from training.export_hw4_models import LABELS, SELECTION_RULE  # noqa: E402
from training.hw3_experiments import load_data  # noqa: E402
from training.issue_attention import IssueAttentionMLP, PackedBaselineMLP  # noqa: E402
from training.train import _average_precision, TrainConfig  # noqa: E402

OUTPUT = PROJECT / "outputs" / "hw4"
FIGURES = OUTPUT / "figures"
MANIFEST = PROJECT / "backend" / "model" / "models.json"
ORDER = ["hw2_mlp", "hw3_global_attention", "siamese", "siamese_pretrained", "siamese_frozen"]
SHORT = {
    "hw2_mlp": "HW2 MLP",
    "hw3_global_attention": "HW3 global attention",
    "siamese": "Siamese",
    "siamese_pretrained": "Siamese + pretraining",
    "siamese_frozen": "Siamese, pretrained + frozen",
}
SURFACE, TEXT, TEXT_SECONDARY, GRID, NEUTRAL = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df", "#8c8b86"
COLORS = {
    "hw2_mlp": NEUTRAL,
    "hw3_global_attention": "#1baf7a",
    "siamese": "#2a78d6",
    "siamese_pretrained": "#eda100",
    "siamese_frozen": "#8a4fd3",
}
COVERAGE_BINS = [(0, 0, "0 issues"), (1, 24, "1–24 issues"), (25, 48, "25–48 issues")]
METRICS = {
    "validation_pr_auc": ("validation", "switch_pr_auc"),
    "test_pr_auc": ("test", "switch_pr_auc"),
    "test_balanced_accuracy": ("test", "balanced_accuracy"),
    "test_switch_f1": ("test", "switch_f1"),
    "test_switch_precision": ("test", "switch_precision"),
    "test_switch_recall": ("test", "switch_recall"),
}


def style() -> None:
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "axes.edgecolor": GRID, "axes.labelcolor": TEXT_SECONDARY, "axes.titlecolor": TEXT,
        "axes.titlesize": 12, "axes.titleweight": "bold", "axes.labelsize": 10.5,
        "xtick.color": TEXT_SECONDARY, "ytick.color": TEXT_SECONDARY,
        "xtick.labelsize": 9.5, "ytick.labelsize": 9.5,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
        "axes.spines.top": False, "axes.spines.right": False,
        "legend.frameon": False, "legend.fontsize": 9.5, "font.family": "DejaVu Sans",
    })


def mean_sd(values: list[float]) -> dict[str, float]:
    return {"mean": statistics.mean(values), "sd": statistics.stdev(values) if len(values) > 1 else 0.0}


def load_runs() -> dict[str, dict[int, dict[str, Any]]]:
    runs: dict[str, dict[int, dict[str, Any]]] = {}
    for path in sorted((OUTPUT / "runs").glob("*.json")):
        record = json.loads(path.read_text(encoding="utf-8"))
        runs.setdefault(record["variant"], {})[record["seed"]] = record
    return {variant: runs[variant] for variant in ORDER if variant in runs}


def metric(record: dict[str, Any], name: str) -> float:
    split, key = METRICS[name]
    return record["metrics"][split][key]


def paired(runs, variant: str, reference: str, name: str = "validation_pr_auc") -> dict[str, Any] | None:
    if variant == reference:
        return None
    seeds = sorted(set(runs[variant]) & set(runs[reference]))
    differences = [metric(runs[variant][s], name) - metric(runs[reference][s], name) for s in seeds]
    return {**mean_sd(differences), "seeds_better": sum(d > 0 for d in differences), "seeds": len(seeds),
            "per_seed": dict(zip(seeds, differences))}


def summary(runs) -> dict[str, Any]:
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8")) if MANIFEST.exists() else {}
    in_app = {model["variant"] for model in manifest.get("models", [])}
    primary = next((m["variant"] for m in manifest.get("models", []) if m["key"] == manifest.get("primary")), None)
    variants = []
    for variant, records in runs.items():
        first = next(iter(records.values()))
        variants.append({
            "key": variant,
            "label": LABELS[variant],
            "parameters": first["parameters"],
            "trainable_parameters": first.get("trainable_parameters", first["parameters"]),
            "in_app": variant in in_app,
            "metrics": {name: mean_sd([metric(r, name) for r in records.values()]) for name in METRICS},
            "paired_validation_vs_hw2": paired(runs, variant, "hw2_mlp"),
            "paired_validation_vs_hw3": paired(runs, variant, "hw3_global_attention"),
            "best_epoch": mean_sd([r["best_epoch"] for r in records.values()]),
            "train_loss_epoch60": mean_sd([r["history"][-1]["train_loss"] for r in records.values()]),
            "validation_loss_epoch60": mean_sd([r["history"][-1]["validation_loss"] for r in records.values()]),
            "pretraining_check": first.get("pretraining", {}).get("unseen_validation_check"),
        })
    seeds = sorted({seed for records in runs.values() for seed in records})
    return {"seeds": seeds, "selection_rule": SELECTION_RULE, "primary": primary, "variants": variants}


def figure_paired(runs) -> None:
    variants = [v for v in runs if v != "hw2_mlp"]
    fig, axis = plt.subplots(figsize=(8.6, 3.4))
    for row, variant in enumerate(variants):
        result = paired(runs, variant, "hw2_mlp")
        values = list(result["per_seed"].values())
        axis.scatter(values, [row] * len(values), s=42, color=COLORS[variant], alpha=0.75, zorder=3)
        axis.errorbar(result["mean"], row - 0.28, xerr=result["sd"], fmt="D", color=TEXT, ms=5, capsize=3, zorder=3)
        axis.text(0.0125, row, f"{result['mean']:+.4f}  ({result['seeds_better']}/{result['seeds']} better)",
                  va="center", fontsize=9.5, color=TEXT_SECONDARY)
    axis.axvline(0, color=TEXT, linewidth=1)
    axis.set_yticks(range(len(variants)), [SHORT[v] for v in variants])
    axis.invert_yaxis()
    axis.set_xlim(-0.03, 0.03)
    axis.set_xlabel("Validation Switch PR-AUC minus HW2 MLP, same seed")
    axis.set_title("Same-seed difference from HW2 (dots = seeds, ◆ = mean ± SD)", loc="left")
    fig.tight_layout()
    fig.savefig(FIGURES / "fig2_paired_differences.png", dpi=200)
    plt.close(fig)


def figure_curves(runs) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharex=True)
    for variant, records in runs.items():
        epochs = [entry["epoch"] for entry in next(iter(records.values()))["history"]]
        for axis, key in zip(axes, ("train_loss", "validation_loss")):
            values = [statistics.mean(r["history"][i][key] for r in records.values()) for i in range(len(epochs))]
            # HW2 is dashed and drawn on top: its curves almost coincide with HW3's.
            dashed = variant == "hw2_mlp"
            axis.plot(epochs, values, color=COLORS[variant], linewidth=1.6 if dashed else 2,
                      linestyle="--" if dashed else "-", zorder=3 if dashed else 2, label=SHORT[variant])
    axes[0].set_title("Training loss (mean of 5 seeds)", loc="left")
    axes[1].set_title("Validation loss (mean of 5 seeds)", loc="left")
    for axis in axes:
        axis.set_xlabel("Epoch")
    axes[0].set_ylabel("Class-weighted cross-entropy")
    axes[1].legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(FIGURES / "fig3_learning_curves.png", dpi=200)
    plt.close(fig)


def instantiate(variant: str, layout: dict[str, Any]) -> torch.nn.Module:
    config = TrainConfig()
    mlp = {"hidden_units": config.hidden_units, "hidden_layers": config.hidden_layers,
           "activation": config.activation, "dropout": config.dropout}
    if variant == "hw2_mlp":
        return PackedBaselineMLP(layout["input_dim"], **mlp)
    if variant == "hw3_global_attention":
        return IssueAttentionMLP(layout["input_dim"], layout["belief_start"], layout["category_slice"],
                                 layout["voter_issue_slice"], mode="global", **mlp)
    return SiameseBeliefMLP(layout["input_dim"], layout["voter_issue_slice"], **mlp)


@torch.no_grad()
def coverage_analysis(runs) -> dict[str, Any]:
    """Validation PR-AUC by how many big issues the voter answered (pre-registered check)."""

    data = load_data()
    layout = data["layout"]
    packed, labels = data["validation"].tensors
    answered = (packed[:, layout["voter_issue_slice"]] != 0).sum(dim=1)
    groups = {}
    for low, high, name in COVERAGE_BINS:
        mask = (answered >= low) & (answered <= high)
        groups[name] = {"pairs": int(mask.sum()), "switchers": int(labels[mask].sum()),
                        "switch_rate": float(labels[mask].float().mean())}
    results: dict[str, dict[str, Any]] = {}
    for variant, records in runs.items():
        per_bin = {name: [] for _, _, name in COVERAGE_BINS}
        for seed in records:
            model = instantiate(variant, layout)
            model.load_state_dict(torch.load(OUTPUT / "models" / f"{variant}_seed{seed}.pt", weights_only=True))
            model.eval()
            scores = torch.softmax(model(packed), dim=1)[:, 1]
            for low, high, name in COVERAGE_BINS:
                mask = (answered >= low) & (answered <= high)
                per_bin[name].append(_average_precision(labels[mask].tolist(), scores[mask].tolist()))
        results[variant] = {name: mean_sd(values) for name, values in per_bin.items()}
    return {"groups": groups, "pr_auc": results}


def figure_coverage(coverage) -> None:
    variants = list(coverage["pr_auc"])
    names = [name for _, _, name in COVERAGE_BINS]
    width = 0.8 / len(variants)
    fig, axis = plt.subplots(figsize=(9, 3.6))
    for index, variant in enumerate(variants):
        values = [coverage["pr_auc"][variant][name]["mean"] for name in names]
        errors = [coverage["pr_auc"][variant][name]["sd"] for name in names]
        positions = [i - 0.4 + width * (index + 0.5) for i in range(len(names))]
        axis.bar(positions, values, width * 0.92, yerr=errors, color=COLORS[variant], label=SHORT[variant],
                 error_kw={"elinewidth": 0.8, "capsize": 2})
    for i, name in enumerate(names):
        group = coverage["groups"][name]
        axis.hlines(group["switch_rate"], i - 0.42, i + 0.42, colors=TEXT, linestyles="dashed", linewidth=1)
    axis.set_xticks(range(len(names)),
                    [f"Voter answered {n}\n({coverage['groups'][n]['pairs']:,} pairs, "
                     f"{coverage['groups'][n]['switchers']} switchers)" for n in names])
    axis.set_ylabel("Validation Switch PR-AUC")
    axis.set_title("By voter issue coverage (dashed = random ranking)", loc="left")
    axis.legend(ncol=5, loc="upper center", fontsize=8, columnspacing=1.0, handlelength=1.2)
    axis.set_ylim(0, max(axis.get_ylim()[1], 0.5))
    fig.tight_layout()
    fig.savefig(FIGURES / "fig4_coverage.png", dpi=200)
    plt.close(fig)


def test_predictions() -> list[dict[str, Any]]:
    """The app's predictions (all models) for every strict voter in the 51 test debates."""

    from backend.model_service import DEBATE_DATA_DIR, ModelService

    service = ModelService()
    rows = []
    for path in sorted(DEBATE_DATA_DIR.glob("*.json")):
        debate = json.loads(path.read_text(encoding="utf-8"))
        for voter in debate["voters"]:
            if voter.get("is_valid_transition"):
                result = service.predict(debate["id"], voter["username"])
                result["title"] = debate["title"]
                rows.append(result)
    return rows


def voter_propensity(rows: list[dict[str, Any]], false_alarm_voter: str | None) -> dict[str, Any]:
    """Failure analysis: how much of each model's score describes the voter rather than the debate.

    between_voter_share: 1 - within-voter sum of squares / total sum of squares, over voters with at
    least 3 test pairs. within_voter_roc_auc: the share of (switch, stay) pairs of the same voter in
    which the switch gets the higher probability (ties count half), over voters with both outcomes.
    """

    by_voter: dict[str, list[tuple[int, dict[str, float]]]] = defaultdict(list)
    for r in rows:
        by_voter[r["username"]].append(
            (int(r["observed_switched"]), {m["key"]: m["switch_probability"] for m in r["models"]}))
    multi = [x for x in by_voter.values() if len(x) >= 3]
    mixed = [x for x in by_voter.values() if len({y for y, _ in x}) == 2]

    def between_share(get) -> float:
        values = [get(t) for x in multi for t in x]
        grand = statistics.mean(values)
        total = sum((v - grand) ** 2 for v in values)
        within = sum((get(t) - statistics.mean(get(s) for s in x)) ** 2 for x in multi for t in x)
        return 1 - within / total

    def wins(pos: list[float], neg: list[float]) -> float:
        return sum((a > b) + 0.5 * (a == b) for a in pos for b in neg)

    comparisons = sum(sum(y for y, _ in x) * sum(1 - y for y, _ in x) for x in mixed)
    models = {}
    for m in rows[0]["models"]:
        key = m["key"]
        pos = [p[key] for x in by_voter.values() for y, p in x if y]
        neg = [p[key] for x in by_voter.values() for y, p in x if not y]
        within = sum(wins([p[key] for y, p in x if y], [p[key] for y, p in x if not y]) for x in mixed)
        models[key] = {
            "label": m["label"],
            "between_voter_share": round(between_share(lambda t: t[1][key]), 3),
            "roc_auc": round(wins(pos, neg) / (len(pos) * len(neg)), 3),
            "within_voter_roc_auc": round(within / comparisons, 3),
        }
    output = {
        "voters_with_3_or_more_pairs": len(multi),
        "their_pairs": sum(len(x) for x in multi),
        "observed_between_voter_share": round(between_share(lambda t: t[0]), 3),
        "voters_with_both_outcomes": len(mixed),
        "within_voter_comparisons": comparisons,
        "models": models,
    }
    if false_alarm_voter:
        pairs = [r for r in rows if r["username"] == false_alarm_voter]
        scores = [r["switch_probability"] for r in pairs]
        output["false_alarm_voter"] = {
            "username": false_alarm_voter,
            "test_pairs": len(pairs),
            "predicted_switch": sum(bool(r["predicted_switched"]) for r in pairs),
            "observed_switch": sum(bool(r["observed_switched"]) for r in pairs),
            "primary_probability_range": [round(min(scores), 3), round(max(scores), 3)],
        }
    return output


def examples(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Fixed rule on the test set, using the app's models: the most confident correct switch and
    stay, the most confident missed switcher and false alarm, and the largest HW2-HW4 disagreement."""

    probability = {
        result["username"] + result["debate_id"]: {m["key"]: m["switch_probability"] for m in result["models"]}
        for result in rows
    }
    switched = [r for r in rows if r["observed_switched"]]
    stayed = [r for r in rows if not r["observed_switched"]]
    picks = {
        "Correct switch (most confident)": max((r for r in switched if r["predicted_switched"]), key=lambda r: r["switch_probability"]),
        "Correct stay (most confident)": min((r for r in stayed if not r["predicted_switched"]), key=lambda r: r["switch_probability"]),
        "Missed switcher (most confident)": min((r for r in switched if not r["predicted_switched"]), key=lambda r: r["switch_probability"]),
        "False alarm (most confident)": max((r for r in stayed if r["predicted_switched"]), key=lambda r: r["switch_probability"]),
    }
    if any(m["key"] == "siamese_belief" for m in rows[0]["models"]):
        picks["Largest HW2–HW4 disagreement"] = max(
            rows, key=lambda r: abs(probability[r["username"] + r["debate_id"]]["hw2_mlp"]
                                    - probability[r["username"] + r["debate_id"]]["siamese_belief"]))
    output = []
    for kind, result in picks.items():
        beliefs = result["input_summary"]["beliefs"]
        output.append({
            "kind": kind,
            "debate_id": result["debate_id"],
            "title": result["title"],
            "username": result["username"],
            "observed_transition": result["observed_transition"],
            "probabilities": {m["label"]: round(m["switch_probability"], 3) for m in result["models"]},
            "voter_issues_answered": beliefs["voter_issues_answered"],
            "relative_dissonance": beliefs["relative_dissonance"],
            "learned_beliefs": result["learned_beliefs"],
        })
    return output


def write_markdown(table: dict[str, Any], coverage: dict[str, Any], picks: list[dict[str, Any]],
                   propensity: dict[str, Any] | None) -> None:
    lines = [
        "# HW4 results", "",
        f"Seeds: {', '.join(map(str, table['seeds']))}. Mean ± SD over seeds. Δ = same-seed difference in validation "
        "Switch PR-AUC (seeds better).", "",
        "| Variant | Parameters (trainable) | Validation PR-AUC | Test PR-AUC | Test balanced acc. | Test Switch F1 "
        "| Δ vs HW2 | Δ vs HW3 | Train loss @60 | Validation loss @60 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for v in table["variants"]:
        m = v["metrics"]

        def fmt(value, digits=3):
            return f"{value['mean']:.{digits}f} ± {value['sd']:.{digits}f}"

        def delta(value):
            return "" if value is None else f"{value['mean']:+.4f} ± {value['sd']:.4f} ({value['seeds_better']}/{value['seeds']})"

        lines.append(
            f"| {v['label']}{' ★' if v['key'] == table['primary'] else ''} | {v['parameters']:,} ({v['trainable_parameters']:,}) "
            f"| {fmt(m['validation_pr_auc'])} | {fmt(m['test_pr_auc'])} | {fmt(m['test_balanced_accuracy'])} "
            f"| {fmt(m['test_switch_f1'])} | {delta(v['paired_validation_vs_hw2'])} | {delta(v['paired_validation_vs_hw3'])} "
            f"| {fmt(v['train_loss_epoch60'])} | {fmt(v['validation_loss_epoch60'])} |"
        )
    lines += ["", f"★ primary model in the app. {table['selection_rule']}", ""]
    checks = [v for v in table["variants"] if v["pretraining_check"]]
    if checks:
        check = checks[0]["pretraining_check"]
        lines += [
            "## Pretraining check", "",
            f"Hidden stances of people unseen in pretraining (validation split): encoder {check['encoder_accuracy']:.3f} "
            f"vs. per-issue majority {check['majority_accuracy']:.3f} ({check['hidden_stances']:,} hidden stances, seed 7400).", "",
        ]
    names = [name for _, _, name in COVERAGE_BINS]
    lines += ["## Validation PR-AUC by voter issue coverage", "",
              "| Variant | " + " | ".join(names) + " |", "|---|" + "---:|" * len(names)]
    lines.append("| Pairs (switchers) | " + " | ".join(
        f"{coverage['groups'][n]['pairs']:,} ({coverage['groups'][n]['switchers']})" for n in names) + " |")
    for variant, values in coverage["pr_auc"].items():
        lines.append(f"| {LABELS[variant]} | " + " | ".join(
            f"{values[n]['mean']:.3f} ± {values[n]['sd']:.3f}" for n in names) + " |")
    if propensity:
        p = propensity
        lines += [
            "", "## Failure analysis: voter propensity (test set, app models)", "",
            f"Share of switch-probability variance between voters, over the {p['voters_with_3_or_more_pairs']} voters "
            f"with at least 3 test pairs ({p['their_pairs']:,} pairs); observed switching: "
            f"{p['observed_between_voter_share']:.2f}. Within-voter ROC-AUC compares a voter's own switches with "
            f"the same voter's stays ({p['voters_with_both_outcomes']} voters with both outcomes, "
            f"{p['within_voter_comparisons']} switch-stay comparisons).", "",
            "| Model | Between-voter share | Overall ROC-AUC | Within-voter ROC-AUC |",
            "|---|---:|---:|---:|",
        ]
        for m in p["models"].values():
            lines.append(f"| {m['label']} | {m['between_voter_share']:.2f} | {m['roc_auc']:.3f} | "
                         f"{m['within_voter_roc_auc']:.3f} |")
        if "false_alarm_voter" in p:
            f = p["false_alarm_voter"]
            low, high = f["primary_probability_range"]
            lines += ["", f"The most confident false alarm's voter, `{f['username']}`, has {f['test_pairs']} test pairs: "
                          f"the primary model predicts Switch in {f['predicted_switch']} (probability {low:.3f}–{high:.3f}), "
                          f"and the voter switched in {f['observed_switch']}."]
    lines += ["", "## Test examples (fixed selection rule; see examples.md)", ""]
    (OUTPUT / "results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    example_lines = ["# HW4 test examples", "",
                     "Fixed rule on the 1,863 test pairs, using the app's primary model: the most confident correct "
                     "switch and stay, the most confident missed switcher and false alarm, and the pair where the HW2 "
                     "and HW4 models disagree most.", ""]
    for pick in picks:
        example_lines += [
            f"## {pick['kind']}", "",
            f"- Debate: {pick['title']} (`{pick['debate_id']}`)",
            f"- Voter: `{pick['username']}`, recorded {pick['observed_transition']}",
            f"- Switch probability: " + "; ".join(f"{k} {v:.3f}" for k, v in pick["probabilities"].items()),
            f"- Voter answered {pick['voter_issues_answered']} of 48 issues; hand-built relative dissonance "
            f"{'n/a (no shared answered issue with one debater)' if pick['relative_dissonance'] is None else f'{pick['relative_dissonance']:+.2f}'}",
        ]
        if pick["learned_beliefs"]:
            learned = pick["learned_beliefs"]
            example_lines.append(
                f"- Learned similarity: backed {learned['similarity_same']:+.2f}, opposing "
                f"{learned['similarity_opposing']:+.2f}, learned dissonance {learned['learned_relative_dissonance']:+.2f}")
        example_lines.append("")
    (OUTPUT / "examples.md").write_text("\n".join(example_lines), encoding="utf-8")


def main() -> None:
    style()
    FIGURES.mkdir(parents=True, exist_ok=True)
    runs = load_runs()
    table = summary(runs)
    figure_paired(runs)
    figure_curves(runs)
    coverage = coverage_analysis(runs)
    figure_coverage(coverage)
    table["coverage"] = coverage
    picks, propensity = [], None
    if MANIFEST.exists():
        rows = test_predictions()
        picks = examples(rows)
        false_alarm = next((p["username"] for p in picks if p["kind"].startswith("False alarm")), None)
        propensity = voter_propensity(rows, false_alarm)
    table["examples"] = picks
    table["voter_propensity"] = propensity
    (OUTPUT / "summary.json").write_text(json.dumps(table, indent=1) + "\n", encoding="utf-8")
    write_markdown(table, coverage, picks, propensity)
    print((OUTPUT / "results.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
