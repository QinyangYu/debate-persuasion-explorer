"""HW3 experiments: HW2 baseline vs. the issue-attention dissonance layer.

Every run uses the HW2 data, the fixed debate-level split (split seed 7400),
the HW2 hyperparameters (training.train.TrainConfig) and training budget
(60 epochs, AdamW, class-weighted cross-entropy, best epoch by validation
Switch PR-AUC, threshold tuned on showcase-like validation debates). Only the
model differs. The run seed changes only the weight initialisation, dropout
masks and batch order.

    python -m training.hw3_experiments                                   # all variants, 5 seeds
    python -m training.hw3_experiments --variants baseline category --seeds 7400

Writes one JSON per run to outputs/hw3/runs/ (weights to outputs/hw3/models/).
"""

from __future__ import annotations

import argparse
import json
import random
import time
from collections import Counter
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from training.features import (
    FeatureEncoder,
    issue_vector,
    load_background_rows,
    load_rows,
    side_debater_profiles,
    split_background_by_debate,
)
from training.issue_attention import IssueAttentionMLP, PackedBaselineMLP, PerIssueAgreementMLP
from training.train import (
    DEFAULT_BACKGROUND_DATA,
    DEFAULT_BACKGROUND_PROFILES,
    DEFAULT_TEST_DATA,
    PROJECT,
    TrainConfig,
    _average_precision,
    _subset,
    choose_threshold,
    evaluate,
    showcase_like_indices,
)


SPLIT_SEED = 7400
DEFAULT_OUTPUT = PROJECT / "outputs" / "hw3"
VARIANTS: dict[str, dict[str, Any]] = {
    "baseline": {"kind": "baseline"},                      # HW2 model, unchanged
    "uniform": {"kind": "attention", "mode": "uniform"},   # layer frozen at 1/48: must equal baseline
    "global": {"kind": "attention", "mode": "global"},     # simplified: one weighting for all debates
    "category": {"kind": "attention", "mode": "category"}, # full design
    "per_issue_mlp": {"kind": "per_issue"},                # control: 96 per-issue agreements as raw inputs
}


def _packed(rows: list[dict[str, Any]], encoder: FeatureEncoder) -> TensorDataset:
    features = torch.tensor([encoder.transform(row) for row in rows], dtype=torch.float32)
    debaters = []
    for row in rows:
        same, other = side_debater_profiles(row)
        debaters.append([*issue_vector(same), *issue_vector(other)])
    packed = torch.cat([features, torch.tensor(debaters, dtype=torch.float32)], dim=1)
    labels = torch.tensor([row["label"] for row in rows], dtype=torch.long)
    return TensorDataset(packed, labels)


def load_data() -> dict[str, Any]:
    background = load_background_rows(DEFAULT_BACKGROUND_DATA, DEFAULT_BACKGROUND_PROFILES, None)
    train_rows, validation_rows = split_background_by_debate(background, SPLIT_SEED)
    test_rows = load_rows(DEFAULT_TEST_DATA, {})
    encoder = FeatureEncoder.fit(train_rows)
    names = encoder.feature_names
    categories = [i for i, name in enumerate(names) if name.startswith("category=")]
    issues = [i for i, name in enumerate(names) if name.startswith("voter_issue=")]
    validation = _packed(validation_rows, encoder)
    return {
        "layout": {
            "input_dim": encoder.dimension,
            "belief_start": names.index("voter_issue_coverage"),
            "category_slice": slice(categories[0], categories[-1] + 1),
            "voter_issue_slice": slice(issues[0], issues[-1] + 1),
            "category_names": [names[i].split("=", 1)[1] for i in categories],
        },
        "train": _packed(train_rows, encoder),
        "validation": validation,
        "calibration": _subset(validation, showcase_like_indices(validation_rows)),
        "test": _packed(test_rows, encoder),
    }


def build_model(variant: str, layout: dict[str, Any], config: TrainConfig) -> nn.Module:
    spec = VARIANTS[variant]
    mlp = {
        "hidden_units": config.hidden_units,
        "hidden_layers": config.hidden_layers,
        "activation": config.activation,
        "dropout": config.dropout,
    }
    if spec["kind"] == "baseline":
        return PackedBaselineMLP(layout["input_dim"], **mlp)
    if spec["kind"] == "per_issue":
        return PerIssueAgreementMLP(layout["input_dim"], layout["voter_issue_slice"], **mlp)
    return IssueAttentionMLP(
        layout["input_dim"], layout["belief_start"], layout["category_slice"], layout["voter_issue_slice"],
        mode=spec["mode"], **mlp,
    )


@torch.no_grad()
def _pr_auc_well_covered(model: nn.Module, dataset: TensorDataset, layout: dict[str, Any]) -> float:
    """Switch PR-AUC among voters who answered at least 25 big issues (where the layer has data)."""

    model.eval()
    packed, labels = dataset.tensors
    selected = (packed[:, layout["voter_issue_slice"]] != 0).sum(dim=1) >= 25
    scores = torch.softmax(model(packed[selected]), dim=1)[:, 1]
    return _average_precision(labels[selected].tolist(), scores.tolist())


def run(
    variant: str, seed: int, data: dict[str, Any], config: TrainConfig, output_dir: Path, build=None
) -> dict[str, Any]:
    """Train one variant with one seed. HW4 passes its own `build(variant, layout, config, seed)`."""

    random.seed(seed)
    torch.manual_seed(seed)
    model = build(variant, data["layout"], config, seed) if build else build_model(variant, data["layout"], config)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    labels = data["train"].tensors[1].tolist()
    counts = Counter(labels)
    class_weights = torch.tensor([len(labels) / (2 * counts[k]) for k in range(2)], dtype=torch.float32)
    loss_fn = nn.CrossEntropyLoss(weight=class_weights)
    loader = DataLoader(data["train"], batch_size=config.batch_size, shuffle=True,
                        generator=torch.Generator().manual_seed(seed))

    history, best_state, best_epoch, best_score, best_loss = [], None, 0, -1.0, float("inf")
    train_seconds = 0.0
    for epoch in range(1, config.epochs + 1):
        model.train()
        start = time.perf_counter()
        for features, targets in loader:
            optimizer.zero_grad()
            loss_fn(model(features), targets).backward()
            optimizer.step()
        train_seconds += time.perf_counter() - start
        train_metrics = evaluate(model, data["train"], loss_fn)
        validation_metrics = evaluate(model, data["validation"], loss_fn)
        history.append({
            "epoch": epoch,
            "train_loss": train_metrics["loss"],
            "validation_loss": validation_metrics["loss"],
            "train_pr_auc": train_metrics["switch_pr_auc"],
            "validation_pr_auc": validation_metrics["switch_pr_auc"],
        })
        score = validation_metrics["switch_pr_auc"]
        if score > best_score or (score == best_score and validation_metrics["loss"] < best_loss):
            best_score, best_loss, best_epoch = score, validation_metrics["loss"], epoch
            best_state = {name: tensor.detach().clone() for name, tensor in model.state_dict().items()}

    model.load_state_dict(best_state)
    threshold = choose_threshold(model, data["calibration"], loss_fn)
    metrics = {}
    for split in ("train", "validation", "test"):
        result = evaluate(model, data[split], loss_fn, threshold)
        result.pop("per_class", None)
        metrics[split] = result
    relevance = None
    if isinstance(model, IssueAttentionMLP):
        with torch.no_grad():
            weights = model.attention.relevance(torch.eye(len(data["layout"]["category_names"])))
        relevance = {name: weights[i].tolist() for i, name in enumerate(data["layout"]["category_names"])}

    record = {
        "variant": variant,
        "seed": seed,
        "split_seed": SPLIT_SEED,
        "config": {**config.__dict__, "seed": seed},
        "parameters": sum(p.numel() for p in model.parameters()),
        "best_epoch": best_epoch,
        "decision_threshold": threshold,
        "seconds_per_epoch": train_seconds / config.epochs,
        "metrics": metrics,
        "validation_pr_auc_voters_25plus_issues": _pr_auc_well_covered(model, data["validation"], data["layout"]),
        "relevance_by_category": relevance,
        **getattr(model, "record_extras", {}),
        "history": history,
    }
    (output_dir / "runs").mkdir(parents=True, exist_ok=True)
    (output_dir / "models").mkdir(parents=True, exist_ok=True)
    (output_dir / "runs" / f"{variant}_seed{seed}.json").write_text(json.dumps(record, indent=1), encoding="utf-8")
    torch.save(model.state_dict(), output_dir / "models" / f"{variant}_seed{seed}.pt")
    return record


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the HW3 issue-attention experiments.")
    parser.add_argument("--variants", nargs="+", choices=list(VARIANTS), default=list(VARIANTS))
    parser.add_argument("--seeds", nargs="+", type=int, default=[7400, 7401, 7402, 7403, 7404])
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    config = TrainConfig()
    data = load_data()
    for variant in args.variants:
        for seed in args.seeds:
            record = run(variant, seed, data, config, args.output_dir)
            print(
                f"{variant:14s} seed {seed}  best epoch {record['best_epoch']:2d}  "
                f"val PR-AUC {record['metrics']['validation']['switch_pr_auc']:.4f}  "
                f"test PR-AUC {record['metrics']['test']['switch_pr_auc']:.4f}",
                flush=True,
            )


if __name__ == "__main__":
    main()
