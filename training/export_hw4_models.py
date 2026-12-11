"""Export the HW3 and HW4 models used by the web app, and choose the primary model.

Selection uses validation data only:
- the HW4 variant (no pretraining, pretraining, or pretrained and frozen) with
  the highest mean validation Switch PR-AUC over the five seeds represents the
  Siamese belief encoder;
- for HW3 and HW4, the seed with the highest validation PR-AUC is exported;
- the primary model is the one of HW2 / HW3 / HW4 whose variant has the highest
  mean validation PR-AUC.

The HW2 MLP is the existing backend/model/transition_mlp.pt (the HW2 deliverable,
also retrained by the in-app training lab).

    python -m training.export_hw4_models          # after python -m training.hw4_experiments

Writes backend/model/hw3_global_attention.pt, backend/model/siamese_belief.pt,
and backend/model/models.json.
"""

from __future__ import annotations

import json
from statistics import mean
from typing import Any

import torch

from training.features import TARGET_CLASSES, FeatureEncoder, load_background_rows, split_background_by_debate
from training.hw3_experiments import SPLIT_SEED
from training.hw4_experiments import DEFAULT_OUTPUT
from training.train import DEFAULT_BACKGROUND_DATA, DEFAULT_BACKGROUND_PROFILES, PROJECT, TrainConfig


MODEL_DIR = PROJECT / "backend" / "model"
LABELS = {
    "hw2_mlp": "HW2 MLP (baseline)",
    "hw3_global_attention": "HW3 global issue attention",
    "siamese": "HW4 Siamese belief encoder",
    "siamese_pretrained": "HW4 Siamese belief encoder + pretraining",
    "siamese_frozen": "HW4 Siamese belief encoder (pretrained, frozen)",
}
HW4_VARIANTS = ("siamese", "siamese_pretrained", "siamese_frozen")
APP_KEYS = {"hw2_mlp": "hw2_mlp", "hw3_global_attention": "hw3_global_attention",
            **{variant: "siamese_belief" for variant in HW4_VARIANTS}}
SELECTION_RULE = (
    "The primary model has the highest mean validation Switch PR-AUC over five seeds; "
    "each exported model is its variant's seed with the highest validation PR-AUC."
)


def load_runs() -> dict[str, list[dict[str, Any]]]:
    runs: dict[str, list[dict[str, Any]]] = {}
    for path in sorted((DEFAULT_OUTPUT / "runs").glob("*.json")):
        record = json.loads(path.read_text(encoding="utf-8"))
        runs.setdefault(record["variant"], []).append(record)
    return runs


def validation_mean(records: list[dict[str, Any]]) -> float:
    return mean(record["metrics"]["validation"]["switch_pr_auc"] for record in records)


def fitted_encoder() -> tuple[FeatureEncoder, dict[str, int]]:
    """Refit the training-split encoder exactly as training.hw3_experiments.load_data does."""

    background = load_background_rows(DEFAULT_BACKGROUND_DATA, DEFAULT_BACKGROUND_PROFILES, None)
    train_rows, _ = split_background_by_debate(background, SPLIT_SEED)
    encoder = FeatureEncoder.fit(train_rows)
    names = encoder.feature_names
    categories = [i for i, name in enumerate(names) if name.startswith("category=")]
    issues = [i for i, name in enumerate(names) if name.startswith("voter_issue=")]
    layout = {
        "input_dim": encoder.dimension,
        "belief_start": names.index("voter_issue_coverage"),
        "category_start": categories[0],
        "category_stop": categories[-1] + 1,
        "voter_issue_start": issues[0],
        "voter_issue_stop": issues[-1] + 1,
    }
    return encoder, layout


def export(variant: str, records: list[dict[str, Any]], encoder: FeatureEncoder, layout: dict[str, int]) -> str:
    best = max(records, key=lambda record: record["metrics"]["validation"]["switch_pr_auc"])
    state = torch.load(DEFAULT_OUTPUT / "models" / f"{variant}_seed{best['seed']}.pt", map_location="cpu", weights_only=True)
    config = TrainConfig()
    key = APP_KEYS[variant]
    artifact = {
        "kind": "hw3_global_attention" if key == "hw3_global_attention" else "siamese_belief",
        "variant": variant,
        "seed": best["seed"],
        "layout": layout,
        "model_config": {
            "hidden_units": config.hidden_units,
            "hidden_layers": config.hidden_layers,
            "activation": config.activation,
            "dropout": config.dropout,
        },
        "state_dict": state,
        "encoder": encoder.to_dict(),
        "classes": list(TARGET_CLASSES),
        "decision_threshold": best["decision_threshold"],
        "metrics": {**best["metrics"], "best_epoch": best["best_epoch"], "parameters": best["parameters"]},
    }
    filename = f"{key}.pt"
    torch.save(artifact, MODEL_DIR / filename)
    print(f"{variant}: seed {best['seed']} -> backend/model/{filename}")
    return filename


def main() -> None:
    runs = load_runs()
    missing = [variant for variant in LABELS if variant not in runs]
    if missing:
        raise SystemExit(f"Missing HW4 runs for: {', '.join(missing)}. Run python -m training.hw4_experiments first.")
    hw4 = max(HW4_VARIANTS, key=lambda variant: validation_mean(runs[variant]))
    in_app = ["hw2_mlp", "hw3_global_attention", hw4]
    primary = max(in_app, key=lambda variant: validation_mean(runs[variant]))

    encoder, layout = fitted_encoder()
    files = {"hw2_mlp": "transition_mlp.pt"}
    for variant in in_app[1:]:
        files[variant] = export(variant, runs[variant], encoder, layout)
    manifest = {
        "primary": APP_KEYS[primary],
        "selection_rule": SELECTION_RULE,
        "validation_pr_auc_means": {variant: round(validation_mean(runs[variant]), 4) for variant in LABELS},
        "models": [
            {"key": APP_KEYS[variant], "label": LABELS[variant], "variant": variant, "file": files[variant]}
            for variant in in_app
        ],
    }
    (MODEL_DIR / "models.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"HW4 representative: {hw4}; primary model: {primary}")


if __name__ == "__main__":
    main()
