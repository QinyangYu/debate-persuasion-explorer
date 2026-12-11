"""HW4 experiments: the HW2 and HW3 baselines vs. the Siamese belief encoder.

Every run uses the HW3 protocol (training.hw3_experiments.run): the HW2 data,
the fixed debate-level split (split seed 7400), the HW2 hyperparameters and
training budget (60 epochs, AdamW, class-weighted cross-entropy, best epoch by
validation Switch PR-AUC, threshold tuned on showcase-like validation
debates). Only the model differs. The run seed changes only the weight
initialization, dropout masks, batch order, and pretraining masks.

Variants:
    hw2_mlp               HW2 baseline (unchanged MLP)
    hw3_global_attention  HW3's best variant (one learned issue weighting)
    siamese               HW2 MLP + learned belief similarity, encoder trained from scratch
    siamese_pretrained    the same, with the encoder first pretrained by masked-stance reconstruction
    siamese_frozen        pretrained as above, then frozen: the Switch labels train only the classifier
                          (added after siamese / siamese_pretrained overfit: their encoder, updated
                          by the labels, could tell individual debaters apart and memorize them)

    python -m training.hw4_experiments                                  # 4 variants, 5 seeds
    python -m training.hw4_experiments --variants siamese_pretrained --seeds 7400

Writes one JSON per run to outputs/hw4/runs/ (weights to outputs/hw4/models/).
"""

from __future__ import annotations

import argparse
from functools import partial
from pathlib import Path
from typing import Any

import torch
from torch import nn

from training.belief_encoder import (
    SiameseBeliefMLP,
    distinct_stances,
    masked_stance_accuracy,
    pretrain_encoder,
)
from training.hw3_experiments import load_data, run
from training.issue_attention import ISSUE_COUNT, IssueAttentionMLP, PackedBaselineMLP
from training.train import PROJECT, TrainConfig


DEFAULT_OUTPUT = PROJECT / "outputs" / "hw4"
VARIANTS = ["hw2_mlp", "hw3_global_attention", "siamese", "siamese_pretrained", "siamese_frozen"]


def stance_rows(packed: torch.Tensor, layout: dict[str, Any]) -> torch.Tensor:
    """All stance vectors in a packed split: voters, backed debaters, and opposing debaters."""

    start = layout["input_dim"]
    return torch.cat([
        packed[:, layout["voter_issue_slice"]],
        packed[:, start : start + ISSUE_COUNT],
        packed[:, start + ISSUE_COUNT : start + 2 * ISSUE_COUNT],
    ])


def pretraining_sets(data: dict[str, Any]) -> dict[str, torch.Tensor]:
    """Training-split stance vectors for pretraining; unseen validation vectors for checking it."""

    train = distinct_stances(stance_rows(data["train"].tensors[0], data["layout"]))
    seen = {tuple(row) for row in train.tolist()}
    validation = distinct_stances(stance_rows(data["validation"].tensors[0], data["layout"]))
    unseen = [row for row in validation.tolist() if tuple(row) not in seen]
    return {"train": train, "validation": torch.tensor(unseen, dtype=train.dtype)}


def build(
    variant: str, layout: dict[str, Any], config: TrainConfig, seed: int, stances: dict[str, torch.Tensor]
) -> nn.Module:
    mlp = {
        "hidden_units": config.hidden_units,
        "hidden_layers": config.hidden_layers,
        "activation": config.activation,
        "dropout": config.dropout,
    }
    if variant == "hw2_mlp":
        return PackedBaselineMLP(layout["input_dim"], **mlp)
    if variant == "hw3_global_attention":
        return IssueAttentionMLP(
            layout["input_dim"], layout["belief_start"], layout["category_slice"], layout["voter_issue_slice"],
            mode="global", **mlp,
        )
    model = SiameseBeliefMLP(layout["input_dim"], layout["voter_issue_slice"], **mlp)
    if variant in ("siamese_pretrained", "siamese_frozen"):
        # A separate generator leaves the global random stream untouched, so both
        # Siamese variants see the same initial weights, dropout masks, and batches.
        decoder, history = pretrain_encoder(model.encoder, stances["train"], torch.Generator().manual_seed(seed))
        model.record_extras = {
            "pretraining": {
                "stance_vectors": len(stances["train"]),
                "loss_by_epoch": history,
                "unseen_validation_vectors": len(stances["validation"]),
                "unseen_validation_check": masked_stance_accuracy(
                    model.encoder, decoder, stances["validation"], stances["train"]
                ),
            }
        }
        if variant == "siamese_frozen":
            # Frozen parameters get no gradient, so AdamW (and its weight decay) leaves them unchanged.
            model.encoder.requires_grad_(False)
        model.record_extras["trainable_parameters"] = sum(
            parameter.numel() for parameter in model.parameters() if parameter.requires_grad
        )
    return model


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the HW4 Siamese belief-encoder experiments.")
    parser.add_argument("--variants", nargs="+", choices=VARIANTS, default=VARIANTS)
    parser.add_argument("--seeds", nargs="+", type=int, default=[7400, 7401, 7402, 7403, 7404])
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    config = TrainConfig()
    data = load_data()
    builder = partial(build, stances=pretraining_sets(data))
    for variant in args.variants:
        for seed in args.seeds:
            record = run(variant, seed, data, config, args.output_dir, build=builder)
            print(
                f"{variant:21s} seed {seed}  best epoch {record['best_epoch']:2d}  "
                f"val PR-AUC {record['metrics']['validation']['switch_pr_auc']:.4f}  "
                f"test PR-AUC {record['metrics']['test']['switch_pr_auc']:.4f}",
                flush=True,
            )


if __name__ == "__main__":
    main()
