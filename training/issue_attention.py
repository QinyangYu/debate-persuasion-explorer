"""HW3 design: an issue-attention belief-dissonance layer.

The HW2 model summarises how close a voter's big-issue stances are to each
debater's with five hand-made features (agreement and overlap with the debater
the voter initially backed, the same two with the opponent, and the relative
dissonance). Every one of the 48 issues counts equally.

This layer computes the same five quantities under a learned weighting over
issues that can depend on the debate's category:

    relevance  pi = softmax(b + W^T c)                         (48 weights)
    mask       m_s[i] = 1 if voter and debater s both answered issue i
    weights    alpha_s = pi * m_s / sum(pi * m_s)   (renormalised over shared issues)
    agreement  A_s = sum_i alpha_s[i] * voter[i] * debater_s[i]        (-1 .. 1)
    coverage   C_s = sum_i pi[i] * m_s[i]                                (0 .. 1)
    dissonance D   = A_opponent - A_same

With zero-initialised parameters pi is uniform (1/48), so A_s is the mean
agreement over shared issues, C_s the shared-issue fraction and D the HW2
relative dissonance: the HW2 model is the special case W = 0, b = 0.

Modes:
    uniform   pi fixed at 1/48 (reproduces the HW2 features; implementation check)
    global    pi = softmax(b): one learned issue weighting for all debates
    category  pi = softmax(b + W^T c): issue weighting conditioned on the category
"""

from __future__ import annotations

from typing import Literal

import torch
from torch import nn

from training.model import TransitionMLP


AttentionMode = Literal["uniform", "global", "category"]
ISSUE_COUNT = 48


class IssueAttentionDissonance(nn.Module):
    def __init__(self, context_dim: int, mode: AttentionMode = "category", issues: int = ISSUE_COUNT) -> None:
        super().__init__()
        self.issues = issues
        # Created with torch.zeros (not nn.Linear) so that adding the layer consumes no
        # random numbers: the MLP initialisation and every dropout mask stay identical
        # to the baseline run with the same seed.
        self.bias = nn.Parameter(torch.zeros(issues)) if mode in ("global", "category") else None
        self.context_weight = nn.Parameter(torch.zeros(context_dim, issues)) if mode == "category" else None

    def relevance(self, context: torch.Tensor) -> torch.Tensor:
        logits = torch.zeros(context.shape[0], self.issues, dtype=context.dtype, device=context.device)
        if self.bias is not None:
            logits = logits + self.bias
        if self.context_weight is not None:
            logits = logits + context @ self.context_weight
        return torch.softmax(logits, dim=1)

    def forward(
        self, voter: torch.Tensor, same: torch.Tensor, other: torch.Tensor, context: torch.Tensor
    ) -> torch.Tensor:
        """Return [A_same, C_same, A_opp, C_opp, D] for each row."""

        pi = self.relevance(context)
        outputs, agreements = [], []
        for debater in (same, other):
            mask = ((voter != 0) & (debater != 0)).to(voter.dtype)
            coverage = (pi * mask).sum(dim=1)
            weights = pi * mask / coverage.clamp_min(1e-12).unsqueeze(1)
            agreement = (weights * voter * debater).sum(dim=1)
            agreement = torch.where(coverage > 0, agreement, torch.zeros_like(agreement))
            agreements.append(agreement)
            outputs.extend([agreement, coverage])
        outputs.append(agreements[1] - agreements[0])
        return torch.stack(outputs, dim=1)


def _split(packed: torch.Tensor, input_dim: int):
    """Packed input = [188 HW2 features, 48 backed-debater stances, 48 opponent stances]."""

    return (
        packed[:, :input_dim],
        packed[:, input_dim : input_dim + ISSUE_COUNT],
        packed[:, input_dim + ISSUE_COUNT : input_dim + 2 * ISSUE_COUNT],
    )


class PackedBaselineMLP(nn.Module):
    """The unchanged HW2 MLP, reading only the 188 HW2 features."""

    def __init__(self, input_dim: int, **mlp_kwargs) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.mlp = TransitionMLP(input_dim, **mlp_kwargs)

    def forward(self, packed: torch.Tensor) -> torch.Tensor:
        return self.mlp(packed[:, : self.input_dim])


class PerIssueAgreementMLP(nn.Module):
    """Control: the HW2 MLP plus the 96 per-issue agreements as raw inputs, no attention.

    It sees exactly the per-issue information the attention layer aggregates
    (voter[i] * debater[i] for both debaters; 0 where either did not answer),
    but its first layer may weight every issue freely for every hidden unit.
    """

    def __init__(self, input_dim: int, voter_issue_slice: slice, **mlp_kwargs) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.voter_issue_slice = voter_issue_slice
        self.mlp = TransitionMLP(input_dim + 2 * ISSUE_COUNT, **mlp_kwargs)

    def forward(self, packed: torch.Tensor) -> torch.Tensor:
        features, same, other = _split(packed, self.input_dim)
        voter = features[:, self.voter_issue_slice]
        return self.mlp(torch.cat([features, voter * same, voter * other], dim=1))


class IssueAttentionMLP(nn.Module):
    """HW2 MLP whose five belief-similarity inputs come from the attention layer."""

    def __init__(
        self,
        input_dim: int,
        belief_start: int,
        category_slice: slice,
        voter_issue_slice: slice,
        mode: AttentionMode = "category",
        **mlp_kwargs,
    ) -> None:
        super().__init__()
        self.input_dim = input_dim
        # Columns belief_start + 1 .. belief_start + 5 hold the five hand-made
        # features; belief_start itself (voter issue coverage) is kept.
        self.replace_start = belief_start + 1
        self.replace_end = belief_start + 6
        self.category_slice = category_slice
        self.voter_issue_slice = voter_issue_slice
        # The MLP is built first so that its initial weights match the baseline's.
        self.mlp = TransitionMLP(input_dim, **mlp_kwargs)
        self.attention = IssueAttentionDissonance(category_slice.stop - category_slice.start, mode=mode)

    def relevance(self, packed: torch.Tensor) -> torch.Tensor:
        return self.attention.relevance(packed[:, self.category_slice])

    def forward(self, packed: torch.Tensor) -> torch.Tensor:
        features, same, other = _split(packed, self.input_dim)
        learned = self.attention(
            features[:, self.voter_issue_slice], same, other, features[:, self.category_slice]
        )
        features = torch.cat(
            [features[:, : self.replace_start], learned, features[:, self.replace_end :]], dim=1
        )
        return self.mlp(features)
