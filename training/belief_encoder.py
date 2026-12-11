"""HW4 model: a Siamese belief encoder with masked-stance pretraining.

HW2 measures how close a voter's 48 big-issue stances are to each debater's as
the mean agreement over the issues both people answered. Two people who share
few answered issues get a noisy score (or none), and correlated issues, such as
Abortion and Gay Marriage, are treated as unrelated.

This model passes every person's stance vector (+1 Pro, -1 Con, 0 unanswered)
through one shared encoder E: Linear(48, 32) -> Tanh -> Linear(32, 16), and
compares people in that learned belief space:

    s_same = cos(E(voter), E(debater the voter backed before the debate))
    s_opp  = cos(E(voter), E(opposing debater))
    learned relative dissonance = s_opp - s_same

The three numbers are appended to the 188 HW2 features. The HW2 classifier
head, loss, optimizer, and model selection are unchanged. A similarity is 0
when either person answered no issue, as for the HW2 belief features.

Pretraining (optional): before the classifier is trained, E learns how stances
co-vary by masked-stance reconstruction on the distinct stance vectors of the
training split (voters and debaters; no Switch labels are used). For each
person, 30% of the answered issues are hidden and predicted from the rest by a
linear decoder on top of E. The decoder is then discarded, and E and the
classifier are trained together, end to end.
"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from training.issue_attention import ISSUE_COUNT, _split
from training.model import TransitionMLP


ENCODER_HIDDEN = 32
EMBEDDING_DIM = 16
MIN_ANSWERED = 4  # stance vectors used for pretraining must answer at least this many issues


class BeliefEncoder(nn.Module):
    """Shared encoder: 48 stances -> 16-d belief embedding."""

    def __init__(self, issues: int = ISSUE_COUNT, hidden: int = ENCODER_HIDDEN, embedding: int = EMBEDDING_DIM) -> None:
        super().__init__()
        self.network = nn.Sequential(nn.Linear(issues, hidden), nn.Tanh(), nn.Linear(hidden, embedding))

    def forward(self, stances: torch.Tensor) -> torch.Tensor:
        return self.network(stances)


class SiameseBeliefMLP(nn.Module):
    """HW2 MLP plus three learned belief-similarity features from a shared encoder.

    Reads the packed input of training.issue_attention:
    [188 HW2 features, 48 backed-debater stances, 48 opposing-debater stances].
    """

    LEARNED_FEATURES = ("learned_similarity_same", "learned_similarity_opposing", "learned_relative_dissonance")

    def __init__(self, input_dim: int, voter_issue_slice: slice, **mlp_kwargs) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.voter_issue_slice = voter_issue_slice
        # The MLP is built first so that its initial weights match across the two Siamese variants.
        self.mlp = TransitionMLP(input_dim + len(self.LEARNED_FEATURES), **mlp_kwargs)
        self.encoder = BeliefEncoder()

    def learned_similarity(self, packed: torch.Tensor) -> torch.Tensor:
        """Return [s_same, s_opp, s_opp - s_same] for each row."""

        features, same, other = _split(packed, self.input_dim)
        voter = features[:, self.voter_issue_slice]
        voter_embedding = self.encoder(voter)
        voter_answered = (voter != 0).any(dim=1)
        similarities = []
        for debater in (same, other):
            valid = (voter_answered & (debater != 0).any(dim=1)).to(packed.dtype)
            similarities.append(F.cosine_similarity(voter_embedding, self.encoder(debater), dim=1) * valid)
        return torch.stack([similarities[0], similarities[1], similarities[1] - similarities[0]], dim=1)

    def forward(self, packed: torch.Tensor) -> torch.Tensor:
        features = packed[:, : self.input_dim]
        return self.mlp(torch.cat([features, self.learned_similarity(packed)], dim=1))


def distinct_stances(stances: torch.Tensor, min_answered: int = MIN_ANSWERED) -> torch.Tensor:
    """Distinct stance vectors that answer at least `min_answered` issues."""

    kept = stances[(stances != 0).sum(dim=1) >= min_answered]
    return torch.unique(kept, dim=0)


def _hide(stances: torch.Tensor, rate: float, generator: torch.Generator) -> torch.Tensor:
    """Choose about `rate` of each row's answered issues to hide (at least one per row)."""

    answered = stances != 0
    draws = torch.rand(stances.shape, generator=generator)
    hidden = (draws < rate) & answered
    missing = ~hidden.any(dim=1) & answered.any(dim=1)
    if missing.any():
        first = draws.masked_fill(~answered, 2.0).argmin(dim=1)
        rows = missing.nonzero(as_tuple=True)[0]
        hidden[rows, first[rows]] = True
    return hidden


def pretrain_encoder(
    encoder: BeliefEncoder,
    stances: torch.Tensor,
    generator: torch.Generator,
    epochs: int = 40,
    mask_rate: float = 0.30,
    learning_rate: float = 0.001,
    weight_decay: float = 0.01,
    batch_size: int = 256,
) -> tuple[nn.Linear, list[float]]:
    """Masked-stance reconstruction. Returns the decoder and the loss per epoch."""

    decoder = nn.Linear(encoder.network[-1].out_features, stances.shape[1])
    optimizer = torch.optim.AdamW(
        [*encoder.parameters(), *decoder.parameters()], lr=learning_rate, weight_decay=weight_decay
    )
    targets = (stances > 0).to(stances.dtype)
    history = []
    for _ in range(epochs):
        order = torch.randperm(len(stances), generator=generator)
        total, count = 0.0, 0
        for start in range(0, len(order), batch_size):
            index = order[start : start + batch_size]
            batch = stances[index]
            hidden = _hide(batch, mask_rate, generator)
            logits = decoder(encoder(batch.masked_fill(hidden, 0.0)))
            loss = F.binary_cross_entropy_with_logits(logits[hidden], targets[index][hidden])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item() * int(hidden.sum())
            count += int(hidden.sum())
        history.append(total / max(count, 1))
    # Drop the last batch's gradients so that no later optimizer can apply them (e.g. to a frozen encoder).
    encoder.zero_grad(set_to_none=True)
    return decoder, history


@torch.no_grad()
def masked_stance_accuracy(
    encoder: BeliefEncoder,
    decoder: nn.Linear,
    stances: torch.Tensor,
    reference: torch.Tensor,
    mask_rate: float = 0.30,
    seed: int = 0,
) -> dict[str, float]:
    """Accuracy of recovering hidden stances, against a per-issue majority rule.

    The majority rule predicts each hidden issue with the stance most people in
    `reference` (the pretraining set) took on that issue.
    """

    hidden = _hide(stances, mask_rate, torch.Generator().manual_seed(seed))
    truth = stances > 0
    predicted = decoder(encoder(stances.masked_fill(hidden, 0.0))) > 0
    majority = ((reference > 0).sum(dim=0) >= (reference < 0).sum(dim=0)).expand_as(stances)
    return {
        "hidden_stances": int(hidden.sum()),
        "encoder_accuracy": float((predicted == truth)[hidden].float().mean()),
        "majority_accuracy": float((majority == truth)[hidden].float().mean()),
    }
