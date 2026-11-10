from __future__ import annotations

import random
import sys
import unittest
from pathlib import Path

import torch


PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from training.features import (  # noqa: E402
    BIG_ISSUES,
    belief_summary,
    issue_vector,
    side_debater_profiles,
)
from training.issue_attention import IssueAttentionDissonance, IssueAttentionMLP  # noqa: E402
from training.model import TransitionMLP  # noqa: E402


def _random_profile(rng: random.Random, answer_rate: float) -> dict:
    return {
        "big_issues": {
            issue: rng.choice(["Pro", "Con", "Und", "N/O"])
            for issue in BIG_ISSUES
            if rng.random() < answer_rate
        }
    }


def _rows(count: int = 200) -> list[dict]:
    rng = random.Random(0)
    return [
        {
            "before": rng.choice(["PRO", "CON"]),
            "profile": _random_profile(rng, rng.choice([0.0, 0.2, 0.9])),
            "pro_debater_profile": _random_profile(rng, rng.choice([0.0, 0.5, 1.0])),
            "con_debater_profile": _random_profile(rng, rng.choice([0.0, 0.5, 1.0])),
        }
        for _ in range(count)
    ]


def _tensors(rows: list[dict]):
    voter = torch.tensor([issue_vector(row["profile"]) for row in rows])
    same, other = zip(*(side_debater_profiles(row) for row in rows))
    return (
        voter,
        torch.tensor([issue_vector(profile) for profile in same]),
        torch.tensor([issue_vector(profile) for profile in other]),
    )


class IssueAttentionTests(unittest.TestCase):
    def test_uniform_layer_reproduces_hand_made_belief_features(self) -> None:
        rows = _rows()
        voter, same, other = _tensors(rows)
        layer = IssueAttentionDissonance(context_dim=3, mode="uniform")
        learned = layer(voter, same, other, torch.zeros(len(rows), 3))
        expected = torch.tensor([belief_summary(row)[1:] for row in rows])
        self.assertTrue(torch.allclose(learned, expected, atol=1e-6))

    def test_zero_initialised_category_layer_starts_uniform_and_receives_gradient(self) -> None:
        rows = _rows()
        voter, same, other = _tensors(rows)
        picks = torch.randint(0, 3, (len(rows),), generator=torch.Generator().manual_seed(0))
        context = torch.eye(3)[picks]
        layer = IssueAttentionDissonance(context_dim=3, mode="category")
        uniform = IssueAttentionDissonance(context_dim=3, mode="uniform")
        learned = layer(voter, same, other, context)
        self.assertTrue(torch.allclose(learned, uniform(voter, same, other, context), atol=1e-6))
        learned[:, 4].sum().backward()
        self.assertGreater(float(layer.bias.grad.abs().sum()), 0.0)
        self.assertGreater(float(layer.context_weight.grad.abs().sum()), 0.0)

    def test_no_shared_issues_gives_zero_agreement_and_coverage(self) -> None:
        voter = torch.zeros(1, 48)
        debater = torch.ones(1, 48)
        layer = IssueAttentionDissonance(context_dim=1, mode="global")
        output = layer(voter, debater, debater, torch.zeros(1, 1))
        self.assertTrue(torch.equal(output, torch.zeros(1, 5)))

    def test_agreement_is_renormalised_over_shared_issues(self) -> None:
        voter = torch.zeros(1, 48)
        voter[0, :4] = 1.0  # the voter answered 4 issues
        debater = torch.ones(1, 48)  # and agrees with the debater on all of them
        output = IssueAttentionDissonance(1, mode="uniform")(voter, debater, debater, torch.zeros(1, 1))
        self.assertAlmostEqual(float(output[0, 0]), 1.0, places=6)  # agreement, not 4/48
        self.assertAlmostEqual(float(output[0, 1]), 4 / 48, places=6)  # coverage

    def test_adding_the_layer_keeps_the_baseline_initialisation(self) -> None:
        torch.manual_seed(1)
        baseline = TransitionMLP(20, hidden_units=8, hidden_layers=1)
        torch.manual_seed(1)
        model = IssueAttentionMLP(20, 0, slice(0, 1), slice(0, 1), hidden_units=8, hidden_layers=1)
        for expected, actual in zip(baseline.state_dict().values(), model.mlp.state_dict().values()):
            self.assertTrue(torch.equal(expected, actual))
        # The layer consumed no random numbers, so later dropout masks match too.
        torch.manual_seed(1)
        TransitionMLP(20, hidden_units=8, hidden_layers=1)
        after_baseline = torch.rand(3)
        torch.manual_seed(1)
        IssueAttentionMLP(20, 0, slice(0, 1), slice(0, 1), hidden_units=8, hidden_layers=1)
        self.assertTrue(torch.equal(after_baseline, torch.rand(3)))


if __name__ == "__main__":
    unittest.main()
