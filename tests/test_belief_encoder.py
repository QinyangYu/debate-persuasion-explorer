from __future__ import annotations

import sys
import unittest
from pathlib import Path

import torch


PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from training.belief_encoder import (  # noqa: E402
    SiameseBeliefMLP,
    _hide,
    distinct_stances,
    masked_stance_accuracy,
    pretrain_encoder,
)
from training.issue_attention import ISSUE_COUNT  # noqa: E402


INPUT_DIM = 188
VOTER = slice(100, 148)


def _packed(voter: torch.Tensor, same: torch.Tensor, other: torch.Tensor) -> torch.Tensor:
    features = torch.randn(len(voter), INPUT_DIM)
    features[:, VOTER] = voter
    return torch.cat([features, same, other], dim=1)


def _stances(rows: int, answer_rate: float, seed: int) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    values = torch.where(torch.rand(rows, ISSUE_COUNT, generator=generator) < 0.5, 1.0, -1.0)
    return values * (torch.rand(rows, ISSUE_COUNT, generator=generator) < answer_rate)


def _model() -> SiameseBeliefMLP:
    torch.manual_seed(0)
    return SiameseBeliefMLP(INPUT_DIM, VOTER, hidden_units=128, hidden_layers=1, activation="tanh", dropout=0.3)


class SiameseBeliefMLPTests(unittest.TestCase):
    def test_parameter_count_adds_encoder_and_three_inputs(self) -> None:
        hw2 = 188 * 128 + 128 + 128 * 2 + 2
        encoder = 48 * 32 + 32 + 32 * 16 + 16
        self.assertEqual(sum(p.numel() for p in _model().parameters()), hw2 + encoder + 3 * 128)

    def test_forward_returns_two_logits_per_row(self) -> None:
        packed = _packed(_stances(5, 0.5, 1), _stances(5, 0.5, 2), _stances(5, 0.5, 3))
        self.assertEqual(tuple(_model()(packed).shape), (5, 2))

    def test_similarity_is_zero_when_a_person_answered_nothing(self) -> None:
        empty = torch.zeros(3, ISSUE_COUNT)
        full = _stances(3, 1.0, 4)
        learned = _model().learned_similarity(_packed(empty, full, full))
        self.assertTrue(torch.equal(learned, torch.zeros(3, 3)))
        learned = _model().learned_similarity(_packed(full, empty, full))
        self.assertTrue(torch.equal(learned[:, 0], torch.zeros(3)))
        self.assertFalse(torch.equal(learned[:, 1], torch.zeros(3)))

    def test_identical_debaters_give_zero_dissonance(self) -> None:
        debater = _stances(4, 0.8, 5)
        learned = _model().learned_similarity(_packed(_stances(4, 0.8, 6), debater, debater))
        self.assertTrue(torch.allclose(learned[:, 2], torch.zeros(4)))

    def test_dissonance_is_opposing_minus_same(self) -> None:
        learned = _model().learned_similarity(_packed(_stances(6, 0.7, 7), _stances(6, 0.7, 8), _stances(6, 0.7, 9)))
        self.assertTrue(torch.allclose(learned[:, 2], learned[:, 1] - learned[:, 0]))
        self.assertTrue(bool((learned[:, :2].abs() <= 1.0 + 1e-6).all()))


class PretrainingTests(unittest.TestCase):
    def test_hide_only_answered_issues_and_at_least_one_per_row(self) -> None:
        stances = _stances(200, 0.3, 10)
        stances[0] = 0.0
        hidden = _hide(stances, 0.3, torch.Generator().manual_seed(0))
        self.assertFalse(bool((hidden & (stances == 0)).any()))
        answered_rows = (stances != 0).any(dim=1)
        self.assertTrue(bool(hidden[answered_rows].any(dim=1).all()))
        self.assertFalse(bool(hidden[0].any()))

    def test_distinct_stances_drops_duplicates_and_sparse_rows(self) -> None:
        row = _stances(1, 1.0, 11)
        sparse = torch.zeros(1, ISSUE_COUNT)
        sparse[0, :3] = 1.0
        self.assertEqual(len(distinct_stances(torch.cat([row, row, sparse]))), 1)

    def test_pretraining_learns_correlated_stances(self) -> None:
        # One latent ideology drives every issue (with 10% noise): a stance can be
        # recovered from the others, while the per-issue majority is a coin flip.
        generator = torch.Generator().manual_seed(12)
        ideology = torch.where(torch.rand(3000, 1, generator=generator) < 0.5, 1.0, -1.0)
        loading = torch.where(torch.rand(1, ISSUE_COUNT, generator=generator) < 0.5, 1.0, -1.0)
        noise = torch.where(torch.rand(3000, ISSUE_COUNT, generator=generator) < 0.1, -1.0, 1.0)
        answered = torch.rand(3000, ISSUE_COUNT, generator=generator) < 0.6
        stances = distinct_stances(ideology * loading * noise * answered)
        train, held_out = stances[:2500], stances[2500:]

        torch.manual_seed(0)
        encoder = _model().encoder
        decoder, history = pretrain_encoder(encoder, train, torch.Generator().manual_seed(0), epochs=15)
        check = masked_stance_accuracy(encoder, decoder, held_out, train)
        self.assertLess(history[-1], history[0])
        self.assertGreater(check["encoder_accuracy"], 0.8)
        self.assertLess(check["majority_accuracy"], 0.65)


class FrozenVariantTests(unittest.TestCase):
    def test_frozen_encoder_is_pretrained_then_left_unchanged_by_training(self) -> None:
        from training.hw4_experiments import build
        from training.train import TrainConfig

        layout = {"input_dim": INPUT_DIM, "voter_issue_slice": VOTER}
        stances = {"train": distinct_stances(_stances(400, 0.7, 13)), "validation": distinct_stances(_stances(50, 0.7, 14))}
        torch.manual_seed(0)
        model = build("siamese_frozen", layout, TrainConfig(), 7400, stances)
        self.assertIn("pretraining", model.record_extras)
        self.assertEqual(model.record_extras["trainable_parameters"], 188 * 128 + 128 + 128 * 2 + 2 + 3 * 128)
        before = [parameter.clone() for parameter in model.encoder.parameters()]
        head = model.mlp.network[0].weight.clone()
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.01, weight_decay=0.01)
        packed = _packed(_stances(32, 0.7, 15), _stances(32, 0.7, 16), _stances(32, 0.7, 17))
        for _ in range(3):  # no zero_grad before the first step: stale pretraining gradients must not leak
            torch.nn.functional.cross_entropy(model(packed), torch.randint(0, 2, (32,))).backward()
            optimizer.step()
            optimizer.zero_grad()
        self.assertTrue(all(torch.equal(a, b) for a, b in zip(before, model.encoder.parameters())))
        self.assertFalse(torch.equal(head, model.mlp.network[0].weight))


if __name__ == "__main__":
    unittest.main()
