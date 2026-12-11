from __future__ import annotations

import copy
import json
import sys
import unittest
from pathlib import Path


PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from backend.upload import NOT_RECORDED, UploadError, normalize_debate  # noqa: E402


SAMPLE = json.loads((PROJECT / "frontend" / "public" / "data" / "sample_upload.json").read_text(encoding="utf-8"))


def _problems(payload) -> list[str]:
    with unittest.TestCase().assertRaises(UploadError) as raised:
        normalize_debate(payload)
    return raised.exception.problems


class UploadValidationTests(unittest.TestCase):
    def test_sample_file_is_valid(self) -> None:
        debate, _ = normalize_debate(SAMPLE)
        self.assertTrue(debate["id"].startswith("upload-"))
        self.assertEqual(debate["summary"]["total_votes"], len(SAMPLE["voters"]))
        self.assertEqual({p["position"] for p in debate["participants"]}, {"PRO", "CON"})
        self.assertTrue(all(voter["predictable"] for voter in debate["voters"]))

    def test_same_file_gets_same_id(self) -> None:
        self.assertEqual(normalize_debate(SAMPLE)[0]["id"], normalize_debate(copy.deepcopy(SAMPLE))[0]["id"])

    def test_minimal_debate_without_after_or_profiles(self) -> None:
        debate, warnings = normalize_debate({
            "title": "Cats are better than dogs",
            "category": "Society",
            "participants": [{"username": "a", "position": "pro"}, {"username": "b", "position": "CON"}],
            "rounds": [{"arguments": [{"side": "PRO", "text": "Cats are calm."}]}],
            "voters": [{"username": "v", "before": "CON"}],
        })
        voter = debate["voters"][0]
        self.assertEqual(voter["after"], NOT_RECORDED)
        self.assertTrue(voter["predictable"])
        self.assertFalse(voter["is_valid_transition"])
        self.assertFalse(voter["switched"])
        self.assertEqual(debate["summary"]["valid_transitions"], 0)
        self.assertTrue(any("no profile" in warning for warning in warnings))
        self.assertTrue(any("cannot be checked" in warning for warning in warnings))

    def test_every_problem_is_listed(self) -> None:
        problems = _problems({"participants": [{"username": "a", "position": "PRO"}], "rounds": [], "voters": []})
        text = " ".join(problems)
        for expected in ("`title`", "`category`", "one PRO and one CON", "`rounds`", "`voters`"):
            self.assertIn(expected, text)

    def test_bad_voter_values_are_rejected(self) -> None:
        payload = copy.deepcopy(SAMPLE)
        payload["voters"] = [
            {"username": "x", "before": "TIE"},
            {"username": "y", "before": "PRO", "after": "MAYBE"},
            {"username": "z", "before": "PRO"},
            {"username": "z", "before": "CON"},
        ]
        text = " ".join(_problems(payload))
        self.assertIn("`voters[0].before` must be PRO or CON", text)
        self.assertIn("`voters[1].after` must be PRO, CON, or TIE", text)
        self.assertIn("`z` appears more than once", text)

    def test_bad_issue_stance_is_rejected_and_unknown_issue_warned(self) -> None:
        payload = copy.deepcopy(SAMPLE)
        name = next(iter(payload["profiles"]))
        payload["profiles"][name]["big_issues"] = {"Abortion": "Yes"}
        self.assertIn("must be Pro, Con, Und, N/O, or N/S", " ".join(_problems(payload)))
        payload["profiles"][name]["big_issues"] = {"Space Travel": "Pro"}
        _, warnings = normalize_debate(payload)
        self.assertTrue(any("Space Travel" in warning for warning in warnings))

    def test_non_object_and_unknown_category(self) -> None:
        self.assertIn("one JSON object", _problems([SAMPLE])[0])
        payload = dict(SAMPLE, category="Cooking")
        _, warnings = normalize_debate(payload, known_categories=["Politics", "Other"])
        self.assertTrue(any("`Cooking`" in warning for warning in warnings))


class UploadPredictionTests(unittest.TestCase):
    def test_uploaded_debate_can_be_predicted(self) -> None:
        from backend.model_service import ModelService

        service = ModelService()
        if not service.ready:
            self.skipTest("No trained model artifact")
        payload = copy.deepcopy(SAMPLE)
        payload["voters"].append({"username": "newcomer", "before": "PRO"})
        debate, _ = normalize_debate(payload, service.known_categories())
        service.add_upload(debate)
        result = service.predict(debate["id"], "newcomer")
        self.assertIsNone(result["observed_switched"])
        self.assertEqual(sum(model["primary"] for model in result["models"]), 1)
        for model in result["models"]:
            self.assertGreaterEqual(model["switch_probability"], 0.0)
            self.assertLessEqual(model["switch_probability"], 1.0)
            self.assertIsNone(model["matches_observed"])
        checked = service.predict(debate["id"], SAMPLE["voters"][0]["username"])
        self.assertIsNotNone(checked["observed_switched"])
        with self.assertRaises(KeyError):
            service.predict("upload-000000000000", "newcomer")


if __name__ == "__main__":
    unittest.main()
