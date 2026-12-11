from __future__ import annotations

import json
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from threading import RLock
from typing import Any

import torch
from torch import nn

from training.belief_encoder import SiameseBeliefMLP
from training.features import (
    FeatureEncoder,
    belief_summary,
    build_inference_row,
    issue_vector,
    load_test_embeddings,
    side_debater_profiles,
)
from training.issue_attention import IssueAttentionMLP
from training.model import TransitionMLP


PROJECT = Path(__file__).resolve().parents[1]
MODEL_DIR = PROJECT / "backend" / "model"
DEFAULT_MODEL_PATH = MODEL_DIR / "transition_mlp.pt"
MODEL_MANIFEST = MODEL_DIR / "models.json"
COMPARISON_PATH = PROJECT / "outputs" / "hw4" / "summary.json"
DEBATE_DATA_DIR = PROJECT / "frontend" / "public" / "data" / "debates"
TEST_EMBEDDINGS = MODEL_DIR / "test_embeddings.json"
MAX_UPLOADS = 50
HW2_KEY = "hw2_mlp"


@dataclass
class LoadedModel:
    key: str
    label: str
    model: nn.Module
    encoder: FeatureEncoder
    classes: list[str]
    threshold: float
    metrics: dict[str, Any]
    packed: bool

    @property
    def parameters(self) -> int:
        return sum(parameter.numel() for parameter in self.model.parameters())


def _build(artifact: dict[str, Any]) -> tuple[nn.Module, bool]:
    """Rebuild a saved network. HW2 artifacts have no `kind`; HW3/HW4 ones read the packed input."""

    kind = artifact.get("kind", "mlp")
    config = artifact["model_config"]
    if kind == "mlp":
        return TransitionMLP(**config), False
    layout = artifact["layout"]
    voter = slice(layout["voter_issue_start"], layout["voter_issue_stop"])
    if kind == "hw3_global_attention":
        categories = slice(layout["category_start"], layout["category_stop"])
        model = IssueAttentionMLP(layout["input_dim"], layout["belief_start"], categories, voter, mode="global", **config)
    elif kind == "siamese_belief":
        model = SiameseBeliefMLP(layout["input_dim"], voter, **config)
    else:
        raise ValueError(f"Unknown model kind: {kind}")
    return model, True


class ModelService:
    """Loads the HW2, HW3, and HW4 models and runs them side by side.

    backend/model/models.json lists the models and names the primary one (chosen by
    mean validation Switch PR-AUC). Without it, only the HW2 MLP is served.
    """

    def __init__(self, model_path: Path = DEFAULT_MODEL_PATH) -> None:
        self.model_path = model_path
        self._lock = RLock()
        self._models: list[LoadedModel] = []
        self._primary = HW2_KEY
        self._selection_rule = ""
        self._embeddings: dict[str, dict[str, list[float]]] = {}
        self._uploads: OrderedDict[str, dict[str, Any]] = OrderedDict()
        self.reload()

    @property
    def ready(self) -> bool:
        return any(entry.key == HW2_KEY for entry in self._models)

    def _hw2(self) -> LoadedModel | None:
        return next((entry for entry in self._models if entry.key == HW2_KEY), None)

    def _load(self, key: str, label: str, path: Path) -> LoadedModel | None:
        if not path.exists():
            return None
        artifact = torch.load(path, map_location="cpu", weights_only=True)
        model, packed = _build(artifact)
        model.load_state_dict(artifact["state_dict"])
        model.eval()
        return LoadedModel(
            key=key,
            label=label,
            model=model,
            encoder=FeatureEncoder.from_dict(artifact["encoder"]),
            classes=list(artifact["classes"]),
            threshold=float(artifact.get("decision_threshold", 0.5)),
            metrics=artifact.get("metrics") or {},
            packed=packed,
        )

    def reload(self) -> None:
        with self._lock:
            manifest = json.loads(MODEL_MANIFEST.read_text(encoding="utf-8")) if MODEL_MANIFEST.exists() else {}
            specs = manifest.get("models") or [{"key": HW2_KEY, "label": "HW2 MLP", "file": self.model_path.name}]
            models = []
            for spec in specs:
                # The HW2 file is the one the training lab retrains and promotes.
                path = self.model_path if spec["key"] == HW2_KEY else MODEL_DIR / spec["file"]
                loaded = self._load(spec["key"], spec["label"], path)
                if loaded is not None:
                    models.append(loaded)
            self._models = models
            keys = {entry.key for entry in models}
            self._primary = manifest.get("primary") if manifest.get("primary") in keys else HW2_KEY
            self._selection_rule = manifest.get("selection_rule", "")
            hw2 = self._hw2()
            self._embeddings = (
                load_test_embeddings(TEST_EMBEDDINGS) if hw2 and hw2.encoder.embedding_dimensions else {}
            )

    def known_categories(self) -> list[str]:
        hw2 = self._hw2()
        return list(hw2.encoder.categories) if hw2 else []

    def add_upload(self, debate: dict[str, Any]) -> None:
        with self._lock:
            self._uploads[debate["id"]] = debate
            self._uploads.move_to_end(debate["id"])
            while len(self._uploads) > MAX_UPLOADS:
                self._uploads.popitem(last=False)

    def info(self) -> dict[str, Any]:
        with self._lock:
            hw2 = self._hw2()
            if hw2 is None:
                return {"ready": False, "message": "Train the model before requesting predictions."}
            comparison = (
                json.loads(COMPARISON_PATH.read_text(encoding="utf-8")) if COMPARISON_PATH.exists() else None
            )
            return {
                # The training lab reads these four fields: it retrains the HW2 MLP.
                "ready": True,
                "classes": hw2.classes,
                "metrics": hw2.metrics,
                "decision_threshold": hw2.threshold,
                "model_path": str(self.model_path),
                "primary": self._primary,
                "selection_rule": self._selection_rule,
                "models": [
                    {
                        "key": entry.key,
                        "label": entry.label,
                        "primary": entry.key == self._primary,
                        "parameters": entry.parameters,
                        "decision_threshold": entry.threshold,
                    }
                    for entry in self._models
                ],
                "comparison": comparison,
            }

    def _debate(self, debate_id: str) -> dict[str, Any]:
        if debate_id in self._uploads:
            return self._uploads[debate_id]
        if debate_id.startswith("upload-"):
            raise KeyError("This uploaded debate is no longer on the server. Upload the file again.")
        debate_path = DEBATE_DATA_DIR / f"{debate_id}.json"
        if not debate_path.exists():
            raise KeyError("Unknown debate ID")
        return json.loads(debate_path.read_text(encoding="utf-8"))

    @torch.no_grad()
    def predict(self, debate_id: str, username: str) -> dict[str, Any]:
        with self._lock:
            if not self.ready:
                raise RuntimeError("The trained model is not available.")
            debate = self._debate(debate_id)
            voter = next(
                (item for item in debate.get("voters") or [] if item.get("username") == username),
                None,
            )
            if voter is None:
                raise KeyError("Voter not found in the selected debate")
            if not voter.get("predictable", voter.get("is_valid_transition")):
                raise ValueError(
                    "The model covers only voters with a PRO or CON stance both before and after the debate."
                )
            profile = (debate.get("profiles") or {}).get(username) or {}
            row = build_inference_row(debate, voter, profile, self._embeddings.get(debate_id))
            same, other = side_debater_profiles(row)
            debater_stances = [*issue_vector(same), *issue_vector(other)]
            observed = bool(voter.get("is_valid_transition"))

            results, learned = [], None
            for entry in self._models:
                features = entry.encoder.transform(row)
                inputs = torch.tensor([features + debater_stances if entry.packed else features], dtype=torch.float32)
                probabilities = torch.softmax(entry.model(inputs), dim=1)[0].tolist()
                switched = probabilities[1] >= entry.threshold
                after = ("CON" if voter["before"] == "PRO" else "PRO") if switched else voter["before"]
                results.append({
                    "key": entry.key,
                    "label": entry.label,
                    "primary": entry.key == self._primary,
                    "switch_probability": probabilities[1],
                    "decision_threshold": entry.threshold,
                    "predicted_class": entry.classes[int(switched)],
                    "predicted_switched": switched,
                    "predicted_transition": f'{voter["before"]} -> {after}',
                    "probabilities": dict(zip(entry.classes, probabilities, strict=True)),
                    "matches_observed": (switched == bool(voter.get("switched"))) if observed else None,
                })
                if isinstance(entry.model, SiameseBeliefMLP):
                    same_score, opposing_score, dissonance = entry.model.learned_similarity(inputs)[0].tolist()
                    learned = {
                        "similarity_same": same_score,
                        "similarity_opposing": opposing_score,
                        "learned_relative_dissonance": dissonance,
                    }

            primary = next(result for result in results if result["primary"])
            return {
                "debate_id": debate_id,
                "username": username,
                "before": voter["before"],
                "observed_transition": voter.get("transition") if observed else None,
                "observed_switched": voter.get("switched") if observed else None,
                "predicted_class": primary["predicted_class"],
                "predicted_transition": primary["predicted_transition"],
                "predicted_switched": primary["predicted_switched"],
                "switch_probability": primary["switch_probability"],
                "decision_threshold": primary["decision_threshold"],
                "probabilities": primary["probabilities"],
                "primary_model": primary["label"],
                "models": results,
                "learned_beliefs": learned,
                "input_summary": {
                    "category": debate.get("category"),
                    "rounds": debate.get("round_count"),
                    "pro_argument_words": len(row.get("pro_tokens") or []),
                    "con_argument_words": len(row.get("con_tokens") or []),
                    "political_ideology": profile.get("political_ideology"),
                    "religious_ideology": profile.get("religious_ideology"),
                    "debates_as_participant": profile.get("number_of_all_debates"),
                    "votes_cast": profile.get("number_of_voted_debates"),
                    "elo_ranking": profile.get("elo_ranking"),
                    "profile_available": bool(profile),
                    "beliefs": self._belief_inputs(debate, voter, row),
                    "text_embeddings": bool(row.get("pro_embedding")) and bool(self._embeddings),
                },
            }

    @staticmethod
    def _belief_inputs(debate: dict[str, Any], voter: dict[str, Any], row: dict[str, Any]) -> dict[str, Any]:
        """Human-readable view of the belief features for the voter-detail panel."""

        coverage, same_agreement, same_overlap, other_agreement, other_overlap, dissonance = belief_summary(row)
        names = {
            str(participant.get("position") or "").upper()[:3]: participant.get("username")
            for participant in debate.get("participants") or []
        }
        before = voter["before"]
        opposite = "CON" if before == "PRO" else "PRO"
        same_profile = row.get(f"{before.lower()}_debater_profile") or {}
        other_profile = row.get(f"{opposite.lower()}_debater_profile") or {}
        return {
            "voter_issues_answered": round(coverage * 48),
            "same_side_debater": names.get(before),
            "same_side_debater_elo": same_profile.get("elo_ranking"),
            "same_side_agreement": same_agreement if same_overlap else None,
            "same_side_shared_issues": round(same_overlap * 48),
            "other_side_debater": names.get(opposite),
            "other_side_debater_elo": other_profile.get("elo_ranking"),
            "other_side_agreement": other_agreement if other_overlap else None,
            "other_side_shared_issues": round(other_overlap * 48),
            "relative_dissonance": dissonance if same_overlap and other_overlap else None,
        }
