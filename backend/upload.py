"""Validate an uploaded debate and convert it to the viewer's debate format.

Required: title, category, one PRO and one CON participant, at least one round
with argument text, and at least one voter with a username and a PRO or CON
`before` stance. Everything else is optional:

- `after` (PRO, CON, or TIE): when it is missing, the app predicts but cannot
  check the prediction.
- `profiles` (username -> Debate.org profile): a missing profile, or a missing
  big issue, counts as unanswered, as in the training data.

See frontend/public/data/sample_upload.json for a complete example.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from typing import Any

from training.features import BIG_ISSUES


SIDES = ("PRO", "CON")
AFTER_VALUES = ("PRO", "CON", "TIE")
ISSUE_VALUES = ("Pro", "Con", "Und", "N/O", "N/S")
MAX_VOTERS = 2000
MAX_ROUNDS = 20
MAX_TEXT_CHARACTERS = 500_000
NOT_RECORDED = "Not recorded"


class UploadError(ValueError):
    def __init__(self, problems: list[str]) -> None:
        super().__init__("; ".join(problems))
        self.problems = problems


def _text(value: Any) -> str:
    return value.strip() if isinstance(value, str) else ""


def _side(value: Any) -> str:
    return _text(value).upper()


def normalize_debate(payload: Any, known_categories: list[str] | None = None) -> tuple[dict[str, Any], list[str]]:
    """Return (debate in the viewer format, warnings). Raise UploadError listing every problem."""

    if not isinstance(payload, dict):
        raise UploadError(["The file must contain one JSON object (a single debate)."])
    problems: list[str] = []
    warnings: list[str] = []

    title = _text(payload.get("title"))
    category = _text(payload.get("category"))
    if not title:
        problems.append("`title` is required.")
    if not category:
        problems.append("`category` is required.")

    participants = payload.get("participants")
    if not isinstance(participants, list):
        problems.append("`participants` must be a list with one PRO and one CON debater.")
        participants = []
    debaters: dict[str, str] = {}
    for index, item in enumerate(participants):
        position = _side(item.get("position")) if isinstance(item, dict) else ""
        username = _text(item.get("username")) if isinstance(item, dict) else ""
        if position not in SIDES or not username:
            problems.append(f"`participants[{index}]` needs a `username` and a `position` of PRO or CON.")
        elif position in debaters:
            problems.append(f"There is more than one {position} participant.")
        else:
            debaters[position] = username
    if participants and set(debaters) != set(SIDES) and not any("participants[" in p for p in problems):
        problems.append("`participants` must contain exactly one PRO and one CON debater.")

    rounds = payload.get("rounds")
    if not isinstance(rounds, list) or not rounds:
        problems.append("`rounds` must be a non-empty list.")
        rounds = []
    if len(rounds) > MAX_ROUNDS:
        problems.append(f"At most {MAX_ROUNDS} rounds are supported.")
    clean_rounds, characters = [], 0
    for index, item in enumerate(rounds[:MAX_ROUNDS]):
        arguments = item.get("arguments") if isinstance(item, dict) else None
        if not isinstance(arguments, list):
            problems.append(f"`rounds[{index}].arguments` must be a list.")
            continue
        clean = []
        for position, argument in enumerate(arguments):
            side = _side(argument.get("side")) if isinstance(argument, dict) else ""
            text = _text(argument.get("text")) if isinstance(argument, dict) else ""
            if side not in SIDES:
                problems.append(f"`rounds[{index}].arguments[{position}].side` must be PRO or CON.")
                continue
            characters += len(text)
            clean.append({"side": side, "text": text})
        clean_rounds.append({"round": index + 1, "arguments": clean})
    if clean_rounds and not any(argument["text"] for item in clean_rounds for argument in item["arguments"]):
        problems.append("The rounds contain no argument text.")
    if characters > MAX_TEXT_CHARACTERS:
        problems.append(f"The argument text is longer than {MAX_TEXT_CHARACTERS:,} characters.")

    voters = payload.get("voters")
    if not isinstance(voters, list) or not voters:
        problems.append("`voters` must be a non-empty list.")
        voters = []
    if len(voters) > MAX_VOTERS:
        problems.append(f"At most {MAX_VOTERS:,} voters are supported.")
    clean_voters, seen = [], set()
    for index, item in enumerate(voters[:MAX_VOTERS]):
        username = _text(item.get("username")) if isinstance(item, dict) else ""
        before = _side(item.get("before")) if isinstance(item, dict) else ""
        after = _side(item.get("after")) if isinstance(item, dict) and item.get("after") is not None else ""
        if not username:
            problems.append(f"`voters[{index}].username` is required.")
            continue
        if username in seen:
            problems.append(f"Voter `{username}` appears more than once.")
            continue
        seen.add(username)
        if before not in SIDES:
            problems.append(f"`voters[{index}].before` must be PRO or CON (voter `{username}`).")
            continue
        if after and after not in AFTER_VALUES:
            problems.append(f"`voters[{index}].after` must be PRO, CON, or TIE when given (voter `{username}`).")
            continue
        strict = after in SIDES
        clean_voters.append({
            "username": username,
            "vote_time": "Uploaded",
            "before": before,
            "after": after or NOT_RECORDED,
            "transition": f"{before} -> {after}" if after else f"{before} -> ?",
            "is_valid_transition": strict,
            "switched": strict and after != before,
            "predictable": True,
        })

    profiles = payload.get("profiles") or {}
    if not isinstance(profiles, dict):
        problems.append("`profiles` must be an object that maps usernames to profiles.")
        profiles = {}
    clean_profiles: dict[str, dict[str, Any]] = {}
    unknown_issues: set[str] = set()
    for username, profile in profiles.items():
        if not isinstance(profile, dict):
            problems.append(f"`profiles.{username}` must be an object.")
            continue
        issues = profile.get("big_issues") or {}
        if not isinstance(issues, dict):
            problems.append(f"`profiles.{username}.big_issues` must map issue names to Pro, Con, Und, N/O, or N/S.")
            continue
        for issue, stance in issues.items():
            if issue not in BIG_ISSUES:
                unknown_issues.add(issue)
            elif stance not in ISSUE_VALUES:
                problems.append(f"`profiles.{username}.big_issues.{issue}` must be Pro, Con, Und, N/O, or N/S.")
        clean_profiles[str(username)] = profile

    if problems:
        raise UploadError(problems)

    if known_categories and category not in known_categories:
        warnings.append(f"Category `{category}` was not seen in training; the models treat it as `Other`.")
    if unknown_issues:
        warnings.append(f"Ignored unknown big issues: {', '.join(sorted(unknown_issues))}.")
    without_profile = [voter["username"] for voter in clean_voters if voter["username"] not in clean_profiles]
    if without_profile:
        warnings.append(
            f"{len(without_profile)} voter(s) have no profile; their beliefs count as unanswered, "
            "so their predictions rely on the debate alone."
        )
    for position, username in debaters.items():
        if username not in clean_profiles:
            warnings.append(f"The {position} debater has no profile, so belief similarity with them is unavailable.")
    if not any(voter["is_valid_transition"] for voter in clean_voters):
        warnings.append("No voter has a recorded PRO/CON `after` stance, so predictions cannot be checked.")

    strict = [voter for voter in clean_voters if voter["is_valid_transition"]]
    switchers = sum(voter["switched"] for voter in strict)
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()
    debate = {
        "id": f"upload-{digest[:12]}",
        "title": title,
        "category": category,
        "start_date": _text(payload.get("start_date")) or "Uploaded",
        "status": "Uploaded",
        "round_count": len(clean_rounds),
        "participants": [{"username": debaters[side], "position": side} for side in SIDES],
        "voters": clean_voters,
        "summary": {
            "total_votes": len(clean_voters),
            "valid_transitions": len(strict),
            "switchers": switchers,
            "switch_rate": switchers / len(strict) if strict else 0.0,
            "transitions": dict(Counter(voter["transition"] for voter in strict)),
        },
        "rounds": clean_rounds,
        "profiles": clean_profiles,
        "uploaded": True,
    }
    return debate, warnings
