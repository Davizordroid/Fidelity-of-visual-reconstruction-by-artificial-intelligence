from __future__ import annotations

WEIGHTS = {"rgb": 1 / 3, "structural": 1 / 3, "semantic": 1 / 3}


def calculate_overall(scores: dict[str, float | None]) -> dict:
    valid = {name: score for name, score in scores.items() if score is not None}
    if not valid:
        return {"score": None, "status": "unavailable", "weights_used": {}}
    total = sum(WEIGHTS[name] for name in valid)
    used = {name: WEIGHTS[name] / total for name in valid}
    return {"score": sum(float(valid[name]) * used[name] for name in valid),
            "status": "complete" if len(valid) == len(WEIGHTS) else "incomplete", "weights_used": used}
