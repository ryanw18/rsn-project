"""Simple 0-100 form score from a reps-mode comparison.

Each attempt rep gets four sub-scores, each 100 inside a tolerance band and
falling linearly to 0 at a "bad" limit:

  range of motion  peak elevation vs the template rep (falling short costs
                   twice as much as overshooting)
  shape            DTW shape error: mean angle difference after time warping
  smoothness       extra speed peaks beyond the ideal 2 (one raise, one lower)
  tempo            rep duration vs the template, on a log scale so 2x slower
                   and 2x faster count the same

The rep score is the weighted mean of the sub-scores, and the session score is
the mean over all attempt reps (partial reps included; they score low on range
of motion by themselves). Tolerances and weights are in ScoreConfig.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

COMPONENTS = ["rom", "shape", "smoothness", "tempo"]
LABELS = {"rom": "range of motion", "shape": "shape", "smoothness": "smoothness", "tempo": "tempo"}


@dataclass
class ScoreConfig:
    rom_ok_deg: float = 5.0        # peak within this of the template: full marks
    rom_bad_deg: float = 30.0      # this far short of the template: 0
    overshoot_weight: float = 0.5  # overshooting the template counts this much per degree
    shape_ok_deg: float = 2.0
    shape_bad_deg: float = 10.0
    extra_peaks_bad: float = 3.0   # this many extra speed peaks: 0
    tempo_ok_ratio: float = 1.5    # within 1/1.5x .. 1.5x of the template: full marks
    tempo_bad_ratio: float = 4.0   # 4x slower or faster: 0
    weights: dict = field(default_factory=lambda: {"rom": 0.4, "shape": 0.3,
                                                   "smoothness": 0.2, "tempo": 0.1})


def _lin(err: float, ok: float, bad: float) -> float:
    """100 for err <= ok, 0 for err >= bad, linear in between."""
    if not np.isfinite(err):
        return 0.0
    return float(100.0 * np.clip((bad - err) / (bad - ok), 0.0, 1.0))


def _grade(score: float) -> str:
    return "excellent" if score >= 90 else "good" if score >= 75 else "fair" if score >= 60 else "needs work"


def score_rep(rep: dict, template: dict, cfg: ScoreConfig) -> dict:
    short = max(0.0, template["peak_deg"] - rep["peak_deg"])
    over = max(0.0, rep["peak_deg"] - template["peak_deg"])
    sub = {
        "rom": _lin(short + cfg.overshoot_weight * over, cfg.rom_ok_deg, cfg.rom_bad_deg),
        "shape": _lin(rep.get("shape_err_deg", np.nan), cfg.shape_ok_deg, cfg.shape_bad_deg),
        "smoothness": _lin(max(0, rep["speed_peaks"] - 2), 0.0, cfg.extra_peaks_bad),
        "tempo": _lin(abs(np.log2(rep.get("tempo_ratio", np.nan))),
                      np.log2(cfg.tempo_ok_ratio), np.log2(cfg.tempo_bad_ratio)),
    }
    w = cfg.weights
    total = sum(w[c] * sub[c] for c in COMPONENTS) / sum(w[c] for c in COMPONENTS)
    return {"score": total, **sub}


def score_reps(res, cfg: ScoreConfig | None = None) -> dict:
    """Score a RepCompareResult, or the dict loaded from a reps.json."""
    cfg = cfg or ScoreConfig()
    d = res if isinstance(res, dict) else asdict(res)
    template = d["reference_reps"][d["template_rep"] - 1]
    reps = [score_rep(r, template, cfg) for r in d["attempt_reps"]]
    session = {c: float(np.mean([r[c] for r in reps])) for c in ["score", *COMPONENTS]}
    weakest = min(COMPONENTS, key=lambda c: session[c])
    return {"session": session, "grade": _grade(session["score"]), "weakest": weakest,
            "reps": reps, "config": asdict(cfg)}


def score_table(sc: dict) -> str:
    s = sc["session"]
    lines = [f"FORM SCORE  {s['score']:.0f} / 100  ({sc['grade']})",
             "  " + "   ".join(f"{LABELS[c]} {s[c]:.0f}" for c in COMPONENTS),
             f"  weakest area: {LABELS[sc['weakest']]}",
             "",
             f"{'rep':>4}{'score':>7}" + "".join(f"{c:>12}" for c in COMPONENTS)]
    for i, r in enumerate(sc["reps"], 1):
        lines.append(f"{i:>4}{r['score']:>7.0f}" + "".join(f"{r[c]:>12.0f}" for c in COMPONENTS))
    return "\n".join(lines)


def save_score(sc: dict, path: str | Path) -> None:
    Path(path).write_text(json.dumps(sc, indent=2))


__all__ = ["ScoreConfig", "score_rep", "score_reps", "score_table", "save_score"]
