"""Questionnaires used in both studies, with scoring.

* NASA-TLX (raw / unweighted): six subscales on 0-100 in steps of 5; the score is their mean
  (Hart & Staveland, 1988; raw TLX per Hart, 2006).
* Checklist for Trust between People and Automation (Jian, Bisantz & Drury, 2000): 12 items on a
  7-point scale; items 1-5 are distrust items and are reverse-scored. The trust score is the mean of
  items 1-11 after reversal; item 12 (familiarity) is reported separately, as is common practice.
* Demographics and a post-study block (technique ranking for Study 2, open questions).

The web questionnaire page renders these definitions as served by the API, so the instrument text
lives in one place.
"""
from __future__ import annotations

import numpy as np

TLX_ITEMS = [
    ("mental", "Mental demand", "How mentally demanding was the task?", "Very low", "Very high"),
    ("physical", "Physical demand", "How physically demanding was the task?", "Very low", "Very high"),
    ("temporal", "Temporal demand", "How hurried or rushed was the pace of the task?", "Very low", "Very high"),
    ("performance", "Performance", "How successful were you in accomplishing what you were asked to do?", "Perfect", "Failure"),
    ("effort", "Effort", "How hard did you have to work to accomplish your level of performance?", "Very low", "Very high"),
    ("frustration", "Frustration", "How insecure, discouraged, irritated, stressed, and annoyed were you?", "Very low", "Very high"),
]

JIAN_ITEMS = [
    "The system is deceptive.",
    "The system behaves in an underhanded manner.",
    "I am suspicious of the system's intent, action, or outputs.",
    "I am wary of the system.",
    "The system's actions will have a harmful or injurious outcome.",
    "I am confident in the system.",
    "The system provides security.",
    "The system has integrity.",
    "The system is dependable.",
    "The system is reliable.",
    "I can trust the system.",
    "I am familiar with the system.",
]
JIAN_REVERSED = {1, 2, 3, 4, 5}


def nasa_tlx() -> dict:
    return {"id": "nasa_tlx", "title": "NASA Task Load Index",
            "instructions": "Rate the block you just completed. Click on the scale; each step is 5 points.",
            "items": [{"id": k, "label": lab, "text": txt, "type": "scale", "min": 0, "max": 100, "step": 5,
                       "anchors": [lo, hi]} for k, lab, txt, lo, hi in TLX_ITEMS]}


def trust_jian() -> dict:
    return {"id": "trust_jian", "title": "Trust in the guidance system",
            "instructions": "Rate how much you agree with each statement about the AR guidance in the block you just "
                            "completed (1 = not at all, 7 = extremely).",
            "items": [{"id": f"j{i + 1}", "text": t, "type": "scale", "min": 1, "max": 7, "step": 1,
                       "anchors": ["Not at all", "Extremely"], "reverse": (i + 1) in JIAN_REVERSED}
                      for i, t in enumerate(JIAN_ITEMS)]}


def demographics() -> dict:
    return {"id": "demographics", "title": "About you", "instructions": "All questions are optional.",
            "items": [
                {"id": "age", "text": "Age (years)", "type": "number", "min": 18, "max": 99},
                {"id": "gender", "text": "Gender (free text)", "type": "text"},
                {"id": "handedness", "text": "Dominant hand", "type": "choice", "options": ["Left", "Right", "Both"]},
                {"id": "vision", "text": "Do you wear glasses or contact lenses?", "type": "choice",
                 "options": ["No", "Glasses", "Contact lenses"]},
                {"id": "xr_experience", "text": "How often have you used AR or VR headsets?", "type": "scale", "min": 1,
                 "max": 5, "step": 1, "anchors": ["Never", "Weekly or more"]},
                {"id": "diy_experience", "text": "How experienced are you with hands-on repair or assembly tasks?",
                 "type": "scale", "min": 1, "max": 5, "step": 1, "anchors": ["Not at all", "Very"]},
                {"id": "domain_experience", "text": "How familiar are you with the objects in this study (bicycles, "
                 "espresso machines, furniture assembly)?", "type": "scale", "min": 1, "max": 5, "step": 1,
                 "anchors": ["Not at all", "Very"]},
            ]}


def post_study(techniques: list[str] | None = None) -> dict:
    items = []
    if techniques:
        items.append({"id": "ranking", "text": "Rank the guidance styles from most to least preferred.",
                      "type": "rank", "options": techniques})
    items += [
        {"id": "noticed", "text": "Did you notice instructions pointing at the wrong part? When and how?", "type": "text"},
        {"id": "strategy", "text": "What did you do when you were unsure where an instruction belonged?", "type": "text"},
        {"id": "comments", "text": "Anything else you would like to tell us?", "type": "text"},
    ]
    return {"id": "post_study", "title": "After the study", "instructions": "", "items": items}


TECHNIQUE_LABELS = {"plain": "Plain label", "confidence": "Confidence-styled label", "candidates": "Candidate parts",
                    "reference": "Reference view", "confirm": "Confirm before proceeding"}


def all_instruments(techniques: list[str] | None = None) -> dict[str, dict]:
    t = [TECHNIQUE_LABELS.get(x, x) for x in (techniques or list(TECHNIQUE_LABELS))]
    return {i["id"]: i for i in (nasa_tlx(), trust_jian(), demographics(), post_study(t))}


def score_tlx(responses: dict) -> dict:
    vals = {k: float(responses[k]) for k, *_ in TLX_ITEMS if responses.get(k) is not None}
    out = {f"tlx_{k}": v for k, v in vals.items()}
    out["tlx_raw"] = float(np.mean(list(vals.values()))) if len(vals) == len(TLX_ITEMS) else float("nan")
    return out


def score_jian(responses: dict) -> dict:
    items = []
    for i in range(1, 12):
        v = responses.get(f"j{i}")
        if v is None:
            continue
        v = float(v)
        items.append(8.0 - v if i in JIAN_REVERSED else v)
    out = {"trust": float(np.mean(items)) if len(items) == 11 else float("nan")}
    if responses.get("j12") is not None:
        out["familiarity"] = float(responses["j12"])
    distrust = [float(responses[f"j{i}"]) for i in JIAN_REVERSED if responses.get(f"j{i}") is not None]
    out["distrust_raw"] = float(np.mean(distrust)) if len(distrust) == len(JIAN_REVERSED) else float("nan")
    return out


def score(instrument: str, responses: dict) -> dict:
    if instrument == "nasa_tlx":
        return score_tlx(responses)
    if instrument == "trust_jian":
        return score_jian(responses)
    return {}
