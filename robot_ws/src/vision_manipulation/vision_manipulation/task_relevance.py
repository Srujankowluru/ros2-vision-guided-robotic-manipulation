"""Task-conditioned object relevance: which detected object does the instruction refer to? (numpy only)

A small rule-based parser, NOT a language model. It understands a color or class word ("red", "green_cube"), a
spatial word relative to the robot ("nearest", "farthest", "leftmost", "rightmost"), "closest to the place zone",
and "least occluded" / "most visible". The score it returns is a product of the matching rules and nothing else;
an instruction it does not understand matches nothing and is reported as such, never guessed.

It exists to make the decision stage explicit: the pipeline picks the target by relevance AND by the geometric
confidence of the estimate, instead of taking whatever the detector listed first.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np

COLOURS = ('red', 'green', 'blue')
SPATIAL = ('nearest', 'closest', 'farthest', 'furthest', 'leftmost', 'rightmost')


@dataclass
class Candidate:
    label: str
    position: np.ndarray
    visible_fraction: float = 1.0
    sigma_xy: float = 0.0


@dataclass
class Relevance:
    index: int
    label: str
    score: float
    why: list


def parse_instruction(text: str) -> dict:
    t = text.lower().replace('_', ' ')
    q = {'colours': [c for c in COLOURS if re.search(rf'\b{c}\b', t)], 'spatial': None,
         'near_place_zone': bool(re.search(r'(closest|nearest|next) to the (place|target) zone', t)),
         'least_occluded': bool(re.search(r'\b(least occluded|most visible|unoccluded|clearly visible)\b', t))}
    for w in SPATIAL:
        if re.search(rf'\b{w}\b', t) and not q['near_place_zone']:
            q['spatial'] = {'closest': 'nearest', 'furthest': 'farthest'}.get(w, w)
            break
    q['understood'] = bool(q['colours'] or q['spatial'] or q['near_place_zone'] or q['least_occluded'])
    return q


def rank_candidates(instruction: str, candidates: list[Candidate], place_zone=(0.45, 0.30, 0.0),
                    base_xy=(0.0, 0.0)) -> tuple[list[Relevance], dict]:
    """Candidates sorted by relevance, best first, and the parsed instruction. Score 0 = does not match."""
    q = parse_instruction(instruction)
    n = len(candidates)
    if n == 0:
        return [], q
    pos = np.array([c.position for c in candidates], float)
    scores, why = np.ones(n), [[] for _ in range(n)]
    if q['colours']:
        for i, c in enumerate(candidates):
            ok = any(col in c.label for col in q['colours'])
            scores[i] *= 1.0 if ok else 0.0
            why[i].append('colour matches' if ok else 'colour does not match')
    if q['spatial']:
        dist = np.hypot(pos[:, 0] - base_xy[0], pos[:, 1] - base_xy[1])
        key = {'nearest': -dist, 'farthest': dist, 'leftmost': pos[:, 1], 'rightmost': -pos[:, 1]}[q['spatial']]
        # the best candidate by this key scores 1; others fall off linearly over the spread so a tie is visible
        spread = max(float(key.max() - key.min()), 1e-6)
        for i in range(n):
            s = 1.0 - (key.max() - key[i]) / spread
            scores[i] *= s
            why[i].append(f'{q["spatial"]}: {s:.2f}')
    if q['near_place_zone']:
        d = np.linalg.norm(pos[:, :2] - np.asarray(place_zone)[:2], axis=1)
        spread = max(float(d.max() - d.min()), 1e-6)
        for i in range(n):
            s = 1.0 - (d[i] - d.min()) / spread
            scores[i] *= s
            why[i].append(f'distance to place zone: {s:.2f}')
    if q['least_occluded']:
        for i, c in enumerate(candidates):
            scores[i] *= float(np.clip(c.visible_fraction, 0.0, 1.0))
            why[i].append(f'visible fraction {c.visible_fraction:.2f}')
    if not q['understood']:
        scores[:] = 0.0
        why = [['instruction not understood'] for _ in range(n)]
    ranked = [Relevance(i, candidates[i].label, float(scores[i]), why[i]) for i in np.argsort(-scores, kind='stable')]
    return ranked, q
