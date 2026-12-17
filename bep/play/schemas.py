"""Schemas: each primitive split into variants by context, or merged with another, at sleep between epochs.

A schema is a primitive (its goal relation, graph and field) together with what play learned about where it
works (its success: the effect models of bep.play.effect).  Accommodation (Piaget): when a schema's outcomes
vary with its context, the discrete indicator that best separates success from failure (a contact flag at the
start, or a relation literal in role form, e.g. r0(O, X): something rests on X) splits it into *variants*, each
with its own success statistics and its own practice: the arbiter can give exploration of a variant its own
blocks, which start from that variant's failed calls (bep.explore.explore).  A split needs SCHEMA['split_gain']
bits of information gain, SCHEMA['split_min'] calls on each side, and to beat chance: its gain must exceed what
the best indicator reaches on outcomes shuffled among the calls (a permutation test at level
SCHEMA['split_alpha'], so that the maximum over dozens of indicators is not mistaken for structure); variants
whose rates no longer differ are merged back, and two schemas whose goal relations fire on mostly the same
states are merged (the one with the better executor stays, once both have been explored; the merge is
remembered, so the relation read again at the next sleep does not come back).  A schema's splits are tested
again once its records grew by SCHEMA['refit_growth'].

Splits and merges happen only at sleep, between epochs, on play's executed calls and the dream's simulated ones
(weighted).
"""
from __future__ import annotations

import json
from collections import defaultdict

import numpy as np

from .effect import role
from ..babble.events import FLAGS
from ..config import SCHEMA


# ------------------------------------------------------------------ indicators of a call's context
def indicators(rec: dict) -> set[str]:
    """Discrete indicators of a play call's start: contact flags (``fingers=2``, ``xy=1``, ...) and relation
    literals in role form (``r0(O,X)``: a relation between another body and X)."""
    out = {f"{name}={int(v)}" for name, v in zip(FLAGS, rec["flags0"])}
    x, t = rec["x"], rec["target"]
    tgt = t if isinstance(t, str) else (None if t is None else tuple(t))
    for q, u, v in rec["before"]:
        out.add(f"{q}({role(u, x, tgt)},{role(v, x, tgt)})")
    return out


def _entropy_v(p) -> np.ndarray:
    p = np.clip(p, 1e-9, 1 - 1e-9)
    return -(p * np.log2(p) + (1 - p) * np.log2(1 - p))


def _gains(B: np.ndarray, y: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Information gain about y of every indicator column of B (records weighted by w); -inf where a side has
    fewer than split_min calls."""
    n1 = w @ B
    n0 = w.sum() - n1
    s1 = (w * y) @ B
    s0 = (w * y).sum() - s1
    with np.errstate(divide="ignore", invalid="ignore"):
        p1, p0 = s1 / np.maximum(n1, 1e-12), s0 / np.maximum(n0, 1e-12)
    share = n1 / w.sum()
    g = _entropy_v(np.average(y, weights=w)) - (share * _entropy_v(p1) + (1 - share) * _entropy_v(p0))
    g[(n1 < SCHEMA["split_min"]) | (n0 < SCHEMA["split_min"])] = -np.inf
    return g


def best_split(recs: list[dict]) -> dict | None:
    """The indicator with the largest information gain about success (both sides >= split_min calls), with
    its permutation p-value (the share of SCHEMA['split_perms'] outcome shuffles in which some indicator gains
    as much).  Records count by their "weight" (the dream's simulated calls less than executed ones)."""
    y = np.array([r["success"] for r in recs], float)
    w = np.array([float(r.get("weight", 1.0)) for r in recs])
    if w.sum() < SCHEMA["min_calls"] or y.min() == y.max():
        return None
    ind = [indicators(r) for r in recs]
    names = sorted({i for s in ind for i in s})
    B = np.array([[name in s for name in names] for s in ind], float)
    g = _gains(B, y, w)
    if not np.isfinite(g).any():
        return None
    k = int(np.argmax(g))
    has = B[:, k] > 0
    p1, p0 = np.average(y[has], weights=w[has]), np.average(y[~has], weights=w[~has])
    rng = np.random.default_rng(0)
    perm = [float(np.max(_gains(B, y[rng.permutation(len(y))], w))) for _ in range(SCHEMA["split_perms"])]
    pval = (1 + sum(v >= g[k] for v in perm)) / (1 + len(perm))
    return {"indicator": names[k], "gain": round(float(g[k]), 4), "p_with": round(float(p1), 3),
            "p_without": round(float(p0), 3), "n_with": int(has.sum()), "n_without": int((~has).sum()),
            "p_value": round(float(pval), 4)}


# ------------------------------------------------------------------ the loop extension
class SchemaExtension:
    """Sleep: split or merge schemas; activities: exploration of each variant."""

    def __init__(self, out):
        self.path = out / "schemas.json"
        self.variants: dict[str, dict] = {}            # "t|indicator" -> {"target", "indicator", "with": bool, ...}
        self.merged: list = []                         # definitions of relations merged away (Relation.key())
        self.tested: dict = {}                         # schema -> its number of records when its splits were tested
        if self.path.exists():                         # (a resumed run)
            st = json.loads(self.path.read_text())
            self.variants, self.merged = st["variants"], [json.loads(k) for k in st["merged_keys"]]

    def keep_prims(self, prims: list, R) -> list:
        """The schemas read at a sleep, without those whose relation was merged into another."""
        gone = {json.dumps(k) for k in self.merged}
        return [p for p in prims if json.dumps(R.get(p["target"]).key()) not in gone]

    def _context(self, v: dict):
        name, want = v["indicator"], v["with"]
        return lambda info: info is not None and (name in indicators(info)) == want

    def sleep(self, loop) -> dict:
        if not loop.player.history:
            return {}
        # the records the play models are fitted on (a schema that improved is not judged by its old failures)
        by = defaultdict(list)
        for r in loop.player.fit_records():
            by[r["primitive"]].append(r)
        targets = {p["target"] for p in loop.prims}
        # a schema's splits are tested again when its records grew enough
        fresh = [t for t in sorted(targets)
                 if t not in self.tested or len(by[t]) >= self.tested[t] * (1.0 + SCHEMA["refit_growth"])]
        splits = {t: best_split(by[t]) for t in fresh}
        self.tested.update({t: len(by[t]) for t in fresh})
        report = {"splits": [], "merged": []}
        # merge back variants whose rates no longer differ; drop variants of schemas that disappeared
        for key, v in list(self.variants.items()):
            t = v["target"]
            if t in targets and t not in splits:
                continue                                 # its data barely changed: the variant stands
            s = splits.get(t)
            if s is None or s["indicator"] != v["indicator"] or s["gain"] < SCHEMA["split_gain"] / 2 \
                    or s["p_value"] > SCHEMA["split_alpha"]:
                report["merged"].append(key)
                del self.variants[key]
        for t, s in splits.items():
            if s is None or s["gain"] < SCHEMA["split_gain"] or s["p_value"] > SCHEMA["split_alpha"]:
                continue
            worse = s["p_with"] < s["p_without"]
            key = f"{t}|{s['indicator']}" if worse else f"{t}|not {s['indicator']}"
            if key not in self.variants:
                self.variants[key] = {"target": t, "indicator": s["indicator"], "with": worse, **s}
                report["splits"].append(key)
                # a variant starts from its schema's competence history, not with optimism: a context where
                # the schema cannot succeed (e.g. grasping while holding something) earns no attention
                loop.arbiter.hist[f"explore:{key}"] = list(loop.arbiter.hist.get(f"explore:{t}", []))
        # schemas whose goal relations fire on mostly the same states: the one with the better executor stays
        report["merged"] += self._merge_schemas(loop)
        self.path.write_text(json.dumps({"variants": self.variants, "report": report,
                                         "merged_keys": [json.dumps(k) for k in self.merged]},
                                        indent=1, default=float))
        report["variants"] = sorted(self.variants)
        return {"schemas": report}

    def _merge_schemas(self, loop) -> list:
        from ..world.objects import VIEW_S
        from ..world.relations import cc_features
        from ..world.relations import hc_features
        R = loop.R_all
        f = np.load(loop.out / "probes.npz")
        # the stored states each kind of relation is read on: rest states (object-object), the hand's event
        # states (hand-object: near-duplicate grasps compete as much as near-duplicate contacts)
        views = {"object-object": cc_features(f["s2"], VIEW_S, "AB"),
                 "hand-object": hc_features(f["ev_s"], VIEW_S, rotation=False) if len(f["ev_s"]) else None}
        pairs = []
        for kind, fv in views.items():
            same = [p for p in loop.prims if p["kind"] == kind]
            if fv is not None and len(same) >= 2:
                pairs += [(a, b, fv) for i, a in enumerate(same) for b in same[i + 1:]]
        if not pairs:
            return []
        fires = {}
        for a, b, fv in pairs:
            for p in (a, b):
                if p["target"] not in fires:
                    fires[p["target"]] = R.get(p["target"]).holds_f(fv)
        merged = []
        dropped: set = set()
        for a, b, _ in pairs:
            if a["target"] in dropped or b["target"] in dropped:     # (compared with one already merged away)
                continue
            fa, fb = fires[a["target"]], fires[b["target"]]
            small = min(fa.sum(), fb.sum())
            if small and (fa & fb).sum() >= SCHEMA["merge_overlap"] * small:
                ha = loop.explorers[a["target"]].history if a["target"] in loop.explorers else []
                hb = loop.explorers[b["target"]].history if b["target"] in loop.explorers else []
                if not ha or not hb:                 # judged once both have been explored, not before
                    continue
                drop = b if ha[-1]["success"] >= hb[-1]["success"] else a
                loop.prims.remove(drop)
                loop.explorers.pop(drop["target"], None)
                dropped.add(drop["target"])
                self.merged.append(R.get(drop["target"]).key())
                merged.append(f"{drop['target']} into {(a if drop is b else b)['target']}")
        if merged:
            loop._write_library()
        return merged

    def activities(self, loop) -> list:
        return [f"explore:{k}" for k, v in self.variants.items() if v["target"] in loop.explorers]

    def run(self, loop, name: str):
        key = name.split(":", 1)[1]
        v = self.variants[key]
        ex = loop.explorers[v["target"]]
        st = ex.run_block(loop.pool, focus=self._context(v), deadline=loop.deadline)
        st["variant"] = key
        return st, st["competence"]
