"""Schemas: each primitive with its learned precondition, split or merged at sleep between epochs.

A schema is a primitive (its goal relation, graph and field) together with what play learned about where it
works.  Two things are learned from play's calls:

* a precondition network per schema: P(success | the call's context), a small MLP ensemble (torch) on the
  relational features of bep.play.effect (roles of X and the target in every relation), the contact flags of
  X and its reference at the start (bep.babble.events.flags), and two continuous quantities the schema itself
  provides: Phi at the start and the distance to its validated graph in typical hops (its prediction: the
  ensemble's mean);
* accommodation (Piaget): when a schema's outcomes vary within the contexts its features tell apart, the
  discrete indicator that best separates success from failure (a contact flag at the start, or a relation
  literal in role form, e.g. r0(O, X): something rests on X) splits it into *variants*, each with its own
  success statistics and its own practice: the arbiter can give exploration of a variant its own blocks, which
  start from that variant's failed calls (bep.explore.explore).  A split needs SCHEMA['split_gain'] bits of
  information gain, SCHEMA['split_min'] calls on each side, and to beat chance: its gain must exceed what the
  best indicator reaches on outcomes shuffled among the calls (a permutation test at level SCHEMA['split_alpha'],
  so that the maximum over dozens of indicators is not mistaken for structure); variants whose rates no longer
  differ are merged back, and two schemas whose goal relations fire on mostly the same states are merged (the
  one with the better executor stays, once both have been explored; the merge is remembered, so the relation
  read again at the next sleep does not come back).

Splits and merges happen only at sleep, between epochs.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.special import expit

from .effect import EffectModel, role
from ..babble.events import FLAGS
from ..config import MIND, SCHEMA


# ------------------------------------------------------------------ indicators of a call's context
def indicators(rec: dict) -> set[str]:
    """Discrete indicators of a play call's start: contact flags (``fingers=2``, ``xy=1``, ...) and relation
    literals in role form (``r0(O,X)``: a relation between another body and X)."""
    out = set()
    for name, v in zip(FLAGS, rec.get("flags0") or []):
        out.add(f"{name}={int(v)}")
    x, t = rec["x"], rec["target"]
    tgt = t if isinstance(t, str) else (None if t is None else tuple(t))
    for q, u, v in rec["before"]:
        out.add(f"{q}({role(u, x, tgt)},{role(v, x, tgt)})")
    return out


def entropy(p: float) -> float:
    p = min(max(p, 1e-9), 1 - 1e-9)
    return float(-(p * np.log2(p) + (1 - p) * np.log2(1 - p)))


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


def best_split(recs: list[dict], test: bool = True) -> dict | None:
    """The indicator with the largest information gain about success (both sides >= split_min calls), with
    its permutation p-value (``test``: the share of SCHEMA['split_perms'] outcome shuffles in which some
    indicator gains as much).  Records count by their "weight" (the dream's simulated calls less than
    executed ones)."""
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
    pval = None
    if test:
        rng = np.random.default_rng(0)
        perm = [float(np.max(_gains(B, y[rng.permutation(len(y))], w))) for _ in range(SCHEMA["split_perms"])]
        pval = (1 + sum(v >= g[k] for v in perm)) / (1 + len(perm))
    return {"indicator": names[k], "gain": round(float(g[k]), 4), "p_with": round(float(p1), 3),
            "p_without": round(float(p0), 3), "n_with": int(has.sum()), "n_without": int((~has).sum()),
            "p_value": None if pval is None else round(float(pval), 4)}


def significant(s: dict | None) -> bool:
    return s is not None and s["gain"] >= SCHEMA["split_gain"] and (s["p_value"] is None
                                                                       or s["p_value"] <= SCHEMA["split_alpha"])


# ------------------------------------------------------------------ the precondition network
def context_record(env, prim, field, x: str, target, rels, poses: dict) -> dict:
    """A call's context from the current scene, as play records it (relations before, poses, roles, contact
    flags, Phi and the distance to the schema's graph at the start): the precondition's input."""
    from ..babble.events import flags
    from ..world.objects import VIEW_S
    view = env.pair_view(env.sensors(), x, prim.reference(env, x, target))
    rel = prim.rel(env, view, VIEW_S)
    z, m = rel["z"], int(rel["mode"])
    hop = float(field.roadmap.near(z, m))
    return {"before": [list(i) for i in rels], "pose_before": {k: list(map(float, v)) for k, v in poses.items()},
            "x": x, "target": target if isinstance(target, str) or target is None else [target.x, target.y],
            "objects": list(env.cubes), "flags0": [int(v) for v in flags(view)],
            "phi0": float(field.value(z, m)), "hop0": hop if np.isfinite(hop) else None}


def load_preconditions(path) -> dict:
    """The schemas' precondition networks saved at sleep (preconditions.npz), by schema."""
    path = Path(path)
    if not path.exists():
        return {}
    by: dict = {}
    with np.load(path) as f:
        for k in f.files:
            t, key = k.split("__", 1)
            by.setdefault(t, {})[key] = f[k]
    return {t: Precondition.from_state(st) for t, st in by.items()}


def features(model: EffectModel, rec: dict) -> np.ndarray:
    """Relational features (bep.play.effect), contact flags, Phi and the distance to the graph at the start (each
    with an indicator of whether it is known: a state the field does not reach has none, and a value put in its
    place would be read as one)."""
    rel = model.phi(rec)[:model.nrel]
    fl = np.zeros(len(FLAGS) + 1)                       # fingers as a count, the rest as booleans (+ a zero column,
                                                        # kept so the saved networks' input layout stays valid)
    if rec.get("flags0"):
        fl[:len(FLAGS)] = rec["flags0"]
    phi = rec.get("phi0")
    hop = rec.get("hop0")
    cont = np.array([phi if phi is not None else 0.0, float(phi is not None),
                     min(hop, SCHEMA["hop_clip"]) if hop is not None else 0.0, float(hop is not None)], float)
    return np.concatenate([rel, fl, cont])


def feature_matrix(model: EffectModel, recs: list[dict]) -> np.ndarray:
    """features() of every record, relations a record did not know (or knew under another definition) imputed
    by the mean over those that did (bep.play.effect.EffectModel._impute)."""
    X = np.array([features(model, r) for r in recs])
    if len(X):
        X[:, :model.nrel] = model._impute(X[:, :model.nrel], recs)
    return X


class Precondition:
    """P(success | context): an ensemble of small MLPs (1 x SCHEMA['hidden']), bootstrap-resampled."""

    def __init__(self):
        self.st = None

    def fit(self, X: np.ndarray, y: np.ndarray, seed: int = 0, w: np.ndarray | None = None,
            warm: "Precondition | None" = None) -> "Precondition":
        """``warm``: a previous fit on inputs of the same layout, whose weights the ensemble starts from (a third
        of the steps)."""
        import torch
        threads = torch.get_num_threads()
        torch.set_num_threads(4)
        try:
            return self._fit(X, y, seed, w, warm)
        finally:
            torch.set_num_threads(threads)

    def _fit(self, X, y, seed, w, warm=None):
        import torch
        rng = np.random.default_rng(seed)
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-6
        Xn = torch.tensor((X - self.mu) / self.sd, dtype=torch.float32)
        Y = torch.tensor(y, dtype=torch.float32)
        Wt = torch.tensor(np.ones(len(y)) if w is None else np.asarray(w, float), dtype=torch.float32)
        E, h, d = SCHEMA["ensemble"], SCHEMA["hidden"], X.shape[1]
        g = torch.Generator().manual_seed(seed)
        W1 = (torch.randn(E, d, h, generator=g) * (2 / d) ** 0.5).requires_grad_()
        b1 = torch.zeros(E, 1, h, requires_grad=True)
        W2 = (torch.randn(E, h, 1, generator=g) * (1 / h) ** 0.5).requires_grad_()
        b2 = torch.zeros(E, 1, 1, requires_grad=True)
        steps = SCHEMA["steps"]
        if warm is not None and warm.st is not None and warm.st["W1"].shape == tuple(W1.shape):
            with torch.no_grad():
                for p, k in ((W1, "W1"), (b1, "b1"), (W2, "W2"), (b2, "b2")):
                    p.copy_(torch.tensor(warm.st[k], dtype=torch.float32))
            steps = max(50, steps // 3)
        boot = torch.tensor(np.stack([rng.integers(len(y), size=len(y)) for _ in range(E)]))
        opt = torch.optim.Adam([W1, b1, W2, b2], lr=1e-2, weight_decay=1e-3)
        for _ in range(steps):
            xb, yb, wb = Xn[boot], Y[boot], Wt[boot]                       # (E, N, d), (E, N), (E, N)
            logit = (torch.bmm(torch.relu(torch.bmm(xb, W1) + b1), W2) + b2)[..., 0]
            loss = (torch.nn.functional.binary_cross_entropy_with_logits(logit, yb, reduction="none") * wb).sum() \
                / wb.sum()
            opt.zero_grad()
            loss.backward()
            opt.step()
        self.st = {k: v.detach().numpy() for k, v in (("W1", W1), ("b1", b1), ("W2", W2), ("b2", b2))}
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """P(success): the ensemble's mean."""
        Xn = (np.atleast_2d(X) - self.mu) / self.sd
        h = np.maximum(np.einsum("ni,eio->eno", Xn, self.st["W1"]) + self.st["b1"], 0.0)
        logits = (np.einsum("eni,eio->eno", h, self.st["W2"]) + self.st["b2"])[..., 0]
        p = expit(logits)
        return p.mean(0)

    def fits(self, X: np.ndarray) -> bool:
        """The network was trained on inputs of this layout (a network saved before the features changed is not
        used until the next sleep refits it)."""
        return np.shape(np.atleast_2d(X))[1] == len(self.mu)

    def state(self) -> dict:
        return {"mu": self.mu, "sd": self.sd, **self.st}

    @staticmethod
    def from_state(st: dict) -> "Precondition":
        p = Precondition()
        p.mu, p.sd = st["mu"], st["sd"]
        p.st = {k: st[k] for k in ("W1", "b1", "W2", "b2")}
        return p


def _logloss(y, p) -> float:
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def _origin(r) -> tuple:
    return (r.get("epoch"), r.get("episode"), r.get("step"))


def evaluate(model_of, recs: list[dict], k: int = 3, extra: list | None = None) -> dict:
    """Held-out (k-fold) log-loss of the precondition network, the original effect model's logistic success
    model, and the base rate, on executed calls ``recs``; ``extra`` (simulated calls, weighted) are added to
    every training fold, never tested on, except those dreamed from a test call's own start (they would show the
    fold its test states)."""
    extra = extra or []
    rng = np.random.default_rng(0)
    idx = rng.permutation(len(recs))
    y = np.array([r["success"] for r in recs], float)
    m0 = model_of()
    Xall = feature_matrix(m0, recs + extra)
    out = {"net": [], "effect": [], "base": []}
    for f in np.array_split(idx, k):
        test = set(f.tolist())
        held = {_origin(recs[i]) for i in f}
        ex = [j for j, r in enumerate(extra) if tuple(r.get("dream_of") or (None,) * 3) not in held]
        tri = [i for i in idx if i not in test] + [len(recs) + j for j in ex]
        tr = [recs[i] for i in idx if i not in test] + [extra[j] for j in ex]
        te = [recs[i] for i in f]
        if len({r["success"] for r in tr}) < 2:
            continue
        Xtr, Xte = Xall[tri], Xall[list(f)]
        ytr, yte = np.array([r["success"] for r in tr], float), y[f]
        wtr = np.array([float(r.get("weight", 1.0)) for r in tr])
        pn = Precondition().fit(Xtr, ytr, w=wtr).predict(Xte)
        em = model_of().fit(tr)
        from .effect import record_shapes
        pe = []
        for r in te:
            em.set_shapes(record_shapes(r), r.get("parts", []))
            pe.append(em.p_ok({tuple(i) for i in r["before"]}, r["pose_before"], r["x"], r["target"]))
        out["net"].append(_logloss(yte, pn))
        out["effect"].append(_logloss(yte, np.array(pe)))
        out["base"].append(_logloss(yte, np.full(len(yte), ((wtr * ytr).sum() + 1) / (wtr.sum() + 2))))
    return {k: round(float(np.mean(v)), 4) if v else None for k, v in out.items()}


def context_now(task: dict) -> dict:
    """Phi and the distance to the graph at each record's start, read with the schemas' current fields (worker
    side): a record keeps what the field said when it was made, while the fields are rebuilt every sleep."""
    from ..world.geometry import Spot
    from ..world.objects import VIEW_S
    from .play import _library
    import mujoco
    env, R, lib, _ = _library(task["run"], task["version"], task["scene"])
    out = []
    for r in task["recs"]:
        t = r["primitive"]
        if t not in lib or r.get("state0") is None or np.size(r["state0"]) != env.nstate:
            out.append(None)
            continue
        prim, field, _ = lib[t]
        env.set_state(np.asarray(r["state0"], float), np.asarray(r["ctrl0"], float))
        mujoco.mj_forward(env.model, env.data)
        tg = r["target"]
        target = None if tg is None else (tg if isinstance(tg, str) else Spot(float(tg[0]), float(tg[1]), 0.0))
        rel = prim.rel(env, env.pair_view(env.sensors(), r["x"], prim.reference(env, r["x"], target)), VIEW_S)
        z, m = rel["z"], int(rel["mode"])
        phi, hop = float(field.value(z, m)), float(field.roadmap.near(z, m))
        out.append((phi if np.isfinite(phi) else None, hop if np.isfinite(hop) else None))
    return {"ctx": out}


def field_stamp(run, t: str) -> str:
    """What a schema's field depends on: its archive and metric, the map and the relations (file times)."""
    run = Path(run)
    files = [run / f"prim_{t}" / "archive.npz", run / f"prim_{t}" / "metric.json", run / "qmap.npz",
             run / "relations.json"]
    return ":".join(str(f.stat().st_mtime_ns) if f.exists() else "-" for f in files)


def refresh_contexts(loop, recs: list[dict]) -> None:
    """Re-read phi0 / hop0 of the records with the current fields (on the pool), in place: only those whose
    schema's field changed since they were last read (``ctx_stamp``)."""
    from ..play.play import library_version
    stamps = {t: field_stamp(loop.out, t) for t in {r["primitive"] for r in recs}}
    todo = [r for r in recs if r.get("state0") is not None and r.get("ctx_stamp") != stamps[r["primitive"]]]
    for r in todo:
        r["ctx_stamp"] = stamps[r["primitive"]]
    if not todo:
        return
    version = library_version(loop.out)
    chunks = [todo[k::loop.pool.n] for k in range(loop.pool.n)]
    tasks = [{"run": str(loop.out), "version": version, "scene": loop.scene_name,
              "recs": [{k: r.get(k) for k in ("primitive", "x", "target", "state0", "ctrl0")} for r in c]}
             for c in chunks if c]
    outs = loop.pool.map("bep.play.schemas:context_now", tasks)
    for c, o in zip([c for c in chunks if c], outs):
        for r, v in zip(c, o["ctx"]):
            if v is not None:
                r["phi0"], r["hop0"] = v


# ------------------------------------------------------------------ the loop extension
class SchemaExtension:
    """Sleep: fit the preconditions, split or merge schemas; activities: exploration of each variant."""

    def __init__(self):
        self.variants: dict[str, dict] = {}            # "t|indicator" -> {"target", "indicator", "with": bool, ...}
        self.merged: list = []                         # definitions of relations merged away (Relation.key())
        self.tested: dict = {}                         # schema -> (records, report, split) when last evaluated

    def load(self, loop) -> None:
        """Resume: the variants and the merges of the run so far."""
        p = loop.out / "schemas.json"
        if p.exists():
            st = json.loads(p.read_text())
            self.variants = st.get("variants", {})
            self.merged = [tuple(json.loads(k)) if isinstance(k, str) else k for k in st.get("merged_keys", [])]

    def keep_prims(self, prims: list, R) -> list:
        """The schemas read at a sleep, without those whose relation was merged into another."""
        gone = {json.dumps(k) for k in self.merged}
        return [p for p in prims if json.dumps(R.get(p["target"]).key()) not in gone]

    def _context(self, v: dict):
        name, want = v["indicator"], v["with"]
        return lambda info: info is not None and (name in indicators(info)) == want

    def sleep(self, loop) -> dict:
        from ..world.relations import RelationSet
        if not loop.player.history or not loop.prims:
            return {}
        # the records the play models are fitted on (a schema that improved is not judged by its old failures),
        # their contexts re-read where a schema's field changed
        play = [r for r in loop.player.history if "flags0" in r]
        mind = [r for r in loop.player.mind if "flags0" in r] if MIND["enabled"] else []   # simulated, weighted
        refresh_contexts(loop, play + mind)
        R = RelationSet.load(loop.out / "relations")
        report, states = {"splits": [], "merged": [], "preconditions": {}}, {}
        targets = {p["target"] for p in loop.prims}
        # merge back variants whose rates no longer differ; drop variants of schemas that disappeared
        old = load_preconditions(loop.out / "preconditions.npz")
        fresh = {}                                       # schema -> its records grew enough to test again
        for t in targets:
            n = sum(r["primitive"] == t for r in play + mind)
            fresh[t] = t not in self.tested or n >= self.tested[t][0] * (1.0 + SCHEMA["refit_growth"])
        for key, v in list(self.variants.items()):
            if v["target"] in targets and not fresh[v["target"]]:
                continue                                 # its data barely changed: the variant stands
            recs = [r for r in play + mind if r["primitive"] == v["target"]]
            s = best_split(recs)
            if v["target"] not in targets or s is None or s["indicator"] != v["indicator"] \
                    or s["gain"] < SCHEMA["split_gain"] / 2 or (s["p_value"] or 0.0) > SCHEMA["split_alpha"]:
                report["merged"].append(key)
                del self.variants[key]
        for t in sorted(targets):
            recs = [r for r in play if r["primitive"] == t]
            sim = [r for r in mind if r["primitive"] == t]
            if len(recs) < SCHEMA["min_calls"] or len({r["success"] for r in recs + sim}) < 2:
                continue
            model_of = lambda t=t: EffectModel.for_relations(R, t)              # noqa: E731
            m = model_of()
            X = feature_matrix(m, recs + sim)
            y = np.array([r["success"] for r in recs + sim], float)
            w = np.array([float(r.get("weight", 1.0)) for r in recs + sim])
            warm = old.get(t)
            pre = Precondition().fit(X, y, w=w, warm=warm if warm is not None and warm.fits(X) else None)
            states[t] = pre.state()
            if not fresh[t]:                             # evaluation and split tests kept from when they ran
                report["preconditions"][t] = dict(self.tested[t][1], calls=len(recs), simulated=len(sim))
                continue
            report["preconditions"][t] = {"calls": len(recs), "simulated": len(sim),
                                          "success": round(float(np.mean([r["success"] for r in recs])), 3),
                                          "held_out_logloss": evaluate(model_of, recs, extra=sim)}
            self.tested[t] = (len(recs) + len(sim), report["preconditions"][t])
            s = best_split(recs + sim)
            if significant(s):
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
        np.savez_compressed(loop.out / "preconditions.npz",
                            **{f"{t}__{k}": v for t, st in states.items() for k, v in st.items()})
        (loop.out / "schemas.json").write_text(json.dumps({"variants": self.variants, "report": report,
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
                if drop in loop.prims:
                    loop.prims.remove(drop)
                    dropped.add(drop["target"])
                    self.merged.append(R.get(drop["target"]).key())
                    merged.append(f"{drop['target']} into {(a if drop is b else b)['target']}")
        if merged:
            (loop.out / "primitives.json").write_text(json.dumps(loop.prims, indent=1))
            loop._explorers()
        return merged

    def activities(self, loop) -> list:
        return [f"explore:{k}" for k, v in self.variants.items() if v["target"] in loop.explorers]

    def run(self, loop, name: str):
        key = name.split(":", 1)[1]
        v = self.variants[key]
        ex = loop.explorers[v["target"]]
        st = ex.run_block(loop.pool, focus=self._context(v), deadline=getattr(loop, "deadline", None))
        st["variant"] = key
        return st, st["competence"]

    def snapshot(self, loop, snap: Path) -> None:
        import shutil
        for name in ("preconditions.npz", "schemas.json"):
            if (loop.out / name).exists():
                shutil.copy2(loop.out / name, snap / name)
