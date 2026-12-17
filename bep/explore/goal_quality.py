"""Goal persistence: how likely an instance of a schema's relation, as placed, is to survive what happens next,
learned from the dream's compositions and used to weight the executor's goal reward.

* Labels: in the dream's compositions (bep.brain.mind.compose: bodies put in relation with each other at the
  agent's own remembered relative poses and at its schemas' goal instances, stacked and side by side), every
  composed instance of an object-object schema's relation: its z as placed, how many bodies were placed on X
  (load), whether it holds after the scene settles, and whether it holds after graded perturbations of the settled
  scene (gravity tilted, a body kicked; bep.brain.mind._perturb): each settle or perturbation is one trial
  (tilt, push, held).
* Model, per object-object schema and pair of kinds: a logistic model p(held | the relation's goal coordinates of
  z, their squares, load, the perturbation level) on the trials of the relation's current definition (its identity tag).
  Kept (prim_<t>/persistence.json, one model per pair) only when its cross-validated log loss (folds by instance)
  beats the rate of each perturbation level: the instance itself must tell something.
* Use (bep.motor.costs.PrimitiveCost): each validated goal instance of the call's pair is weighted in the goal
  reward by its p(held), averaged over the trials' perturbation levels and the labels' loads, divided by the
  largest over the instances (the best instance keeps the full reward).  No model for the pair: every weight 1.

The report (goal_quality.json, a summary in the sleep's info): per schema and pair, the labels' rates by load and
by perturbation, the model's held-out log loss against the levels' rates and its AUC, its predictions on the goal
nodes, and their rank correlation with each goal coordinate's distance from 0."""
from __future__ import annotations

import json
import pickle
from pathlib import Path

import numpy as np

from ..config import GOALQ
from ..world.relations import CC

MODEL_FILE = "persistence.json"


def pair_key(pair) -> str:
    return "|".join(str(k) for k in pair)


# ------------------------------------------------------------------ the model
def levels() -> list[tuple[float, float]]:
    """The perturbation levels (tilt, push): the settle itself, each tilt, each push (GOALQ)."""
    return [(0.0, 0.0)] + [(float(t), 0.0) for t in GOALQ["tilts"]] + [(0.0, float(v)) for v in GOALQ["pushes"]]


def _design(z, load, tilt, push, lv):
    """z, its squares, load, and one indicator per perturbation level but the settle (the levels' rates are
    nested in the model: it must explain what the instance adds to them)."""
    col = lambda a: np.asarray(a, float).reshape(-1, 1)
    tp = np.stack([np.broadcast_to(np.asarray(tilt, float), len(z)), np.broadcast_to(np.asarray(push, float), len(z))], 1)
    ind = np.stack([np.all(np.isclose(tp, l), 1) for l in lv[1:]], 1).astype(float)
    return np.hstack([z, z ** 2, col(load), ind])


def fit_model(z, load, tilt, push, y) -> dict:
    """The logistic model's parameters (inputs z-scored on the trials)."""
    from ..play.effect import Logistic
    lv = levels()
    X = _design(z, load, tilt, push, lv)
    mu, sd = X.mean(0), X.std(0) + 1e-9
    m = Logistic(GOALQ["l2"]).fit((X - mu) / sd, y.astype(float), np.ones(len(y)))
    return {"mu": mu.tolist(), "sd": sd.tolist(), "w": m.w.tolist(), "level_grid": [list(l) for l in lv]}


def predict(model: dict, z, load, tilt, push) -> np.ndarray:
    from scipy.special import expit
    lv = [tuple(l) for l in model["level_grid"]]
    X = (_design(np.atleast_2d(z), load, tilt, push, lv) - np.asarray(model["mu"])) / np.asarray(model["sd"])
    w = np.asarray(model["w"])
    return expit(np.clip(X @ w[:-1] + w[-1], -30, 30))


def goal_weights(prim, G, pair=None) -> np.ndarray:
    """The goal reward's weight of each goal instance G (n x ZDIM) of ``pair``: p(held), averaged over the labels'
    perturbation levels and loads, over its largest; 1 without a model for the pair (or for the schema's current
    relation)."""
    n = len(G)
    models = (getattr(prim, "persistence", None) or {}).get("models", {})
    model = models.get(pair_key(pair)) if pair is not None else None
    if model is None or n == 0:
        return np.ones(n)
    z = np.asarray(G, float)[:, prim.goal_slice]
    p = np.zeros(n)
    for k, share in model["loads"].items():
        for (tilt, push), s in model["levels"]:
            p += share * s * predict(model, z, np.full(n, float(k)), np.full(n, tilt), np.full(n, push))
    return p / max(float(p.max()), 1e-9)


def load_model(folder: Path, relation) -> dict | None:
    """The schema's persistence models, if fitted on the relation's current definition."""
    path = Path(folder) / MODEL_FILE
    if not path.exists():
        return None
    model = json.loads(path.read_text())
    ok = model.get("tag") == str(relation.stats.get("tag", relation.name)) and "models" in model
    return model if ok else None


# ------------------------------------------------------------------ trials
def _trials(labs: list) -> tuple:
    """One row per trial: (instance index, z, load, tilt, push, held); the settle itself is the (0, 0) trial."""
    idx, Z, load, tilt, push, y = [], [], [], [], [], []
    for i, lab in enumerate(labs):
        z = np.asarray(lab["z"], float)
        for t, v, h in [[0.0, 0.0, lab["held"]]] + list(lab.get("trials", [])):
            idx.append(i), Z.append(z), load.append(lab["load"]), tilt.append(t), push.append(v), y.append(bool(h))
    return (np.array(idx), np.array(Z), np.array(load, float), np.array(tilt, float), np.array(push, float),
            np.array(y))


def _level_rates(tilt, push, y) -> dict:
    out = {}
    for t, v, h in zip(tilt, push, y):
        c = out.setdefault((float(t), float(v)), [0, 0])
        c[0] += h
        c[1] += 1
    return out


# ------------------------------------------------------------------ checks
def _auc(p, y) -> float | None:
    from scipy.stats import rankdata
    pos, neg = y.sum(), (~y).sum()
    if pos == 0 or neg == 0:
        return None
    r = rankdata(p)
    return float((r[y].sum() - pos * (pos + 1) / 2) / (pos * neg))


def _logloss(p, y) -> float:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return float(-np.mean(np.where(y, np.log(p), np.log(1 - p))))


def _cross_validate(rows, n_inst: int, rng) -> dict:
    """Held-out (folds by instance) log loss of the model and of the training folds' rate at each perturbation
    level, and the model's AUC."""
    idx, z, load, tilt, push, y = rows
    fold = rng.permutation(n_inst)[idx] % GOALQ["folds"]
    p, base = np.empty(len(y)), np.empty(len(y))
    for f in range(GOALQ["folds"]):
        tr, te = fold != f, fold == f
        if not te.any():
            continue
        rates = _level_rates(tilt[tr], push[tr], y[tr])
        overall = y[tr].mean()
        base[te] = [(rates[(t, v)][0] + overall) / (rates[(t, v)][1] + 1) if (t, v) in rates else overall
                    for t, v in zip(tilt[te], push[te])]
        p[te] = predict(fit_model(z[tr], load[tr], tilt[tr], push[tr], y[tr]), z[te], load[te], tilt[te],
                        push[te]) if 0 < overall < 1 else overall
    auc = _auc(p, y)
    return {"logloss": round(_logloss(p, y), 4), "logloss_levels": round(_logloss(base, y), 4),
            "auc": None if auc is None else round(auc, 3)}


def _spearman(a, b) -> float | None:
    from scipy.stats import spearmanr
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 8 or np.ptp(a[ok]) == 0 or np.ptp(b[ok]) == 0:
        return None
    return round(float(spearmanr(a[ok], b[ok])[0]), 3)


# ------------------------------------------------------------------ the loop extension
class GoalQualityExtension:
    """Sleep: the dream's composition labels, the persistence models, the report."""

    def __init__(self, out: Path):
        self.path = Path(out) / "goal_quality.pkl"
        self.labels: list[dict] = []
        if self.path.exists():
            with open(self.path, "rb") as f:
                self.labels = pickle.load(f)["labels"]

    def sleep(self, loop) -> dict:
        from ..world.relations import RelationSet
        from .archive import Archive
        from .primitive import ctx_pair
        specs = loop.library()
        if not specs:
            return {}
        R = RelationSet.load(loop.out / "relations")
        tags = {r.name: str(r.stats.get("tag", r.name)) for r in R}
        for lab in loop.dream.labels:
            lab.update(tag=tags.get(lab["q"]), epoch=loop.epoch)
        self.labels = (self.labels + loop.dream.labels)[-GOALQ["labels_cap"]:]
        rng = np.random.default_rng(loop.seed)
        report, summary = {}, {}
        for p in specs:
            t = p["target"]
            folder = loop.out / f"prim_{t}"
            ex = loop.explorers.get(t)
            if ex is None or ex.prim.kind != CC:
                (folder / MODEL_FILE).unlink(missing_ok=True)
                continue
            tag = tags.get(t)
            labs = [lab for lab in self.labels if lab["q"] == t and lab.get("tag") == tag]
            goals = [nd for nd in Archive.load(folder / "archive.npz").nodes if nd.goal]
            models, rep = {}, {}
            for pair in sorted({tuple(lab["pair"]) for lab in labs}):
                key = pair_key(pair)
                G = [nd for nd in goals if ctx_pair(nd.B_pose) == pair]
                rep[key], model = self._pair(ex.prim, [lab for lab in labs if tuple(lab["pair"]) == pair], G, rng)
                if model is not None:
                    models[key] = model
            if models:
                (folder / MODEL_FILE).write_text(json.dumps({"tag": tag, "models": models}))
            else:
                (folder / MODEL_FILE).unlink(missing_ok=True)
            report[t] = {"tag": tag, "labels": len(labs), "pairs": rep}
            summary[t] = {k: {"labels": r["labels"], "auc": r.get("cv", {}).get("auc"), "used": r["used"]}
                          for k, r in rep.items()}
        with open(self.path, "wb") as f:
            pickle.dump({"labels": self.labels}, f)
        (loop.out / "goal_quality.json").write_text(json.dumps(report, indent=1))
        return {"goal_quality": summary}

    @staticmethod
    def _pair(prim, labs: list, goals: list, rng) -> tuple[dict, dict | None]:
        sl = prim.goal_slice
        rows = _trials(labs)
        idx, z, load, tilt, push, y = rows
        z = z[:, sl]
        rows = (idx, z, load, tilt, push, y)
        rep = {"labels": len(labs), "trials": int(len(y)), "used": False,
               "held_rate": round(float(np.mean([lab["held"] for lab in labs])), 3)}
        rep["by_load"] = {str(k): [int(y[(load == k) & (tilt == 0) & (push == 0)].sum()),
                                   int(((load == k) & (tilt == 0) & (push == 0)).sum())]
                          for k in sorted(set(load.astype(int).tolist()))}
        levels = _level_rates(tilt, push, y)
        rep["by_level"] = {f"tilt {t:g} push {v:g}": round(a / b, 3) for (t, v), (a, b) in sorted(levels.items())}
        if len(labs) < GOALQ["min_labels"] or not 0 < y.mean() < 1:
            return rep, None
        rep["cv"] = cv = _cross_validate(rows, len(labs), rng)
        if not cv["logloss"] < cv["logloss_levels"]:       # the instance tells nothing beyond the perturbation
            return rep, None
        loads, counts = np.unique(load[(tilt == 0) & (push == 0)].astype(int), return_counts=True)
        total = sum(b for _, b in levels.values())
        model = dict(fit_model(z, load, tilt, push, y),
                     loads={str(k): float(c / counts.sum()) for k, c in zip(loads, counts)},
                     levels=[[[t, v], b / total] for (t, v), (_, b) in sorted(levels.items())])
        rep["used"] = True
        if goals:
            Zg = np.array([np.asarray(nd.z, float) for nd in goals])
            m = type("M", (), {"persistence": {"models": {"_": model}}, "goal_slice": sl})
            w = goal_weights(m, Zg, ("_",))
            rep["goal_weights"] = [round(float(w.min()), 3), round(float(np.median(w)), 3), 1.0]
            rep["offset_corr"] = [_spearman(w, np.abs(Zg[:, k])) for k in sl]
        return rep, model
