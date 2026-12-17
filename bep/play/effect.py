"""Learned effect model of a discovered primitive, from play data (executed calls).

Abstract state s = (set of discovered relation instances, object positions).
Action a = (primitive, subject X, target T), T = cube or table spot.
Everything below is fitted from the play log; no transition rule is written:

* success      P(ok | s, a): logistic regression on role-relative features
               (per discovered relation r: #r(., X), #r(X, body), #r(., T),
               #r(T, body), r(X, table), r(T, table); hand relations on X /
               on others; T is a spot;
               |XT|; reach radius of X and T; clearance around T; heights)
* duration     E[t | ok, s, a]: ridge regression on the same features, kept within the durations of the
               successful calls it was fitted on (a linear fit extrapolates, e.g. to no time at all, in contexts
               play never met)
* effect classes  relations whose effects in play cannot be told apart (the same persistence, appearance and
               success statistics, per primitive, role pair and outcome) are one class (``effect_classes``):
               success features and outcome contexts count classes, not geometric definitions, so data on one
               face pair serves the others until they are shown to behave differently
* outcomes     a call's joint effect, learned as an operator: the lifted change (relations made and broken, in
               roles X, T, hand, table, O(ther)) of each recorded call is one outcome; P(outcome | outcome kind
               ok/failed, context) by counts with back-off from the full lifted context (in effect classes) to
               the hand and X only, to the pooled schema, to "nothing changes" (failure) / "its relation made"
               (success).  A bystander whose relations with X, T or the hand change carries its other
               changes along (e.g. a body resting on X falls onto the table); relations among bystanders the
               call does not touch keep their truth value (frame)

A call *succeeds* when it finished (the primitive reported its goal) and made the relation instance it
is meant to make (``made_instance``; a placement on a table spot: the goal held relative to the spot), and,
for an object-object relation, moved X: a relation that appears while X stays where it was was already
there but for the hand touching X (withdrawing the hand is not making it).  Play labels its records with
``call_succeeded`` and the brains learn from real calls with the same test.
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.special import expit

from ..config import EXEC, HAND, PLAY, TABLE
from ..world.objects import SPOT, kind_shape


# ------------------------------------------------------------------ success
def made_instance(kind: str, t: str, x: str, target) -> tuple | None:
    """The relation instance a call (primitive t of the given relation kind, subject x) is meant to make: an
    object-object relation with its target body, or with the table for a table spot (``target`` a spot, its
    coordinates, or "spot")."""
    if kind == "hand-object":
        return (t, HAND, x)
    if kind == "object-state":
        return (t, x, "")
    if target is None:
        return None
    return (t, x, target) if isinstance(target, str) and target != "spot" else (t, x, TABLE)


def call_succeeded(result: str, made, before, after, moved: float | None = None) -> bool:
    """The call finished and made its relation (with the table for a placement on a table spot).  Without a
    relation instance to check, finishing is the test.  ``moved``: X's displacement during the call in its
    characteristic lengths; an object-object relation made while X moved less than PLAY['min_move'] does
    not count (it held but for the hand)."""
    before, after = set(map(tuple, before)), set(map(tuple, after))
    if result != "done":
        return False
    if made is None:
        return True
    made = tuple(made)
    if made not in after:
        return False
    if moved is not None and made[1] != HAND and made[2] != "" and moved < PLAY["min_move"]:
        return False
    return True


def displacement(poses0: dict, poses1: dict, x: str, shape) -> float:
    """How far X moved between two pose sets, in its characteristic lengths."""
    return float(np.linalg.norm(np.asarray(poses1[x], float)[:3] - np.asarray(poses0[x], float)[:3]) / shape.length)


# ------------------------------------------------------------------ helpers
def role(o: str, x: str, t) -> str:
    """The role of body o in a call on subject x with target t (a body, a table spot: its coordinates or "spot",
    or None).  With a table spot as the target the table is the target: placing on a spot and placing on a
    body are told apart (X ends on the table only in the first)."""
    if o == "":
        return "-"                                  # second slot of a state relation
    if o == HAND:
        return "hand"
    if o == TABLE:
        return "T" if t is not None and (not isinstance(t, str) or t == "spot") else "table"
    if o == x:
        return "X"
    if isinstance(t, str) and o == t:
        return "T"
    return "O"


def target_pos(t, poses, x=None) -> np.ndarray:
    if isinstance(t, str):
        return np.asarray(poses[t], float)
    if t is None:                                   # state / hand-object primitive: no target body
        return np.asarray(poses[x], float)
    return np.array([t[0], t[1], -SPOT.half[2]])


def shape_of(t, shapes, x=None):
    if t is None:
        return shapes[x]
    return shapes[t] if isinstance(t, str) else SPOT


def pair_scale(sx, st) -> np.ndarray:
    """Object units of 'X relative to T' (same as relations.cc_features)."""
    rx = max(sx.half[0], sx.half[1])
    return np.array([st.half[0] + rx, st.half[1] + rx, sx.half[2] + st.half[2]])


def features(rels: set, poses: dict, x: str, t, cc_names, hc_names, shapes, sc_names=()) -> np.ndarray:
    tname = t if isinstance(t, str) else None
    f = []
    for s in sc_names:                              # states of X, of T, and of whatever X rests on / in
        f += [float((s, x, "") in rels), float((s, tname, "") in rels) if tname else 0.0,
              float(sum((s, v, "") in rels for (q, u, v) in rels if q in cc_names and u == x))]
    for r in cc_names:                              # with bodies, then with the table (X on a body is not X on the table)
        f += [sum(1 for (q, u, v) in rels if q == r and v == x),
              sum(1 for (q, u, v) in rels if q == r and u == x and v != TABLE),
              sum(1 for (q, u, v) in rels if q == r and v == tname) if tname else 0,
              sum(1 for (q, u, v) in rels if q == r and u == tname and v != TABLE) if tname else 0,
              float((r, x, TABLE) in rels), float((r, tname, TABLE) in rels) if tname else 0.0]
    for g in hc_names:
        f += [float((g, HAND, x) in rels), float(any(q == g and v != x for (q, u, v) in rels))]
    px = np.asarray(poses[x], float)
    pt = target_pos(t, poses, x)
    sx, st = shapes[x], shape_of(t, shapes, x)
    others = [np.asarray(p, float) for n, p in poses.items() if n not in (x, tname)]
    span = 6 * sx.length
    clear = min([np.hypot(*(pt[:2] - o[:2])) for o in others], default=span)
    f += [float(tname is None), float(np.hypot(*(px[:2] - pt[:2]))), float(np.hypot(*px[:2])),
          float(np.hypot(*pt[:2])), float(min(clear, span)), float(px[2]), float(pt[2])]
    f += [sx.half[2], st.half[2], min(st.half[0], st.half[1])]
    return np.array(f, float)


def candidate_instances(objects, cc_names, hc_names, sc_names=(), parts=()):
    out = [(r, u, v) for r in cc_names for u in objects for v in objects if u != v]
    out += [(r, u, TABLE) for r in cc_names for u in objects]
    out += [(g, HAND, u) for g in hc_names for u in objects]
    out += [(s, u, "") for s in sc_names for u in parts]
    return out


# ------------------------------------------------------------------ models
def _with_bias(X) -> np.ndarray:
    """The rows of X with a constant column appended (the intercept)."""
    X = np.atleast_2d(X)
    return np.hstack([X, np.ones((len(X), 1))])


class Logistic:
    """L2-regularised logistic regression on the inputs in their own units (counts of relations): z-scored, a
    feature seen once in many records would be worth tens of standard deviations, and one observation would
    drive its prediction to certainty; in its own units the penalty keeps a rarely seen feature near the base
    rate."""
    def __init__(self, l2: float = 1.0):
        self.l2 = l2

    def fit(self, X, y, sw):
        Z = _with_bias(X)
        prior = self.l2 * np.diag(np.r_[np.ones(Z.shape[1] - 1), 1e-6])

        def hessian(w):
            p = expit(Z @ w)
            return p, (Z * (sw * p * (1 - p))[:, None]).T @ Z + prior
        w = np.zeros(Z.shape[1])
        for _ in range(50):                                   # Newton / IRLS (sample weights sw)
            p, H = hessian(w)
            step = np.linalg.solve(H, Z.T @ (sw * (p - y)) + self.l2 * np.r_[w[:-1], 0])
            w -= step
            if np.abs(step).max() < 1e-8:
                break
        self.w = w
        self.cov = np.linalg.inv(hessian(w)[1])               # Laplace posterior covariance of the weights
        return self

    def logit_var(self, X):
        """Posterior variance of the logit at X (Laplace): it grows where the inputs leave what was seen, e.g. a
        feature that was always 0 in training, whose weight only the prior constrains."""
        Z = _with_bias(X)
        return np.einsum("ij,jk,ik->i", Z, self.cov, Z)

    def predict(self, X):
        return expit(np.clip(_with_bias(X) @ self.w, -30, 30))


class Ridge:
    def __init__(self, l2: float = 1.0):
        self.l2 = l2

    def fit(self, X, y, sw):
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-6
        Z = _with_bias((X - self.mu) / self.sd)
        self.w = np.linalg.solve((Z * sw[:, None]).T @ Z + self.l2 * np.eye(Z.shape[1]), (Z * sw[:, None]).T @ y)
        return self

    def predict(self, X):
        return _with_bias((np.atleast_2d(X) - self.mu) / self.sd) @ self.w


class _Constant:
    def __init__(self, p, n: float = 0.0):
        self.p, self.n = p, float(n)

    def predict(self, X):
        return np.full(len(np.atleast_2d(X)), self.p)


class EffectModel:
    def __init__(self, cc_names, hc_names, prim_rel: str, sc_names=(), prim_kind: str = "object-object"):
        self.cc, self.hc, self.prim_rel = list(cc_names), list(hc_names), prim_rel
        self.sc, self.prim_kind, self.parts = list(sc_names), prim_kind, []
        self._likely: dict = {}                       # most_likely's outcome per lifted neighbourhood
        self.set_classes({})

    @classmethod
    def for_relations(cls, R, prim_rel: str, classes: dict | None = None) -> "EffectModel":
        rel = prim_rel
        m = cls([r.name for r in R.cc], [r.name for r in R.hc], rel, sc_names=[r.name for r in R.sc],
                prim_kind=R.get(rel).kind)
        m.keys = {r.name: r.key_hash() for r in R}
        m.set_classes(classes or {})
        return m

    def set_classes(self, classes: dict) -> None:
        """The effect class of each relation (``effect_classes``; a relation without one is its own class)."""
        self.classes = {q: classes.get(q, q) for q in self.cc + self.hc + self.sc}
        self.cc_c = list(dict.fromkeys(self.classes[q] for q in self.cc))
        self.hc_c = list(dict.fromkeys(self.classes[q] for q in self.hc))

    def _feat(self, rels, poses, x, t, shapes) -> np.ndarray:
        """features() with the relations read as their effect classes."""
        rc = {(self.classes.get(q, q), u, v) for (q, u, v) in rels}
        return features(rc, poses, x, t, self.cc_c, self.hc_c, shapes, self.sc)

    def known(self, r: dict) -> set:
        """The relations a record knew as they mean now: those it read (``relations``) with the same identity tag
        (``rel_keys``: a relation redefined but holding on the same states keeps its tag)."""
        return {q for q in r["relations"] if r["rel_keys"].get(q) == self.keys.get(q)}

    # ---------------------------------------------------------------- fit
    def fit(self, recs: list[dict]) -> "EffectModel":
        """Success and duration, and relation effects, from play's executed calls and the dream's
        simulated ones (each weighted by its "weight")."""
        # every record counts, for the relations known when it was made: a relation discovered later is absent
        # from an older record's facts, which would read as false (its success features take the mean of the
        # records that knew it; its instances are left out of the relation tables)
        y = np.array([r["success"] for r in recs], float)
        X = self._impute(np.array([self.phi(r) for r in recs]), recs) if recs else None
        # a relabelled call's duration is the whole original call, not the time its relation took: unknown
        t = np.array([r["time"] if r.get("time_known", True) else np.nan for r in recs], float)
        sw = np.array([float(r.get("weight", 1.0)) for r in recs])
        self._data = (X, y, t, sw)                                 # refit when reality adds more (learn)
        self._fit_outcomes()
        # outcomes: (ok, back-off level, context) -> {lifted change: weight}
        tab = defaultdict(lambda: defaultdict(float))
        for r in recs:
            before = {tuple(i) for i in r["before"]}
            after = {tuple(i) for i in r["after"]}
            tgt = r["target"]
            w = float(r.get("weight", 1.0))
            sig = self._change(before, after, r["x"], tgt)
            for level, key in enumerate(self._contexts(before, r["x"], tgt)):
                tab[(bool(r["success"]), level, key)][sig] += w
        self.outcomes = {k: dict(v) for k, v in tab.items()}
        self.exclusive = exclusive_pairs([{tuple(i) for i in r[k]} for r in recs for k in ("before", "after")],
                                         self.classes)
        self.persist = {}                      # a plain dict: the models are pickled (play.write_models)
        for r in recs:
            self._count_persistence({tuple(i) for i in r["before"]}, {tuple(i) for i in r["after"]}, r["x"],
                                    r["target"], bool(r["success"]), float(r.get("weight", 1.0)), r.get("relations"))
        return self

    # ---------------------------------------------------------------- persistence (the frame, learned)
    def _count_persistence(self, before: set, after: set, x, t, ok: bool, w: float, known=None) -> None:
        """Whether each instance holding before the call still holds after it, by its relation's effect class and
        its bodies' roles, given the call's outcome kind: (ok, class, role u, role v) -> [weight held, weight]."""
        for (q, u, v) in before:
            if known is not None and q not in known:
                continue
            key = (self.classes.get(q, q), role(u, x, t), role(v, x, t))
            for k in ((ok,) + key, ("any",) + key):
                self.persist.setdefault(k, np.zeros(2))[:] += (w * ((q, u, v) in after), w)

    def learn_persistence(self, rels, rels2, x, t, ok: bool, weight: float = 1.0) -> None:
        """One real call's persistence evidence (bep.brain.model.WorldModel.observe)."""
        self._count_persistence({tuple(i) for i in rels}, {tuple(i) for i in rels2}, x, t, bool(ok), weight)

    def persistence(self, inst, x, t, ok: bool) -> float:
        """P(an instance holding before the call still holds after it): the rate for its class and roles given the
        outcome kind, backed off (PLAY['effect_backoff']) to the frame's default (it holds).  A failed call's rate is
        backed off through any outcome first; a successful call's is not: what failed calls knocked over says
        nothing about what a successful one leaves standing."""
        q, u, v = inst
        key = (self.classes.get(q, q), role(u, x, t), role(v, x, t))
        a, p = PLAY["effect_backoff"], 1.0
        for k in (((True,) + key,) if ok else (("any",) + key, (False,) + key)):
            kept, n = getattr(self, "persist", {}).get(k, (0.0, 0.0))
            p = (kept + a * p) / (n + a)
        return p

    # ---------------------------------------------------------------- outcomes (lifted operators)
    @staticmethod
    def _lift(inst, x, t) -> tuple:
        q, u, v = inst
        return (q, role(u, x, t), role(v, x, t))

    def _change(self, before: set, after: set, x, t) -> tuple:
        """A call's joint effect in roles: (made, broken).  The instances with X, T or the hand, and every change
        of a bystander one of those touched (its other relations, e.g. with the table); the rest is the frame."""
        core = ("X", "T", "hand")
        changed = before ^ after
        touched = {o for (q, u, v) in changed for o in (u, v)
                   if role(o, x, t) == "O" and {role(u, x, t), role(v, x, t)} & set(core)}
        keep = [i for i in changed if {role(i[1], x, t), role(i[2], x, t)} & set(core) or touched & {i[1], i[2]}]
        return (frozenset(self._lift(i, x, t) for i in keep if i in after),
                frozenset(self._lift(i, x, t) for i in keep if i in before))

    def _contexts(self, rels, x, t) -> tuple:
        """The back-off contexts of a call, finest first: the lifted relations around X, T and the hand (in effect
        classes); those of X and the hand only; none (the schema pooled)."""
        lit = {(self.classes.get(q, q), a, b) for (q, a, b) in (self._lift(i, x, t) for i in rels)
               if {a, b} & {"X", "T", "hand"}}
        return (frozenset(lit), frozenset(i for i in lit if "T" not in i[1:] and "O" not in i[1:]), frozenset())

    def _default(self, x, t, ok: bool) -> tuple:
        """The outcome without evidence: a failure changes nothing, a success makes the call's relation."""
        made = made_instance(self.prim_kind, self.prim_rel, x, t) if ok else None
        return (frozenset() if made is None else frozenset([self._lift(made, x, t)]), frozenset())

    def outcome_dist(self, rels, x, t, ok: bool) -> list[tuple]:
        """[(probability, (made, broken))] of the call's joint outcome given its kind (ok / failed), most likely
        first: counts in the finest context, backed off to coarser ones (PLAY['effect_backoff']); outcomes that
        cannot apply here (breaking a relation of X, T or the hand that does not hold, or making one that
        already holds) are left out."""
        rels = {tuple(i) for i in rels}
        a = PLAY["effect_backoff"]
        p = {self._default(x, t, ok): 1.0}
        for level, key in reversed(list(enumerate(self._contexts(rels, x, t)))):
            c = getattr(self, "outcomes", {}).get((bool(ok), level, key), {})
            n = sum(c.values())
            p = {s: (c.get(s, 0.0) + a * p.get(s, 0.0)) / (n + a) for s in set(c) | set(p)}
        here = {self._lift(i, x, t) for i in rels}
        fit = {s: v for s, v in p.items()
               if all(l in here for l in s[1] if "O" not in l[1:]) and not any(l in here for l in s[0] if "O" not in l[1:])}
        if not fit:
            return [(1.0, self._default(x, t, ok))]
        tot = sum(fit.values())
        return sorted(((v / tot, s) for s, v in fit.items()), key=lambda e: (-e[0], str(e[1])))

    def apply(self, rels, change: tuple, x, t) -> frozenset:
        """The relation graph after a lifted change: X, T, the hand and the table ground directly; a bystander
        role (O) matches every body other than X and T (a broken O relation: those it held for, which then take
        on the change's made O relations)."""
        made, broken = change
        tb = t if isinstance(t, str) and t != "spot" else TABLE      # T: the target body, or the table under a spot

        def ground(r, o=None):
            return {"X": x, "T": tb, "hand": HAND, "table": TABLE, "-": "", "O": o}[r]
        new, bound = set(map(tuple, rels)), set()
        for (q, a, b) in broken:
            if "O" in (a, b):
                for (qq, u, v) in list(new):
                    if qq == q and role(u, x, t) == a and role(v, x, t) == b:
                        new.discard((qq, u, v))
                        bound |= {o for o in (u, v) if role(o, x, t) == "O"}
            else:
                new.discard((q, ground(a), ground(b)))
        for (q, a, b) in made:
            if "O" in (a, b):
                if a == b:
                    continue
                for o in bound:
                    new.add((q, ground(a, o), ground(b, o)))
            else:
                new.add((q, ground(a), ground(b)))
        return frozenset(new)

    def _feature_names(self) -> list[list[str]]:
        """The relations each leading (relational) feature column is about (features(): states, contacts and grasps,
        a contact or grasp column covering its effect class's relations)."""
        members = defaultdict(list)
        for q, c in self.classes.items():
            members[c].append(q)
        return [[s] for s in self.sc for _ in range(3)] + [members[c] for c in self.cc_c for _ in range(6)] + \
            [members[c] for c in self.hc_c for _ in range(2)]

    def _impute(self, X: np.ndarray, recs: list[dict]) -> np.ndarray:
        """Relational features of relations a record did not know yet: the mean over the records that knew them."""
        X = np.array(X, float)
        kn = [self.known(r) for r in recs]
        for j, qs in enumerate(self._feature_names()):
            known = np.array([all(q in k for q in qs) for k in kn])
            if known.any() and not known.all():
                X[~known, j] = X[known, j].mean()
        return X

    def fit_success(self, X, y, sw) -> None:
        """Fit the success predictor from features, outcome labels and sample weights."""
        if len(set(y)) == 2:
            self.success = Logistic().fit(X[:, :self.nrel], y, sw)
        else:   # Laplace-smoothed base rate: a primitive seen only succeeding (or failing) is not certain of it
            self.success = _Constant(float((np.sum(sw * y) + 1.0) / (np.sum(sw) + 2.0)) if len(y) else 0.5,
                                     float(np.sum(sw)))

    def _fit_outcomes(self) -> None:
        """Success probability and duration from the calls fitted on (plus real calls, ``learn``)."""
        X, y, t, sw = self._data
        self.fit_success(X, y, sw)
        timed = np.isfinite(t)
        ok, bad = (y > 0) & timed, (y <= 0) & timed
        self.duration = Ridge(3.0).fit(X[ok], t[ok], sw[ok]) if ok.sum() > 5 else None
        self.t_fail = float(np.average(t[bad], weights=sw[bad])) if bad.any() else EXEC["timeout_s"]
        self.t_mean = float(np.average(t[ok], weights=sw[ok])) if ok.any() else EXEC["timeout_s"] / 2
        self.t_range = (float(t[ok].min()), float(t[ok].max())) if ok.any() else (0.0, EXEC["timeout_s"])

    def learn(self, rels, poses, x, t, success: bool, duration: float, weight: float = 1.0) -> None:
        """One real call (the model learns from real experience): appended with ``weight`` and the
        success / duration models refit, so the lesson carries over to every state with similar features
        (e.g. "placing a body that is not held fails")."""
        f = self._feat(rels, poses, x, t, self.shapes)
        X, y, tt, sw = self._data
        X = f[None] if X is None or not len(X) else np.vstack([X, f])
        self._data = (X, np.r_[y, float(success)], np.r_[tt, float(duration)], np.r_[sw, float(weight)])
        self._fit_outcomes()

    def set_shapes(self, shapes: dict, parts=()) -> "EffectModel":
        """Shapes of the bodies of the world the model is used in (name -> objects.Shape), and which of
        them are moving parts."""
        self.shapes, self.parts = dict(shapes), list(parts)
        return self

    def p_var(self, phi) -> float:
        """What the success model does not know yet at a call (its epistemic variance of P(success)): the Laplace
        posterior variance of the logit carried to the probability, p (1 - p) squared times it; with one outcome
        seen so far, the Beta posterior's variance."""
        m = self.success
        if isinstance(m, Logistic):
            p = float(m.predict(phi)[0])
            return float((p * (1 - p)) ** 2 * m.logit_var(phi)[0])
        a, n = m.p * (m.n + 2.0), m.n + 2.0
        return float(a * (n - a) / (n * n * (n + 1.0)))

    def phi_now(self, rels, poses, x, t) -> np.ndarray:
        """Success-model input (the relational features) of a call from the given state, as a 1-row matrix."""
        return self._feat(rels, poses, x, t, self.shapes)[None, :self.nrel]

    def phi(self, r) -> np.ndarray:
        return self._feat({tuple(i) for i in r["before"]}, r["pose_before"], r["x"], r["target"], record_shapes(r))

    # ------------------------------------------------------------ predict
    @property
    def nrel(self) -> int:
        """Number of leading relational features (roles of X and the target in the relations): success is
        predicted from these only, which transfer across numbers and layouts of bodies; geometry is left to
        the primitives' own fields (time, coverage)."""
        return 3 * len(self.sc) + 6 * len(self.cc_c) + 2 * len(self.hc_c)

    def rel_features(self, rels, calls) -> np.ndarray:
        """The relational features (the first ``nrel`` columns of features()) of several calls from one state, one
        row per call (X, target body or None): read once per body from the state, gathered per call."""
        rc = {(self.classes.get(q, q), u, v) for (q, u, v) in rels}
        idx = {b: k for k, b in enumerate(dict.fromkeys(b for c in calls for b in c if b is not None))}
        nb = len(idx) + 1                                        # the last row: no target body
        si, ci, hi = ({q: j for j, q in enumerate(n)} for n in (self.sc, self.cc_c, self.hc_c))
        SC, CC = np.zeros((nb, len(si), 2)), np.zeros((nb, len(ci), 3))
        HC, tot = np.zeros((nb, len(hi), 2)), np.zeros(len(hi))
        for q, u, v in rc:
            if q in ci:
                j = ci[q]
                if v in idx:
                    CC[idx[v], j, 0] += 1                        # r(., b)
                if u in idx:
                    CC[idx[u], j, 2 if v == TABLE else 1] += 1   # r(b, table) / r(b, body)
                    SC[idx[u], :, 1] += [(s, v, "") in rc for s in si]     # the states of what b rests on / in
            elif q in hi:
                tot[hi[q]] += 1
                if v in idx:
                    HC[idx[v], hi[q], 0] += u == HAND            # g(hand, b)
                    HC[idx[v], hi[q], 1] += 1
            elif q in si and u in idx and v == "":
                SC[idx[u], si[q], 0] = 1
        HC[:, :, 1] = tot > HC[:, :, 1]                          # a g instance on another body
        X = np.array([idx[x] for x, _ in calls], int)
        T = np.array([idx[t] if t is not None else nb - 1 for _, t in calls], int)
        f_sc = np.stack([SC[X, :, 0], SC[T, :, 0], SC[X, :, 1]], axis=2)
        f_cc = np.stack([CC[X, :, 0], CC[X, :, 1], CC[T, :, 0], CC[T, :, 1], CC[X, :, 2], CC[T, :, 2]], axis=2)
        f_hc = HC[X]
        return np.hstack([f.reshape(len(calls), -1) for f in (f_sc, f_cc, f_hc)])

    def p_ok(self, F) -> np.ndarray:
        """Success probabilities of calls from their relational features (``rel_features``)."""
        return self.success.predict(F)

    def time_offset(self, poses, x, t) -> float:
        """The duration model's geometric term of a call (its features beyond the relational ones, read from the
        bodies' poses) plus the intercept; ``time_ok`` adds the relational term of the state the call starts from."""
        d, n = self.duration, self.nrel
        if d is None:
            return 0.0
        g = self._feat((), poses, x, t, self.shapes)[n:]
        return float(((g - d.mu[n:]) / d.sd[n:]) @ d.w[n:-1] + d.w[-1])

    def time_ok(self, F, offset) -> np.ndarray:
        """Expected durations of successful calls from their relational features F and geometric terms ``offset``,
        kept within the durations of the successful calls fitted on."""
        d, n = self.duration, self.nrel
        if d is None:
            return np.full(len(F), self.t_mean)
        return np.clip(((F - d.mu[:n]) / d.sd[:n]) @ d.w[:n] + offset, *self.t_range)

    def most_likely(self, rels, x, t, ok: bool) -> frozenset:
        """The most likely relation graph after the call, given its outcome kind (outcome_dist, applied), without
        the instances unlikely to persist through it (persistence).  The outcome depends on the instances of X, T
        and the hand only (in roles): it is memoised on those."""
        kind = 0 if t is None else 1 if isinstance(t, str) and t != "spot" else 2      # no target, a body, a spot
        near = {x, HAND, (x, t, TABLE)[kind]}
        core = frozenset(self._lift(i, x, t) for i in rels if i[1] in near or i[2] in near)
        key = (bool(ok), kind, core)
        change = self._likely.get(key)
        if change is None:
            change = self._likely[key] = self.outcome_dist(rels, x, t, ok)[0][1]
        out = self.apply(rels, change, x, t)
        # the frame: an instance the change leaves alone stays only if such instances persist through the call
        # (e.g. a body resting on X when X is grasped)
        drop = {i for i in map(tuple, rels) if i in out and self.persistence(i, x, t, ok) < 0.5}
        # an instance the call made replaces the old ones never seen together with such an instance (exclusive)
        made = out - frozenset(map(tuple, rels))
        drop |= {i for i in out - made for j in made if self.excludes(i, j)}
        return out - drop if drop else out

    def excludes(self, a, b) -> bool:
        """Whether instances a and b were never seen holding together while sharing a body in the same slot
        (exclusive_pairs), e.g. one body resting on two others."""
        ex = getattr(self, "exclusive", None)
        if not ex:
            return False
        c = self.classes.get
        return ((a[1] == b[1] and a[2] != b[2] and (c(a[0], a[0]), c(b[0], b[0]), "subject") in ex) or
                (a[2] == b[2] and a[1] != b[1] and (c(a[0], a[0]), c(b[0], b[0]), "object") in ex))


def exclusive_pairs(graphs: list, classes: dict) -> set:
    """Pairs of relation classes whose instances are never seen together sharing a body in the same slot (one
    body the subject of both with different objects, or the object of both with different subjects), though each
    is seen often: {(class a, class b, "subject" | "object")}.  Learned from the relation graphs of the records:
    a body has both in fewer than PLAY['exclusive_max'] of the bodies (over the graphs) that have the rarer of the
    two in that slot, with at least PLAY['exclusive_min'] such bodies."""
    seen = defaultdict(float)                  # (class, slot) -> bodies (over the graphs) with an instance there
    both = defaultdict(float)                  # (class a, class b, slot) -> bodies with both
    for g in graphs:
        slots = defaultdict(list)              # (body, slot) -> [(class, other body)]
        for (q, u, v) in g:
            if v:
                slots[(u, "subject")].append((classes.get(q, q), v))
                slots[(v, "object")].append((classes.get(q, q), u))
        for (_, slot), lst in slots.items():
            has, pairs = set(), set()
            for (a, o) in lst:
                has.add((a, slot))
                for (b, o2) in lst:
                    if o2 != o:
                        pairs.add((a, b, slot))
            for k in has:
                seen[k] += 1
            for k in pairs:
                both[k] += 1
    out = set()
    names = {a for a, _ in seen}
    for slot in ("subject", "object"):
        for a in names:
            for b in names:
                n = min(seen.get((a, slot), 0.0), seen.get((b, slot), 0.0))
                if n >= PLAY["exclusive_min"] and both.get((a, b, slot), 0.0) < PLAY["exclusive_max"] * n:
                    out.add((a, b, slot))
    return out


def record_shapes(r) -> dict:
    """name -> objects.Shape of a play record's bodies (free shapes and moving parts)."""
    return {n: kind_shape(r.get("shapes", {}).get(n, "cube")) for n in r["objects"]}


def effect_classes(recs: list[dict], R) -> dict:
    """Relations grouped by what they do, not by their geometry: relation -> effect class (a name joining its
    members).  Each contact (and each grasp) relation gets statistics from play's records, per primitive, outcome
    and role pair of its instances: how often an instance holds after the call (given whether it held before),
    and how often a call succeeds with the instance holding before it.  Relations of a kind are merged
    (agglomerative, closest first) while no statistic they share, with PLAY['effect_merge_n'] weight of calls
    behind it on both sides, differs by more than PLAY['effect_merge_z'] standard errors: the same until shown
    different, so a face pair play rarely met borrows the data of those it behaves like."""
    z_max, n_min = PLAY["effect_merge_z"], PLAY["effect_merge_n"]
    groups = [[r.name for r in R.cc], [r.name for r in R.hc]]
    names = set(groups[0]) | set(groups[1])
    stats = {q: defaultdict(lambda: np.zeros(2)) for q in names}
    for r in recs:
        w, ok, x, t = float(r.get("weight", 1.0)), bool(r["success"]), r["x"], r["target"]
        before, after = {tuple(i) for i in r["before"]}, {tuple(i) for i in r["after"]}
        known = set(r["relations"])
        for (q, u, v) in candidate_instances(r["objects"], groups[0], groups[1]):
            if q not in known:
                continue
            inst = (q, u, v)
            ru, rv = role(u, x, t), role(v, x, t)
            stats[q][(r["primitive"], ok, inst in before, ru, rv)] += (w * (inst in after), w)
            if inst in before:
                stats[q][(r["primitive"], "context", ru, rv)] += (w * ok, w)

    def z(a, b) -> float:
        out = 0.0
        for k in set(a) & set(b):
            (ca, na), (cb, nb) = a[k], b[k]
            if na < n_min or nb < n_min:
                continue
            p = (ca + cb + 1.0) / (na + nb + 2.0)
            se = np.sqrt(p * (1 - p) * (1.0 / na + 1.0 / nb))
            out = max(out, abs((ca + 0.5) / (na + 1.0) - (cb + 0.5) / (nb + 1.0)) / se)
        return out
    out = {}
    for group in groups:
        cl = [([q], stats[q]) for q in sorted(group)]
        while len(cl) > 1:
            d, i, j = min((z(cl[i][1], cl[j][1]), i, j) for i in range(len(cl)) for j in range(i + 1, len(cl)))
            if d > z_max:
                break
            merged = defaultdict(lambda: np.zeros(2))
            for st in (cl[i][1], cl[j][1]):
                for k, v in st.items():
                    merged[k] += v
            cl[i] = (cl[i][0] + cl[j][0], merged)
            del cl[j]
        for members, _ in cl:
            for q in members:
                out[q] = "+".join(sorted(members))
    return out


def load(path) -> list[dict]:
    """The records of a play.jsonl (or mind.jsonl)."""
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]

