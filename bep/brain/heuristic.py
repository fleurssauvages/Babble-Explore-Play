"""A learned, factored cost-to-go for the brain's search: how long until each unmet goal literal holds.

The search over relation graphs (bep.brain.brain) ranks a state by its cost so far plus a heuristic.  Without
one, every unmet goal literal costs BRAIN['goal_weight_s'] seconds.  Here that per-literal cost is learned from
the chains of calls play executed (play.jsonl), and the heuristic is the sum over the goal's unmet
literals: a learned, context-aware version of the additive heuristic of classical planning.

* A literal is an instance to make (a required instance that does not hold) or to break (a forbidden one that
  holds, or a grip while the goal wants the hand free).
* It is read from the state in its own frame: its relation and mode, and every instance of the state in role
  form relative to the literal's bodies (``r0(O,X)``: another body on the literal's first body, X; T its second
  body; hand the hand).  So one term looks at a literal and its relational neighbourhood only, and a cost learned
  with two bodies applies to each literal of a scene with many.  Role literals never seen in training are
  ignored (the model uses what the data supports).
* Targets: along each recorded chain, from every state, the time spent until the literal first holds (to make)
  or first stops holding (to break), counting failed calls; literals the chain never reaches are left out.
  Random play reaches a literal by detours too, so the costs are fitted with an expectile loss of level
  BRAIN['h_expectile'] < 1/2: the model estimates the shorter ways of reaching it, not the average detour.
* A small MLP (torch at fit time, numpy at search time) with a softplus output (a cost is positive).

The heuristic is fitted from scratch at every sleep (``HeuristicExtension``: after the dream, saved in heuristic.pkl
with the schemas as lifted operators, bep.brain.regression), and a solve loads it (``load_heuristic``).  It is not
admissible: it guides the search, which still checks every plan step with
the effect models.
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np

from ..config import BRAIN, HAND
from ..play.effect import candidate_instances, role


def _frame(inst) -> tuple:
    """(X, T) of a literal: its first and second body (a hand-object literal: the body; a state literal: the part)."""
    q, u, v = inst
    if u == HAND:
        return v, None
    return u, (v or None)


def literal_keys(state, inst, mode: str) -> dict:
    """The features of one literal in a state: its relation and mode, and the state's instances in role form."""
    x, t = _frame(inst)
    out = defaultdict(float)
    out[f"{mode}:{inst[0]}"] = 1.0
    for q, u, v in state:
        out[f"{q}({role(u, x, t)},{role(v, x, t)})"] += 1.0
    return out


def chains(recs: list[dict]) -> list[list[dict]]:
    """The recorded chains of executed calls (play's episodes), each in its order."""
    by = defaultdict(list)
    for r in recs:
        if r["source"] == "executed":
            by[(r["epoch"], r["episode"])].append(r)
    return [sorted(c, key=lambda r: r["step"]) for c in by.values()]


def training_rows(recs: list[dict], R) -> list[tuple[dict, float, float]]:
    """(features, seconds until the literal is made or broken, weight) along every chain (weight: the chain's
    records' least weight); literals and features over the relations of R."""
    names = {r.name for r in R}
    cc, hc, sc = ([r.name for r in rs] for rs in (R.cc, R.hc, R.sc))
    rows = []
    for c in chains(recs):
        before = [{tuple(i) for i in r["before"] if i[0] in names} for r in c]
        times = np.cumsum([0.0] + [float(r["time"]) for r in c])
        w = min(float(r.get("weight", 1.0)) for r in c)
        insts = candidate_instances(c[0]["objects"], cc, hc, sc, c[0].get("parts", []))
        after = [{tuple(i) for i in r["after"]} for r in c]
        B = np.array([[i in s for i in insts] for s in before])                       # (calls, literals)
        A = np.array([[i in s for i in insts] for s in after])
        for i, s in enumerate(before):
            change = A[i:] != B[i]                    # where each literal first stops being as it was at call i
            first = change.argmax(0)
            for m in np.flatnonzero(change.any(0)):
                rows.append((literal_keys(s, insts[m], "break" if B[i, m] else "make"),
                             float(times[i + first[m] + 1] - times[i]), w))
    return rows


class LiteralCost:
    """The learned cost of one literal in a state (seconds), and the heuristic of a goal (their sum)."""

    def fit(self, recs: list[dict], R, seed: int = 0) -> "LiteralCost":
        import torch
        rows = training_rows(recs, R)
        self.n_rows, self.loss, self.W, self._cache = len(rows), float("nan"), None, {}
        self.known = {k for f, *_ in rows for k in f if ":" in k}     # (mode, relation) pairs seen in training
        self.keys = sorted({k for f, *_ in rows for k in f})
        if not rows:
            return self
        col = {k: j for j, k in enumerate(self.keys)}
        X = np.zeros((len(rows), len(self.keys)))
        for n, (f, *_) in enumerate(rows):
            for k, v in f.items():
                X[n, col[k]] = v
        y = np.array([c for _, c, _ in rows])
        wt = torch.tensor([w for *_, w in rows], dtype=torch.float32)
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-6
        torch.manual_seed(seed)
        Xt = torch.tensor((X - self.mu) / self.sd, dtype=torch.float32)
        yt = torch.tensor(y, dtype=torch.float32)
        h = BRAIN["h_hidden"]
        net = torch.nn.Sequential(torch.nn.Linear(X.shape[1], h), torch.nn.ReLU(), torch.nn.Linear(h, 1))
        opt = torch.optim.Adam(net.parameters(), lr=1e-2, weight_decay=1e-4)
        tau = BRAIN["h_expectile"]
        for _ in range(BRAIN["h_steps"]):
            pred = torch.nn.functional.softplus(net(Xt)[:, 0])
            e = yt - pred
            loss = (wt * torch.where(e > 0, tau, 1 - tau) * e * e).sum() / wt.sum()
            opt.zero_grad()
            loss.backward()
            opt.step()
        self.loss = float(loss.item())
        self.W = [p.detach().numpy().astype(float) for p in net.parameters()]
        self._col = col
        return self

    def __call__(self, goal, state: frozenset) -> float:
        """The heuristic: the sum of the unmet literals' costs (BRAIN['goal_weight_s'] for a literal whose relation
        and mode training never saw), the literals not costed before in one forward pass."""
        lits = [(i, "make") for i in goal.require if i not in state] + [(i, "break") for i in goal.forbid if i in state]
        lits += [(i, "break") for i in state if i[0] in goal.hc]
        h, todo = 0.0, []
        for inst, mode in lits:
            if self.W is None or f"{mode}:{inst[0]}" not in self.known:
                h += BRAIN["goal_weight_s"]
            elif (state, inst, mode) in self._cache:
                h += self._cache[(state, inst, mode)]
            else:
                todo.append((inst, mode))
        if todo:
            x = np.zeros((len(todo), len(self.keys)))
            for n, (inst, mode) in enumerate(todo):
                for k, v in literal_keys(state, inst, mode).items():
                    j = self._col.get(k)
                    if j is not None:
                        x[n, j] = v
            W1, b1, W2, b2 = self.W
            z = np.logaddexp(0.0, np.maximum(((x - self.mu) / self.sd) @ W1.T + b1, 0.0) @ W2.T + b2)[:, 0]
            for (inst, mode), c in zip(todo, z):
                self._cache[(state, inst, mode)] = float(c)
            h += float(z.sum())
        return h

    def report(self) -> dict:
        return {"rows": self.n_rows, "features": len(self.keys), "loss": round(self.loss, 3)}


# ------------------------------------------------------------------ fitted at sleep, loaded by solve
def fit_heuristic(recs: list[dict], R, seed: int = 0) -> dict:
    """The learned literal costs and the schemas as lifted operators, from the run's records."""
    from .regression import Regression
    return {"literal": LiteralCost().fit(recs, R, seed=seed), "regression": Regression().fit(recs, R)}


def save_heuristic(h: dict, path) -> None:
    import pickle
    from pathlib import Path
    path = Path(path)
    tmp = path.with_suffix(".tmp")
    with open(tmp, "wb") as f:
        pickle.dump(h, f)
    tmp.replace(path)


def load_heuristic(path) -> dict | None:
    """heuristic.pkl as the last sleep wrote it (cached per file version in a worker); None when absent."""
    import pickle
    from pathlib import Path
    from ..workers import CACHE
    path = Path(path)
    if not path.exists():
        return None
    key = (str(path), path.stat().st_mtime_ns)
    if CACHE.get("heuristic_key") != key:
        with open(path, "rb") as f:
            CACHE["heuristic"], CACHE["heuristic_key"] = pickle.load(f), key
    return CACHE["heuristic"]


class HeuristicExtension:
    """Sleep: fit the heuristic on the run's records (after the dream) and write heuristic.pkl."""

    def sleep(self, loop) -> dict:
        if not loop.player.history:
            return {}
        h = fit_heuristic(loop.player.fit_records(), loop.R_all, seed=loop.seed)
        save_heuristic(h, loop.out / "heuristic.pkl")
        return {"heuristic": h["literal"].report()}
