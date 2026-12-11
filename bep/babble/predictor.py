"""The event predictor (a cerebellum-like internal model, Wolpert, Miall & Kawato 1998): from the settled state
before a babbling command (contact flags, X relative to Y, the pinch point relative to X) and the command's class,
the probability of each kept event key (bep.babble.events).  It is fitted at sleep.  During an epoch, a babble
block's competence is how well it predicted the block's events (exp of minus the mean cross-entropy per event):
babbling where effects are still surprising has learning progress.
"""
from __future__ import annotations

import numpy as np

from .events import key_table

CLASSES = ("move-up", "move-down", "move-flat", "move-none", "close", "open", "retract")


# ------------------------------------------------------------------ the event predictor
def predictor_inputs(rows) -> np.ndarray:
    from ..world.objects import VIEW_S
    from ..world.relations import cc_features, hc_features
    f0 = np.asarray(rows["f0"])
    onehot = [np.eye(3)[np.clip(f0[:, 0], 0, 2)], f0[:, 1:]]
    cmd = np.array([[c == k for k in CLASSES] for c in rows["cmdc"]], float)
    v = rows["v_pre"]
    p = np.clip(cc_features(v, VIEW_S, "AB")["p"], -3, 3)
    h = np.clip(hc_features(v, VIEW_S, rotation=False)["p"], -3, 3)
    return np.concatenate([*onehot, cmd, p, h], axis=1).astype(np.float32)


class EventPredictor:
    def __init__(self):
        self.keys: list[str] = []
        self.st = None

    def fit(self, ev, steps: int = 300) -> dict:
        import torch
        torch.set_num_threads(8)
        R = ev.rows
        self.keys = [t["key"] for t in key_table(ev) if t["kept"]]
        if not self.keys:
            return {"fitted": False}
        X = predictor_inputs(R)
        Y = np.array([[k in fk for k in self.keys] for fk in R["factors"]], np.float32)
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-3
        Xt, Yt = torch.tensor((X - self.mu) / self.sd), torch.tensor(Y)
        d, h, K = X.shape[1], 64, len(self.keys)
        net = torch.nn.Sequential(torch.nn.Linear(d, h), torch.nn.ReLU(), torch.nn.Linear(h, K))
        opt = torch.optim.Adam(net.parameters(), lr=3e-3)
        rng = np.random.default_rng(0)
        for _ in range(steps):
            i = torch.tensor(rng.integers(len(Y), size=min(4096, len(Y))))
            loss = torch.nn.functional.binary_cross_entropy_with_logits(net(Xt[i]), Yt[i])
            opt.zero_grad()
            loss.backward()
            opt.step()
        self.st = [p.detach().numpy() for p in net.parameters()]
        return {"fitted": True, "keys": len(self.keys), "surprise": round(self.surprise(R), 4)}

    def logits(self, X):
        W1, b1, W2, b2 = self.st
        h = np.maximum(((X - self.mu) / self.sd) @ W1.T + b1, 0)
        return h @ W2.T + b2

    def surprise(self, rows, start: int = 0) -> float:
        """Mean cross-entropy per event (summed over the keys) of rows[start:]."""
        sub = rows.select(slice(start, None))
        if not len(sub["f0"]):
            return 0.0
        z = self.logits(predictor_inputs(sub))
        Y = np.array([[k in fk for k in self.keys] for fk in sub["factors"]], float)
        bce = np.logaddexp(0, z) - Y * z
        return float(bce.sum(1).mean())


class PredictorExtension:
    """Sleep: fit the event predictor; babble's competence from it (bep.learn)."""

    def __init__(self):
        self.predictor = EventPredictor()

    def sleep(self, loop) -> dict:
        first = self.predictor.st is None
        info = self.predictor.fit(loop.events) if len(loop.events) else {"fitted": False}
        if first and info.get("fitted"):
            loop.arbiter.hist["babble"] = []          # babble's competence changes measure: start its history again
        return {"event_predictor": info}

    def babble_competence(self, ev, start: int):
        if self.predictor.st is None:
            return None
        return float(np.exp(-self.predictor.surprise(ev.rows, start)))

    def activities(self, loop) -> list:
        return []
