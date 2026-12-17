"""Sleep's cognitive map: one learned temporal distance d(s, g) for every schema, and Phi from it.

    d(s, g) = || a(s) - a(g) ||_2 + max_j relu(b_j(g) - b_j(s))           (a quasimetric: the MRN head)

where (a, b) = f(feat(z)) is a small MLP (2 x QMAP['hidden']), one per member of an ensemble of
QMAP['ensemble'] trained together.  The symmetric part measures how far two states are, the asymmetric part
what must be gained to go from s to g (lifting is not dropping); both satisfy the triangle inequality, so d
does too.

Inputs are the relational state z only, no mode bitmask: feat(z) = z in the fixed object-unit metric plus two
signed distances read from z itself (the pinch point to X's box, X's box to Y's), so that approaching a body
and touching it are continuous in the input.

Training (at sleep, warm-started from the previous epoch's weights), on every schema's archive:
* labels: the schema's Dijkstra time-to-goal of every node and trajectory sample, L_i ~ Phi_k(z_i) =
  softmin over the schema's goal states g of d(z_i, g)  (Huber);
* trajectory upper bounds: d(z_t, z_t') <= t' - t along every validated motion;
* execution upper bounds: Phi_k(z) <= the time left until the goal held, at the states of the last
  QMAP['trace_s'] of every successful call of play and the dream (bep.motor.hog_motor.CallTrace): where the
  executors actually pass near the goal, which the explored graphs cover thinly (a hinge: a slow execution
  never raises Phi);
* the labels' Huber term is weighted by 1 / (L + QMAP['rel_c']) (normalised): an error near the goal costs
  more than the same error far from it (near the goal it is a wrong direction, far from it a small share);
* triangle lower bounds: d(z_i, z_j) >= L_i - L_j for random pairs of the same schema (Phi_k(z_i) <=
  d(z_i, z_j) + Phi_k(z_j));
* the bodies' yaw symmetries: every sample also stands for its symmetric images (bep.explore.field);
* bootstrap: each network of the ensemble weighs the samples by its own random counts, so their spread grows
  where the data is thin, and Phi = mean + QMAP['uncertainty'] x spread makes unfamiliar states look costly
  (a state the graphs never reached is not a shortcut).

Calibration: at every sleep the map is scored on held-out nodes (the same nodes at every sleep, split before
the symmetric images; rank correlation with the time-to-goal labels outside the goal mode), reported in
epochs.jsonl.

``NetField`` replaces the field of every schema the map has goal states for (wrap_library): same interface as
bep.explore.field.ModeField (the validated graph is kept for hops and coverage), with Phi_k from the map outside
the goal mode (Phi is 0 in the goal mode).  Native rollouts get the network through bep.motor.native.bridge
(``net_spec``: the ensemble mean).
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from .field import ModeField, symmetry_images
from .primitive import W as W_FIXED
from ..world.relations import ZDIM
from ..config import QMAP

FEAT = ZDIM + 2


def feat(z: np.ndarray) -> np.ndarray:
    """(..., FEAT) map inputs: z in the fixed metric, + signed distance of the pinch point to X's box and of X's box
    to Y's (object units: max coordinate - 1)."""
    z = np.asarray(z, float)
    s_hand = np.abs(z[..., 5:8]).max(-1, keepdims=True) - 1.0
    s_xy = np.abs(z[..., 0:3]).max(-1, keepdims=True) - 1.0
    return np.concatenate([z * W_FIXED, s_hand, s_xy], axis=-1)


# ------------------------------------------------------------------ the network (torch)
def _torch():
    import torch
    return torch


class Net:
    """E encoders FEAT -> h -> h -> 2k, as grouped weights (one batched matmul per layer)."""

    def __init__(self, E: int, h: int, k: int, seed: int = 0):
        torch = _torch()
        g = torch.Generator().manual_seed(seed)

        def layer(i, o):
            w = torch.randn(E, i, o, generator=g) * (2.0 / i) ** 0.5
            return w.requires_grad_(), torch.zeros(E, 1, o, requires_grad=True)
        self.E, self.h, self.k = E, h, k
        self.W1, self.b1 = layer(FEAT, h)
        self.W2, self.b2 = layer(h, h)
        self.W3, self.b3 = layer(h, 2 * k)
        self.mu = torch.zeros(FEAT)
        self.sd = torch.ones(FEAT)

    def params(self):
        return [self.W1, self.b1, self.W2, self.b2, self.W3, self.b3]

    def dist(self, es, eg):
        """Quasimetric between embeddings es (E, N, 2k) and eg (E, N, 2k) -> (E, N)."""
        torch = _torch()
        k = self.k
        sym = torch.sqrt(((es[..., :k] - eg[..., :k]) ** 2).sum(-1) + 1e-8)
        asym = torch.relu(eg[..., k:] - es[..., k:]).max(-1).values
        return sym + asym

    def state(self) -> dict:
        return {k: getattr(self, k).detach().numpy() for k in ("W1", "b1", "W2", "b2", "W3", "b3", "mu", "sd")}

    def load(self, st: dict) -> None:
        torch = _torch()
        for k in ("W1", "b1", "W2", "b2", "W3", "b3"):
            setattr(self, k, torch.tensor(st[k], dtype=torch.float32).requires_grad_())
        self.mu, self.sd = torch.tensor(st["mu"], dtype=torch.float32), torch.tensor(st["sd"], dtype=torch.float32)


class FrozenNet:
    """A trained network's weights as numpy arrays only (Net's ``state`` without torch): what evaluating the map
    needs (np_embed, NetField, the native code).  Loading the map this way keeps torch (~180 MB per process) out
    of the pool's workers."""

    def __init__(self, st: dict):
        self.st = {key: np.asarray(v, np.float32) for key, v in st.items()}

    def state(self) -> dict:
        return self.st


# numpy forward (fields and checks; mirrors the native code)
def np_embed(st: dict, x: np.ndarray) -> np.ndarray:
    x = (x - st["mu"]) / st["sd"]
    h = np.maximum(np.einsum("ni,eio->eno", x, st["W1"]) + st["b1"], 0.0)
    h = np.maximum(np.einsum("eni,eio->eno", h, st["W2"]) + st["b2"], 0.0)
    return np.einsum("eni,eio->eno", h, st["W3"]) + st["b3"]


def np_phi(st: dict, goals: np.ndarray, z: np.ndarray, tau: float) -> tuple[np.ndarray, np.ndarray]:
    """(mean, std over the ensemble) of softmin_g d(z, g); goals: (E, G, 2k) embeddings."""
    k = st["W3"].shape[-1] // 2
    e = np_embed(st, feat(z))                                         # (E, N, 2k)
    sym = np.sqrt(((e[:, :, None, :k] - goals[:, None, :, :k]) ** 2).sum(-1) + 1e-8)
    asym = np.maximum(goals[:, None, :, k:] - e[:, :, None, k:], 0.0).max(-1)
    d = sym + asym                                                    # (E, N, G)
    dmin = d.min(-1, keepdims=True)
    v = dmin[..., 0] - tau * np.log(np.exp(-(d - dmin) / tau).sum(-1))
    return v.mean(0), v.std(0)


# ------------------------------------------------------------------ data from the archives
def _farthest(Z: np.ndarray, n: int) -> np.ndarray:
    """Farthest-point subsample (indices) of goal states."""
    if len(Z) <= n:
        return np.arange(len(Z))
    X = feat(Z)
    pick = [0]
    d = np.abs(X - X[0]).sum(1)
    for _ in range(n - 1):
        j = int(np.argmax(d))
        pick.append(j)
        d = np.minimum(d, np.abs(X - X[j]).sum(1))
    return np.array(pick)


def schema_data(archive, prim, traces=None) -> dict | None:
    """Labelled samples, goal states and trajectory pairs of one schema's archive (with symmetric images), and
    ``traces`` (Z, L): states of executed calls with the time left until their goal held (upper bounds)."""
    Z, M, L = archive.samples()
    ok = np.isfinite(L) & (M >= 0)
    if ok.sum() < 20:
        return None
    # held out by node (a node and the trajectory samples leading to it), before the symmetric images, and the
    # same nodes at every sleep (a hash of the node's state: the warm-started map has never fit them)
    # (a small graph holds out a larger share, up to QMAP['holdout_max'], so that its map can be judged at all; as
    # the graph grows the share falls and held nodes join the training set, never the reverse)
    n_judged = int((ok & (M != int(prim.goal_mode))).sum())
    frac = float(np.clip(QMAP["held_min"] / max(n_judged, 1), QMAP["holdout"], QMAP["holdout_max"]))
    hn = np.array([_unit_hash(nd.z) < frac for nd in archive.nodes], bool)
    node_of = np.concatenate([np.arange(len(archive.nodes)), np.asarray(archive.sT, int)]).astype(int)
    held = hn[node_of] if len(hn) else np.zeros(len(L), bool)
    tr = ok & ~held
    hs = ok & held & (M != int(prim.goal_mode))           # scored outside the goal mode (Phi is 0 there)
    if tr.sum() < 20:
        return None
    Zi, src = symmetry_images(Z[tr], prim)
    Li = L[tr][src]
    if len(Li) > QMAP["max_samples"]:                     # long runs: a random subset per fit
        keep = np.random.default_rng(len(Li)).choice(len(Li), QMAP["max_samples"], replace=False)
        Zi, Li = Zi[keep], Li[keep]
    goal_nodes = [nd for nd in archive.nodes if nd.goal]
    if not goal_nodes:
        return None
    Gi, _ = symmetry_images(np.array([nd.z for nd in goal_nodes]).reshape(-1, ZDIM), prim)
    G = Gi[_farthest(Gi, QMAP["goals"])]
    # consecutive trajectory samples of the same validated motion: d(z_t, z_t+1) <= dt
    sZ, sT, sR = np.array(archive.sZ).reshape(-1, ZDIM), np.array(archive.sT), np.array(archive.sR)
    pairs = np.zeros((0, 2, ZDIM)), np.zeros(0)
    if len(sZ) > 1:
        s_held = held[len(archive.nodes):]                # (the held nodes' motions are not trained on)
        dR = sR[:-1] - sR[1:]
        i = np.flatnonzero((sT[1:] == sT[:-1]) & (dR > 0) & (dR < 0.5) & ~s_held[:-1])
        pairs = np.stack([sZ[i], sZ[i + 1]], axis=1), dR[i]
    U, LU = np.zeros((0, ZDIM)), np.zeros(0)
    if traces is not None and len(traces[1]):
        U, src = symmetry_images(np.asarray(traces[0], float).reshape(-1, ZDIM), prim)
        LU = np.asarray(traces[1], float)[src]
    return {"Z": Zi, "L": Li, "G": G, "P": pairs[0], "dP": pairs[1], "U": U, "LU": LU,
            "cap": float(Li.max() + 3.0),
            "Zh": Z[hs], "Lh": L[hs]}


def _unit_hash(z) -> float:
    """A number in [0, 1) fixed by the state z (a stable split of the nodes)."""
    import hashlib
    b = np.round(np.asarray(z, float).ravel(), 4).tobytes()
    return int.from_bytes(hashlib.md5(b).digest()[:4], "little") / 2.0 ** 32


# ------------------------------------------------------------------ training
def _compiled(fn):
    """``fn`` through torch.compile, or ``fn`` itself when compiling fails (no C++ compiler, ...: compiling
    happens at the first call)."""
    torch = _torch()
    state = {"fn": torch.compile(fn, dynamic=False)}

    def call(*a):
        try:
            return state["fn"](*a)
        except Exception:                                # noqa: BLE001
            if state["fn"] is fn:
                raise
            state["fn"] = fn
            return fn(*a)
    return call


class QMap:
    def __init__(self, path: Path | None = None, *, inference: bool = False):
        """``inference``: load the trained map for evaluation only (FrozenNet: numpy, no torch; it cannot be fit)."""
        self.inference = inference
        self.net = None if inference else Net(QMAP["ensemble"], QMAP["hidden"], QMAP["embed"])
        self.goals: dict[str, np.ndarray] = {}         # schema -> goal z (G, ZDIM)
        self.caps: dict[str, float] = {}
        self.calibration: dict = {}
        self.fitted = False
        if path is not None and Path(path).exists():
            self.load(path)

    def fit(self, data: dict[str, dict]) -> dict:
        torch = _torch()
        threads = torch.get_num_threads()
        torch.set_num_threads(QMAP["threads"])             # sleep: the pool's workers are idle
        try:
            return self._fit(data)
        finally:
            torch.set_num_threads(threads)

    def _fit(self, data: dict[str, dict]) -> dict:
        torch = _torch()
        t0 = time.time()
        names = [n for n, d in data.items() if d is not None]
        if not names:
            return {"fitted": False}
        held = {n: (data[n]["Zh"], data[n]["Lh"]) for n in names}   # held-out nodes (schema_data)
        def learned(n) -> bool:                           # by name, or under another name (a renamed schema keeps
            G = np.asarray(data[n]["G"])                  # its goal states: no full fit for a rename)
            return n in self.goals or any(np.shape(g) == G.shape and np.allclose(g, G) for g in self.goals.values())
        new_schema = not all(learned(n) for n in names)  # a schema the map has not learned yet: a full fit
        if not self.fitted or new_schema:                 # the inputs' scale, over every schema it now learns
            X = feat(np.concatenate([data[n]["Z"] for n in names]))
            self.net.mu = torch.tensor(X.mean(0), dtype=torch.float32)
            self.net.sd = torch.tensor(X.std(0) + 1e-3, dtype=torch.float32)
        steps = QMAP["warm_steps"] if self.fitted and not new_schema else QMAP["steps"]
        opt = torch.optim.Adam(self.net.params(), lr=QMAP["lr"])
        loss_fn, hist = self._loss(data, names), []
        for step in range(steps):
            loss = loss_fn()
            opt.zero_grad()
            loss.backward()
            opt.step()
            if step % 100 == 0 or step == steps - 1:
                hist.append(round(float(loss.detach()) / len(names), 4))
        self.fitted = True
        for n in names:
            self.goals[n] = data[n]["G"]
            self.caps[n] = data[n]["cap"]
        # calibration on the held-out samples (per schema): rank correlation with the labels and mean error
        from scipy.stats import spearmanr
        cal = {}
        st = self.net.state()
        for n in names:
            Zh, Lh = held[n]
            if len(Lh) < 20:
                continue
            sel = np.random.default_rng(len(Lh)).choice(len(Lh), size=min(2000, len(Lh)), replace=False)
            v, _ = np_phi(st, np_embed(st, feat(data[n]["G"])), Zh[sel], QMAP["tau"])
            cal[n] = {"spearman": round(float(spearmanr(v, Lh[sel])[0]), 3),
                      "mae_s": round(float(np.mean(np.abs(v - Lh[sel]))), 3)}
        self.calibration = cal
        return {"fitted": True, "steps": steps, "loss": hist, "held_out": cal, "fit_s": round(time.time() - t0, 1)}

    def _loss(self, data: dict, names: list):
        """The training loss of one step, as a function drawing its own batch: every schema's sampled states,
        goal states, random partners and trajectory ends embedded in one pass of the network (the per-call
        overhead of many small passes is what a step costs on a CPU)."""
        torch = _torch()
        rng = np.random.default_rng(0)
        B = max(64, QMAP["batch"] // len(names))
        tau, sw, tw, uw = QMAP["tau"], QMAP["spread_w"], QMAP["traj_w"], QMAP["trace_w"]
        empty = np.zeros((0, FEAT))
        blocks, segs, off = [], [], 0
        for n in names:                                   # one table of inputs: per schema X, G, P0, P1
            d = data[n]
            U = d.get("U", np.zeros((0, ZDIM)))
            parts = [feat(d["Z"]), feat(d["G"]),
                     feat(d["P"][:, 0]) if len(d["P"]) else empty, feat(d["P"][:, 1]) if len(d["P"]) else empty,
                     feat(U) if len(U) else empty]
            o = np.cumsum([off] + [len(q) for q in parts])
            L = np.asarray(d["L"], np.float32)
            rw = 1.0 / (L + QMAP["rel_c"])                     # near the goal the labels weigh more
            segs.append({"X": o[0], "G": o[1], "P0": o[2], "P1": o[3], "U": o[4],
                         "nX": len(parts[0]), "nG": len(parts[1]), "nP": len(parts[2]), "nU": len(parts[4]),
                         "L": L, "R": (rw / rw.mean()).astype(np.float32), "dP": np.asarray(d["dP"], np.float32),
                         "LU": np.asarray(d.get("LU", np.zeros(0)), np.float32)})
            blocks += parts
            off = int(o[5])
        table = torch.tensor(np.concatenate(blocks), dtype=torch.float32)
        # bootstrap: each network of the ensemble weighs every labelled sample by its own Poisson(1) count (fixed for
        # the fit), so the networks agree where the data is dense and disagree where it is thin (their spread is
        # the map's uncertainty, QMAP['uncertainty'])
        E = self.net.W1.shape[0]
        boot = [rng.poisson(1.0, size=(E, s["nX"])).astype(np.float32) for s in segs]

        cuts = [[B, s["nG"], B] + ([B, B] if s["nP"] else []) + ([B] if s["nU"] else []) for s in segs]
        has = [(bool(s["nP"]), bool(s["nU"])) for s in segs]                         # rows of each schema, in order
        net = self.net

        def core(x, Li, Lj, Ri, dP, LU, Wb, W):
            """The loss from the drawn rows (pure tensor code: what torch.compile fuses)."""
            mu, sd, W1, b1, W2, b2, W3, b3 = W
            h = (x - mu) / sd
            h = torch.relu(torch.bmm(h.unsqueeze(0).expand(W1.shape[0], -1, -1), W1) + b1)
            h = torch.relu(torch.bmm(h, W2) + b2)
            e = torch.bmm(h, W3) + b3                                                # (E, N, 2k)
            loss, at, ab, ap, au = 0.0, 0, 0, 0, 0
            for c, (hp, hu) in zip(cuts, has):
                pieces = torch.split(e[:, at:at + sum(c)], c, dim=1)
                at += sum(c)
                es, eg, ej = pieces[0], pieces[1], pieces[2]
                li, lj, ri, wb = Li[ab:ab + B], Lj[ab:ab + B], Ri[ab:ab + B], Wb[:, ab:ab + B]
                ab += B
                d = net.dist(es.unsqueeze(2), eg.unsqueeze(1))                       # (E, B, G)
                phi = -tau * torch.logsumexp(-d / tau, dim=-1)                          # (E, B)
                hub = torch.nn.functional.huber_loss(phi, li.expand(phi.shape[0], -1), delta=1.0, reduction="none")
                loss = loss + (wb * ri * hub).mean()
                # triangle lower bound on random pairs of the same schema
                loss = loss + sw * (wb * torch.relu(li - lj - net.dist(es, ej)).pow(2)).mean()
                j = 3
                if hp:                                    # trajectory upper bounds
                    dp = net.dist(pieces[j], pieces[j + 1])
                    loss = loss + tw * torch.relu(dp - dP[ap:ap + B]).pow(2).mean()
                    ap += B
                    j += 2
                if hu:                                    # execution upper bounds: Phi <= the time left
                    du = net.dist(pieces[j].unsqueeze(2), eg.unsqueeze(1))
                    pu = -tau * torch.logsumexp(-du / tau, dim=-1)
                    loss = loss + uw * torch.relu(pu - LU[au:au + B]).pow(2).mean()
                    au += B
            return loss
        # compiled once per shape of the batch (the schemas' row counts): not at every sleep
        sig = (tuple(tuple(c) for c in cuts), tuple(has), B, tau, sw, tw, uw)
        cache = self.__dict__.setdefault("_steps", {})   # (core reads only these and the same network)
        step = cache[sig] if sig in cache else cache.setdefault(sig, _compiled(core))

        def loss_fn():
            rows, li, lj, ri, dp, lu, wb = [], [], [], [], [], [], []
            for s, bw in zip(segs, boot):                 # same draws, in the same order, as one schema at a time
                idx = rng.integers(s["nX"], size=B)
                wb.append(bw[:, idx])
                j = rng.integers(s["nX"], size=B)
                p = rng.integers(s["nP"], size=B) if s["nP"] else None
                u = rng.integers(s["nU"], size=B) if s["nU"] else None
                rows += [s["X"] + idx, s["G"] + np.arange(s["nG"]), s["X"] + j]
                if p is not None:
                    rows += [s["P0"] + p, s["P1"] + p]
                    dp.append(s["dP"][p])
                if u is not None:
                    rows.append(s["U"] + u)
                    lu.append(s["LU"][u])
                li.append(s["L"][idx])
                lj.append(s["L"][j])
                ri.append(s["R"][idx])
            x = table[torch.from_numpy(np.concatenate(rows))]
            dP = torch.from_numpy(np.concatenate(dp)) if dp else torch.zeros(0)
            LU = torch.from_numpy(np.concatenate(lu)) if lu else torch.zeros(0)
            W = (net.mu, net.sd, *net.params())
            return step(x, torch.from_numpy(np.concatenate(li)), torch.from_numpy(np.concatenate(lj)),
                        torch.from_numpy(np.concatenate(ri)), dP, LU, torch.from_numpy(np.concatenate(wb, axis=1)), W)
        return loss_fn

    def goal_embed(self, name: str) -> np.ndarray:
        st = self.net.state()
        return np_embed(st, feat(self.goals[name]))

    def save(self, path: Path) -> None:
        st = self.net.state()
        np.savez_compressed(path, **st, **{f"goals__{n}": g for n, g in self.goals.items()},
                            caps=json.dumps(self.caps))

    def load(self, path: Path) -> None:
        with np.load(path) as f:
            st = {k: f[k] for k in ("W1", "b1", "W2", "b2", "W3", "b3", "mu", "sd")}
            self.goals = {k[len("goals__"):]: f[k] for k in f.files if k.startswith("goals__")}
            self.caps = json.loads(str(f["caps"]))
        if self.inference:
            self.net = FrozenNet(st)
        else:
            self.net = Net(QMAP["ensemble"], QMAP["hidden"], QMAP["embed"])
            self.net.load(st)
        self.fitted = True


# ------------------------------------------------------------------ the field
class NetField:
    """A schema's field with Phi from the map (ModeField's interface; the validated graph is the base field's)."""

    def __init__(self, base: ModeField, qmap: QMap, name: str):
        self.base, self.name = base, name
        self.st = qmap.net.state()
        self.goal_emb = qmap.goal_embed(name)
        self.tau = QMAP["tau"]
        self.cap = float(max(base.cap, qmap.caps.get(name, base.cap)))
        # the data's extent: a network extrapolates freely away from its samples, so outside the box of the field's
        # samples (per mode, weighted coordinates) Phi is the map at the state clipped into the box plus the field's
        # slope kappa x the clipped distance: it never decreases away from the data
        self.support = {m: self._box(tree, base.W[m], base.kappas[m]) for m, (tree, _) in base.trees.items()}
        self.support_pooled = None
        if base.pooled is not None:
            tree, _, kp = base.pooled
            self.support_pooled = self._box(tree, base.W_pooled, kp)

    def __getattr__(self, item):
        return getattr(self.base, item)

    @staticmethod
    def _box(tree, W, kappa) -> tuple:
        Zw = np.asarray(tree.data, float)[:, :ZDIM]
        q = QMAP["support_q"]
        return (np.asarray(W, float), np.quantile(Zw, q, axis=0), np.quantile(Zw, 1 - q, axis=0), float(kappa))

    def clip(self, z, mode) -> tuple[np.ndarray, np.ndarray]:
        """(z clipped into its mode's box, kappa x the weighted L1 distance it was moved)."""
        zc = np.array(z, float)
        pen = np.zeros(len(zc))
        known = list(self.support)
        groups = [(np.nonzero(mode == m)[0], v) for m, v in self.support.items()]
        if self.support_pooled is not None:
            groups.append((np.nonzero(~np.isin(mode, known))[0], self.support_pooled))
        for sel, (W, lo, hi, kappa) in groups:
            if not len(sel):
                continue
            zw = zc[sel, :ZDIM] * W
            cw = np.clip(zw, lo, hi)
            pen[sel] = kappa * np.abs(zw - cw).sum(1)
            pos = W > 0
            zc[np.ix_(sel, np.nonzero(pos)[0])] = cw[:, pos] / W[pos]
        return zc, pen

    def value(self, z, mode):
        z = np.asarray(z, float)
        shape = z.shape[:-1]
        zf = z.reshape(-1, z.shape[-1])
        mf = np.broadcast_to(np.asarray(mode), shape).reshape(-1)
        zc, pen = self.clip(zf, mf)
        m, s = np_phi(self.st, self.goal_emb, zc, self.tau)
        out = m + QMAP["uncertainty"] * s + pen
        out[mf == self.base.goal_mode] = 0.0     # any instance of the target relation is the goal
        return np.minimum(out, self.cap).reshape(shape)

    def raw_value(self, z, mode):
        """The map's Phi as it is: the ensemble mean at z (no spread, no clipping into the data's extent)."""
        z = np.asarray(z, float)
        shape = z.shape[:-1]
        zf = z.reshape(-1, z.shape[-1])
        mf = np.broadcast_to(np.asarray(mode), shape).reshape(-1)
        out, _ = np_phi(self.st, self.goal_emb, zf, self.tau)
        out = np.array(out, float)
        out[mf == self.base.goal_mode] = 0.0
        return np.minimum(out, self.cap).reshape(shape)

    def net_spec(self) -> dict:
        """The network for the native rollouts (bep.motor.native.fused: ``net`` in the spec; its ensemble mean, as
        raw_value)."""
        st = self.st
        E, _, h = st["W1"].shape
        return {"E": int(E), "in": FEAT, "h": int(h), "k2": int(st["W3"].shape[-1]),
                "W1": st["W1"].astype(float).ravel(), "b1": st["b1"].astype(float).ravel(),
                "W2": st["W2"].astype(float).ravel(), "b2": st["b2"].astype(float).ravel(),
                "W3": st["W3"].astype(float).ravel(), "b3": st["b3"].astype(float).ravel(),
                "mu": st["mu"].astype(float), "sd": st["sd"].astype(float), "wz": np.asarray(W_FIXED, float),
                "goals": self.goal_emb.astype(float).ravel(), "G": int(self.goal_emb.shape[1]),
                "tau": float(self.tau)}


def wrap_library(lib: dict, qmap: QMap) -> dict:
    """Every schema the map has goal states for gets a map field; the others keep their field."""
    for t, (prim, field, goals) in list(lib.items()):
        if t in qmap.goals and not isinstance(field, NetField):
            lib[t] = (prim, NetField(field, qmap, t), goals)
    return lib


# ------------------------------------------------------------------ the loop extension
def execution_traces(loop) -> dict:
    """Per schema, (Z, L): the traced states of the successful calls of play and the dream that were made with the
    schema's relation as it is defined now (its key), the latest QMAP['trace_max'] of them."""
    from ..world.relations import RelationSet
    player = getattr(loop, "player", None)
    rel_dir = loop.out / "relations"
    if player is None or not rel_dir.with_suffix(".json").exists():
        return {}
    try:
        keys = {r.name: r.key_hash() for r in RelationSet.load(rel_dir)}
    except Exception:                                    # noqa: BLE001  (no relations saved yet)
        return {}
    Z, L = {}, {}
    for r in player.fit_records():
        tr, t = r.get("trace"), r.get("primitive")
        if not tr or not tr.get("L") or t not in keys or r.get("rel_keys", {}).get(t) != keys[t]:
            continue
        Z.setdefault(t, []).extend(tr["z"])
        L.setdefault(t, []).extend(tr["L"])
    n = QMAP["trace_max"]
    return {t: (np.asarray(Z[t][-n:], float), np.asarray(L[t][-n:], float)) for t in Z}


class MapExtension:
    """Sleep: refit the map on every schema's archive (warm-started); snapshot: qmap.npz with the epoch."""

    def __init__(self):
        self.qmap = None

    def sleep(self, loop) -> dict:
        path = loop.out / "qmap.npz"
        if self.qmap is None:
            self.qmap = QMap(path if path.exists() else None)
        traces = execution_traces(loop)
        data = {t: schema_data(ex.archive, ex.prim, traces.get(t)) for t, ex in loop.explorers.items()}
        info = self.qmap.fit(data)
        info["trace_samples"] = {t: len(v[1]) for t, v in traces.items()}
        if info.get("fitted"):
            self.qmap.save(path)
        return {"map": info}
