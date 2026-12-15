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
* hindsight targets: d(z_t, z_t') = t' - t between any two states of the same validated motion (a reached
  state is a goal: every motion supervises the map, not only near the schema's goals);
* triangle lower bounds: d(z_i, z_j) >= L_i - L_j for random pairs of the same schema (Phi_k(z_i) <=
  d(z_i, z_j) + Phi_k(z_j));
* the bodies' yaw symmetries: every sample also stands for its symmetric images (bep.explore.field);
* bootstrap: each network of the ensemble weighs the samples by its own random counts, so their spread grows
  where the data is thin, and Phi = mean + QMAP['uncertainty'] x spread makes unfamiliar states look costly
  (a state the graphs never reached is not a shortcut).

Trust (arbitration by certainty): at every sleep the map and each schema's own field are scored on held-out
nodes (the same nodes at every sleep, split before the symmetric images; the field rebuilt without them; rank
correlation with the time-to-goal labels outside the goal mode); the map's Phi is used only for the schemas where it
is the better predictor (``QMap.trusted``), the others keep their field.

``NetField`` replaces a trusted schema's field: same interface as bep.explore.field.ModeField (the validated graph
is kept for hops and coverage), with Phi_k from the map outside the goal mode (the goal mode keeps the
relation residual).  Native rollouts get the network through bep.motor.native (``net`` in the spec).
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
    """(..., FEAT [+ mode bits]) map inputs: z in the fixed metric, + signed distance of the pinch point to X's box
    and of X's box to Y's (object units: max coordinate - 1); columns of z beyond ZDIM (optional extra inputs)
    are passed as they are."""
    z = np.asarray(z, float)
    s_hand = np.abs(z[..., 5:8]).max(-1, keepdims=True) - 1.0
    s_xy = np.abs(z[..., 0:3]).max(-1, keepdims=True) - 1.0
    return np.concatenate([z[..., :ZDIM] * W_FIXED, s_hand, s_xy, z[..., ZDIM:]], axis=-1)


def with_bits(z: np.ndarray, mode, nb: int) -> np.ndarray:
    """z with the mode's first ``nb`` bits appended (nothing when nb = 0)."""
    z = np.asarray(z, float)
    if not nb:
        return z
    m = np.broadcast_to(np.asarray(mode, np.int64), z.shape[:-1])
    bits = ((m[..., None] >> np.arange(nb)) & 1).astype(float)
    return np.concatenate([z, np.where(m[..., None] < 0, 0.0, bits)], axis=-1)


# ------------------------------------------------------------------ the network (torch)
def _torch():
    import torch
    return torch


class Net:
    """E encoders FEAT -> h -> h -> 2k, as grouped weights (one batched matmul per layer)."""

    def __init__(self, E: int, h: int, k: int, seed: int = 0, nb: int = 0):
        torch = _torch()
        g = torch.Generator().manual_seed(seed)

        def layer(i, o):
            w = torch.randn(E, i, o, generator=g) * (2.0 / i) ** 0.5
            return w.requires_grad_(), torch.zeros(E, 1, o, requires_grad=True)
        self.E, self.h, self.k, self.nb = E, h, k, nb
        self.W1, self.b1 = layer(FEAT + nb, h)
        self.W2, self.b2 = layer(h, h)
        self.W3, self.b3 = layer(h, 2 * k)
        self.mu = torch.zeros(FEAT + nb)
        self.sd = torch.ones(FEAT + nb)

    def params(self):
        return [self.W1, self.b1, self.W2, self.b2, self.W3, self.b3]

    def embed(self, x):
        """x: (N, FEAT) or (E, N, FEAT) -> (E, N, 2k)."""
        torch = _torch()
        x = (x - self.mu) / self.sd
        if x.dim() == 2:
            x = x.unsqueeze(0).expand(self.E, -1, -1)
        h = torch.relu(torch.bmm(x, self.W1) + self.b1)
        h = torch.relu(torch.bmm(h, self.W2) + self.b2)
        return torch.bmm(h, self.W3) + self.b3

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

    def __init__(self, st: dict, E: int, h: int, k: int, nb: int = 0):
        self.st = {key: np.asarray(v, np.float32) for key, v in st.items()}
        self.E, self.h, self.k, self.nb = E, h, k, nb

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


def schema_data(archive, prim, nb: int = 0) -> dict | None:
    """Labelled samples, goal states and trajectory pairs of one schema's archive (with symmetric images; with
    ``nb`` > 0, every state also carries its mode's bits)."""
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
    hs = ok & held & (M != int(prim.goal_mode))           # scored as the field is: outside the goal mode
    if tr.sum() < 20:
        return None
    Zi, src = symmetry_images(Z[tr], prim)
    Zi = with_bits(Zi, M[tr][src], nb)
    Li = L[tr][src]
    if len(Li) > QMAP["max_samples"]:                     # long runs: a random subset per fit
        keep = np.random.default_rng(len(Li)).choice(len(Li), QMAP["max_samples"], replace=False)
        Zi, Li = Zi[keep], Li[keep]
    goal_nodes = [nd for nd in archive.nodes if nd.goal]
    if not goal_nodes:
        return None
    Gi, gsrc = symmetry_images(np.array([nd.z for nd in goal_nodes]).reshape(-1, ZDIM), prim)
    Gi = with_bits(Gi, np.array([nd.mode for nd in goal_nodes])[gsrc], nb)
    G = Gi[_farthest(Gi, QMAP["goals"])]
    # consecutive trajectory samples of the same validated motion: d(z_t, z_t+1) <= dt
    sZ, sT, sR = np.array(archive.sZ), np.array(archive.sT), np.array(archive.sR)
    sZ = with_bits(sZ.reshape(len(sZ), -1), np.array(archive.sM), nb) if len(sZ) else sZ
    pairs = np.zeros((0, 2, ZDIM + nb)), np.zeros(0)
    hind = np.zeros((0, 2, ZDIM + nb)), np.zeros(0)
    if len(sZ) > 1:
        s_held = held[len(archive.nodes):]                # (the held nodes' motions are not trained on)
        dR = sR[:-1] - sR[1:]
        i = np.flatnonzero((sT[1:] == sT[:-1]) & (dR > 0) & (dR < 0.5) & ~s_held[:-1])
        pairs = np.stack([sZ[i], sZ[i + 1]], axis=1), dR[i]
        # hindsight: any later state of the same validated motion is a goal reached in the time between them
        # (d(s_t, s_t') = t' - t, a target: every motion's states supervise the map, not only those of the goals)
        a, b = [], []
        cut = np.flatnonzero(sT[1:] != sT[:-1]) + 1
        for lo, hi in zip(np.r_[0, cut], np.r_[cut, len(sT)]):
            if hi - lo < 2 or s_held[lo]:
                continue
            u, v = np.triu_indices(hi - lo, 1)
            a.append(lo + u)
            b.append(lo + v)
        if a:
            a, b = np.concatenate(a), np.concatenate(b)
            d = sR[a] - sR[b]
            k = np.flatnonzero(d > 0)
            if len(k) > QMAP["hind_max"]:
                k = np.random.default_rng(len(k)).choice(k, QMAP["hind_max"], replace=False)
            hind = np.stack([sZ[a[k]], sZ[b[k]]], axis=1), d[k]
    return {"Z": Zi, "L": Li, "G": G, "P": pairs[0], "dP": pairs[1], "H": hind[0], "dH": hind[1],
            "cap": float(Li.max() + 3.0),
            "Zh": with_bits(Z[hs], M[hs], nb), "Zh_raw": Z[hs], "Mh": M[hs], "Lh": L[hs], "held": held}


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
    def __init__(self, path: Path | None = None, nb: int = 0, *, inference: bool = False):
        """``inference``: load the trained map for evaluation only (FrozenNet: numpy, no torch; it cannot be fit)."""
        self.nb = nb                                    # extra input columns (0: z only)
        self.inference = inference
        self.net = None if inference else Net(QMAP["ensemble"], QMAP["hidden"], QMAP["embed"], nb=nb)
        self.goals: dict[str, np.ndarray] = {}         # schema -> goal z (G, ZDIM)
        self.caps: dict[str, float] = {}
        self.trusted: set = set()                       # schemas whose Phi comes from the map (it beat the field)
        self.calibration: dict = {}
        self.fitted = False
        if path is not None and Path(path).exists():
            self.load(path)

    def fit(self, data: dict[str, dict], steps: int | None = None) -> dict:
        torch = _torch()
        threads = torch.get_num_threads()
        torch.set_num_threads(QMAP["threads"])             # sleep: the pool's workers are idle
        try:
            return self._fit(data, steps)
        finally:
            torch.set_num_threads(threads)

    def _fit(self, data: dict[str, dict], steps: int | None = None) -> dict:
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
        steps = steps or (QMAP["warm_steps"] if self.fitted and not new_schema else QMAP["steps"])
        opt = torch.optim.Adam(self.net.params(), lr=QMAP["lr"])
        (loss_fn, _), hist = self._loss(data, names), []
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
        tau, sw, tw = QMAP["tau"], QMAP["spread_w"], QMAP["traj_w"]
        empty = np.zeros((0, FEAT + self.nb))
        blocks, segs, off = [], [], 0
        for n in names:                                   # one table of inputs: per schema X, G, P0, P1
            d = data[n]
            H = d.get("H", np.zeros((0, 2, d["Z"].shape[1])))
            parts = [feat(d["Z"]), feat(d["G"]),
                     feat(d["P"][:, 0]) if len(d["P"]) else empty, feat(d["P"][:, 1]) if len(d["P"]) else empty,
                     feat(H[:, 0]) if len(H) else empty, feat(H[:, 1]) if len(H) else empty]
            o = np.cumsum([off] + [len(q) for q in parts])
            segs.append({"X": o[0], "G": o[1], "P0": o[2], "P1": o[3], "H0": o[4], "H1": o[5],
                         "nX": len(parts[0]), "nG": len(parts[1]), "nP": len(parts[2]), "nH": len(parts[4]),
                         "L": np.asarray(d["L"], np.float32), "dP": np.asarray(d["dP"], np.float32),
                         "dH": np.asarray(d.get("dH", np.zeros(0)), np.float32)})
            blocks += parts
            off = int(o[6])
        table = torch.tensor(np.concatenate(blocks), dtype=torch.float32)
        # bootstrap: each network of the ensemble weighs every labelled sample by its own Poisson(1) count (fixed for
        # the fit), so the networks agree where the data is dense and disagree where it is thin (their spread is
        # the map's uncertainty, QMAP['uncertainty'])
        E = self.net.W1.shape[0]
        boot = [rng.poisson(1.0, size=(E, s["nX"])).astype(np.float32) if QMAP["bootstrap"]
                else np.ones((E, s["nX"]), np.float32) for s in segs]

        cuts = [[B, s["nG"], B] + ([B, B] if s["nP"] else []) + ([B, B] if s["nH"] else []) for s in segs]
        has = [(bool(s["nP"]), bool(s["nH"])) for s in segs]                       # rows of each schema, in order
        hw = QMAP["hind_w"]
        net = self.net

        def core(x, Li, Lj, dP, dH, Wb, W):
            """The loss from the drawn rows (pure tensor code: what torch.compile fuses)."""
            mu, sd, W1, b1, W2, b2, W3, b3 = W
            h = (x - mu) / sd
            h = torch.relu(torch.bmm(h.unsqueeze(0).expand(W1.shape[0], -1, -1), W1) + b1)
            h = torch.relu(torch.bmm(h, W2) + b2)
            e = torch.bmm(h, W3) + b3                                                # (E, N, 2k)
            loss, at, ab, ap, ah = 0.0, 0, 0, 0, 0
            for c, (hp, hh) in zip(cuts, has):
                pieces = torch.split(e[:, at:at + sum(c)], c, dim=1)
                at += sum(c)
                es, eg, ej = pieces[0], pieces[1], pieces[2]
                li, lj, wb = Li[ab:ab + B], Lj[ab:ab + B], Wb[:, ab:ab + B]
                ab += B
                d = net.dist(es.unsqueeze(2), eg.unsqueeze(1))                       # (E, B, G)
                phi = -tau * torch.logsumexp(-d / tau, dim=-1)                          # (E, B)
                hub = torch.nn.functional.huber_loss(phi, li.expand(phi.shape[0], -1), delta=1.0, reduction="none")
                loss = loss + (wb * hub).mean()
                # triangle lower bound on random pairs of the same schema
                loss = loss + sw * (wb * torch.relu(li - lj - net.dist(es, ej)).pow(2)).mean()
                j = 3
                if hp:                                    # trajectory upper bounds
                    dp = net.dist(pieces[j], pieces[j + 1])
                    loss = loss + tw * torch.relu(dp - dP[ap:ap + B]).pow(2).mean()
                    ap += B
                    j += 2
                if hh:                                    # hindsight targets
                    dh = net.dist(pieces[j], pieces[j + 1])
                    loss = loss + hw * torch.nn.functional.huber_loss(dh, dH[ah:ah + B].expand(dh.shape[0], -1),
                                                                      delta=1.0)
                    ah += B
            return loss
        # compiled once per shape of the batch (the schemas' row counts): not at every sleep
        sig = (tuple(tuple(c) for c in cuts), tuple(has), B, tau, sw, tw, hw)
        cache = self.__dict__.setdefault("_steps", {})
        if not QMAP["compile"]:
            step = core
        elif sig in cache:                                # (core reads only these and the same network)
            step = cache[sig]
        else:
            step = cache[sig] = _compiled(core)

        def loss_fn():
            rows, li, lj, dp, dh, wb = [], [], [], [], [], []
            for s, bw in zip(segs, boot):                 # same draws, in the same order, as one schema at a time
                idx = rng.integers(s["nX"], size=B)
                wb.append(bw[:, idx])
                j = rng.integers(s["nX"], size=B)
                p = rng.integers(s["nP"], size=B) if s["nP"] else None
                rows += [s["X"] + idx, s["G"] + np.arange(s["nG"]), s["X"] + j]
                if p is not None:
                    rows += [s["P0"] + p, s["P1"] + p]
                    dp.append(s["dP"][p])
                if s["nH"]:
                    h = rng.integers(s["nH"], size=B)
                    rows += [s["H0"] + h, s["H1"] + h]
                    dh.append(s["dH"][h])
                li.append(s["L"][idx])
                lj.append(s["L"][j])
            x = table[torch.from_numpy(np.concatenate(rows))]
            dP = torch.from_numpy(np.concatenate(dp)) if dp else torch.zeros(0)
            dH = torch.from_numpy(np.concatenate(dh)) if dh else torch.zeros(0)
            W = (net.mu, net.sd, *net.params())
            return step(x, torch.from_numpy(np.concatenate(li)), torch.from_numpy(np.concatenate(lj)), dP, dH,
                        torch.from_numpy(np.concatenate(wb, axis=1)), W)
        return loss_fn, rng                               # rng: the calibration draws after the batches

    def goal_embed(self, name: str) -> np.ndarray:
        st = self.net.state()
        return np_embed(st, feat(self.goals[name]))

    def save(self, path: Path) -> None:
        st = self.net.state()
        np.savez_compressed(path, **st, **{f"goals__{n}": g for n, g in self.goals.items()},
                            caps=json.dumps(self.caps), trusted=json.dumps(sorted(self.trusted)), nb=self.nb)

    def load(self, path: Path) -> None:
        with np.load(path) as f:
            st = {k: f[k] for k in ("W1", "b1", "W2", "b2", "W3", "b3", "mu", "sd")}
            self.goals = {k[len("goals__"):]: f[k] for k in f.files if k.startswith("goals__")}
            self.caps = json.loads(str(f["caps"]))
            self.trusted = set(json.loads(str(f["trusted"]))) if "trusted" in f.files else set(self.goals)
            self.nb = int(f["nb"]) if "nb" in f.files else 0
        if self.inference:
            self.net = FrozenNet(st, QMAP["ensemble"], QMAP["hidden"], QMAP["embed"], nb=self.nb)
        else:
            self.net = Net(QMAP["ensemble"], QMAP["hidden"], QMAP["embed"], nb=self.nb)
            self.net.load(st)
        self.fitted = True


# ------------------------------------------------------------------ the field
class NetField:
    """A schema's field with Phi from the map (ModeField's interface; the validated graph is the base field's)."""

    def __init__(self, base: ModeField, qmap: QMap, name: str):
        self.base, self.name, self.nb = base, name, qmap.nb
        self.st = qmap.net.state()
        self.goal_emb = qmap.goal_embed(name)
        self.tau = QMAP["tau"]
        self.cap = float(max(base.cap, qmap.caps.get(name, base.cap)))
        # the data's extent: a network extrapolates freely away from its samples, so outside the box of the field's
        # samples (per mode, weighted coordinates) Phi is the map at the state clipped into the box plus the field's
        # slope kappa x the clipped distance: it never decreases away from the data
        self.support: dict = {}
        self.support_pooled = None
        if QMAP["support_q"] > 0:
            for m, (tree, _) in base.trees.items():
                self.support[m] = self._box(tree, base.W[m], base.kappas[m])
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

    def value(self, z, mode, rel=None):
        z = np.asarray(z, float)
        shape = z.shape[:-1]
        zf = z.reshape(-1, z.shape[-1])
        mf = np.broadcast_to(np.asarray(mode), shape).reshape(-1)
        zc, pen = self.clip(zf, mf) if self.support or self.support_pooled is not None else (zf, 0.0)
        m, s = np_phi(self.st, self.goal_emb, with_bits(zc, mf, self.nb), self.tau)
        out = m + QMAP["uncertainty"] * s + pen
        out[mf == self.base.goal_mode] = 0.0     # any instance of the target relation is the goal
        return np.minimum(out, self.cap).reshape(shape)

    def raw_value(self, z, mode):
        """The map's Phi as it is: the ensemble mean at z (no spread, no clipping into the data's extent)."""
        z = np.asarray(z, float)
        shape = z.shape[:-1]
        zf = z.reshape(-1, z.shape[-1])
        mf = np.broadcast_to(np.asarray(mode), shape).reshape(-1)
        out, _ = np_phi(self.st, self.goal_emb, with_bits(zf, mf, self.nb), self.tau)
        out = np.array(out, float)
        out[mf == self.base.goal_mode] = 0.0
        return np.minimum(out, self.cap).reshape(shape)

    def explored(self, mode):
        return np.ones(np.shape(mode), bool)

    def net_spec(self) -> dict:
        """The network for the native rollouts (bep.motor.native.fused: ``net`` in the spec)."""
        st = self.st
        E, _, h = st["W1"].shape
        return {"E": int(E), "in": FEAT + self.nb, "nb": int(self.nb), "h": int(h), "k2": int(st["W3"].shape[-1]),
                "W1": st["W1"].astype(float).ravel(), "b1": st["b1"].astype(float).ravel(),
                "W2": st["W2"].astype(float).ravel(), "b2": st["b2"].astype(float).ravel(),
                "W3": st["W3"].astype(float).ravel(), "b3": st["b3"].astype(float).ravel(),
                "mu": st["mu"].astype(float), "sd": st["sd"].astype(float), "wz": np.asarray(W_FIXED, float),
                "goals": self.goal_emb.astype(float).ravel(), "G": int(self.goal_emb.shape[1]),
                "tau": float(self.tau), "unc": float(QMAP["uncertainty"]),
                "support": {int(m): _support_spec(v) for m, v in self.support.items()},
                "support_pooled": None if self.support_pooled is None else _support_spec(self.support_pooled)}


def _support_spec(v) -> dict:
    W, lo, hi, kappa = v
    return {"W": W, "lo": lo, "hi": hi, "kappa": kappa}


def install_native() -> None:
    """Native rollouts use the map's Phi when a field has one (bep.motor.native.bridge._field)."""
    from ..motor.native import bridge
    if getattr(bridge, "_loop_net", False):
        return
    orig = bridge._field

    def _field(spec, field):
        orig(spec, field)
        if hasattr(field, "net_spec"):
            spec["net"] = field.net_spec()
            spec["cap"] = float(field.cap)
    bridge._field = _field
    bridge._loop_net = True


def wrap_library(lib: dict, qmap: QMap) -> dict:
    """Every schema the map has goal states for gets a map field (QMAP['use']: "all"), or only those it is trusted
    for ("trusted": it predicted time-to-goal better than the schema's own field on held-out samples at the last
    sleep); the others keep their field."""
    use = set(qmap.goals) if QMAP["use"] == "all" else qmap.trusted
    for t, (prim, field, goals) in list(lib.items()):
        if t in use and t in qmap.goals and not isinstance(field, NetField):
            lib[t] = (prim, NetField(field, qmap, t), goals)
    return lib


# ------------------------------------------------------------------ the loop extension
class MapExtension:
    """Sleep: refit the map on every schema's archive (warm-started); snapshot: qmap.npz with the epoch."""

    def __init__(self):
        self.qmap = None

    def sleep(self, loop) -> dict:
        path = loop.out / "qmap.npz"
        if self.qmap is None:
            self.qmap = QMap(path if path.exists() else None)
        data = {t: schema_data(ex.archive, ex.prim) for t, ex in loop.explorers.items()}
        info = self.qmap.fit(data)
        if info.get("fitted"):
            info["field_held_out"] = self._field_spearman(loop, data)
            self.qmap.trusted = {t for t, c in self.qmap.calibration.items()
                                 if c["spearman"] > info["field_held_out"].get(t, -1.0)}
            info["trusted"] = sorted(self.qmap.trusted)
            self.qmap.save(path)
        return {"map": info}

    def _field_spearman(self, loop, data: dict) -> dict:
        """Rank correlation of each schema's own field (bep.explore.field.ModeField, as used in tasks) with its
        time-to-goal labels, on the map's held-out samples (schema_data: the same nodes, outside the goal mode;
        the same subsample as the map's calibration when there are more than 2000), the field built without
        them (as the map was fit without them)."""
        import copy
        from scipy.stats import spearmanr
        out = {}
        for t, ex in loop.explorers.items():
            d = data.get(t)
            if d is None or len(d["Lh"]) < 20:
                continue
            Z, M, L = ex.archive.samples()
            keep = ~d["held"]
            a = copy.copy(ex.archive)
            a.samples = lambda Z=Z[keep], M=M[keep], L=L[keep]: (Z, M, L)
            sel = np.random.default_rng(len(d["Lh"])).choice(len(d["Lh"]), size=min(2000, len(d["Lh"])), replace=False)
            v = ModeField(a, ex.prim).value(d["Zh_raw"][sel], d["Mh"][sel])
            out[t] = round(float(spearmanr(v, d["Lh"][sel])[0]), 3)
        return out

    def activities(self, loop) -> list:
        return []

    def snapshot(self, loop, snap: Path) -> None:
        if (loop.out / "qmap.npz").exists():
            import shutil
            shutil.copy2(loop.out / "qmap.npz", snap / "qmap.npz")
