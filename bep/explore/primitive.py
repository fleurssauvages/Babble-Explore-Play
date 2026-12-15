"""A primitive toward one discovered relation (input to reverse Go-Explore).

Two target kinds, one machinery:

* object-object relation r(X, Y): roles hand E, moved body X (= A), reference body Y (= B);
  X is a free body, Y a free body or a moving part.
* object-state relation s(X): X (= A) is a moving part; its reference is a fixed virtual spot at
  the part's base (so "X relative to the reference" encodes how far the part has moved), and a
  free body of the scene is parked out of reach.

State z = the 14-D relational vector in the bodies' own units (p_X^Y, yaw_XY, pinch point p_E^X,
closing axis, opening, joint X, joint Y); mode = bitmask of the discovered relations between the roles.
The hand's rotation about its closing axis is not in z (it does not change where the fingers touch):
configurations carry the full 6-DoF hand pose, the state only what fixes the contacts.
Goal: the target relation holds and no other relation does (in particular the hand has let go).

Backward operators, each perturbing one relational quantity and letting the Hand of God settle
decide the resulting mode:

    XY     move X relative to Y   (the hand keeps its pose relative to X; free X only)
    EX     move the hand relative to X (and turn it a little)
    rot    turn the hand about its pinch point (any orientation)
    grip   new finger opening and gripper command (open / close / hold)
    rel    switch a discovered relation on, using a probe state where it held
    joint  move a moving part's joint (X's, or Y's when Y is a part)
    swap   same relational configuration, another pair of free shapes

The roles' kinds (which shapes / fixtures) are those the target relation was observed with in
the probe.  A context ``ctx`` = (x, y, yaw of the anchor, kind of X, kind of Y) fixes where and
with which bodies a configuration is realised.

The table as Y: in a scene, an object-object relation that can hold with the table under X (its face of Y
accepts the table's top) is also explored with a table spot as Y (training pair (X kind, "spot")): its goal is
X resting on the table (anywhere, the hand let go), and its starts are states where X rests on another body
(the relation's own end states, scenes composed by dreams).  Both contexts share the primitive's graph; how X
gets to the table (carried, pushed off, toppled) is whatever validates fastest.

Worlds: a primitive learned in a scene (``scene``, the learning's) is explored there, the roles X and Y being the
scene's bodies A and B and the other bodies bystanders (bep.world.hog.lay_bystanders); its archived states are
the scene's.  Without a scene (earlier learnings), the two-body world of the pair's kinds.
"""
from __future__ import annotations

from collections import Counter
from pathlib import Path

import mujoco
import numpy as np

from ..config import CONTROL_DT, EXEC, EXPLORE, GRIP_MAX, PROBE, z_scale
from ..world.env import HOME_Q
from ..world.env import ee_down_rot, yaw_rot
from ..world.geometry import characteristic_length, hand_from_axis, mat_rotvec, quat_to_mat, rotvec_mat
from ..world.hog import GRIP_CLOSE, GRIP_HOLD, GRIP_OPEN, TRAIN_REGION, GConfig, precheck, realize, teleport_ik
from ..world.objects import (FIXTURES, HAND_HOME, LEGACY_TYPES, TYPES, VIEW_S, Spot, is_fixture, kind_shape, pair_world,
                             swap_view)
from ..world.relations import (CC, CLOSING, FACE_ANY, FACE_NAMES, HC, SC, Z_AXIS, Z_OPEN, Z_PEX, Z_QX, Z_QY, RelationSet,
                               axis_code,
                               cc_features, hc_features, joint_norm, pair_features, relational_z,
                               sym_code, to_metric_shapes)

W = 1.0 / z_scale()                              # fixed metric weights of z (object units, angle codes rescaled)


def to_metric(pn, pen, pair):
    """Object-unit relative positions -> metres for a pair of kinds (inverse of the features)."""
    return to_metric_shapes(pn, pen, kind_shape(pair[0]), kind_shape(pair[1]))


def decode_angle(code, period):
    if period <= 0:
        return 0.0
    return float(np.arctan2(code[1], code[0]) * period / (2 * np.pi))


def ctx_pair(ctx) -> tuple[str, str]:
    return TYPES[int(ctx[3])], TYPES[int(ctx[4])]


_PROBES: dict = {}
_DERIVED: dict = {}          # (probes key, vocabulary key) -> what every primitive of that vocabulary derives alike


def _vocabulary_key(R) -> str:
    """The content of a relation set (names, kinds, face patterns, joint members)."""
    import hashlib
    h = hashlib.sha1(repr(R._rest_tilt).encode())
    for r in R:
        h.update(repr((r.name, r.kind, r.faces, sorted(r.flags.items()), r.delta)).encode())
        if r.members is not None:
            h.update(np.ascontiguousarray(r.members).tobytes())
    return h.hexdigest()


def probes_key(path) -> tuple:
    st = Path(path).stat()
    return (str(Path(path).resolve()), st.st_mtime_ns, st.st_size)


def load_probes(path) -> dict:
    """The probe arrays of probes.npz, one read-only copy per file and process shared by every primitive (a worker
    holds several primitives: each with its own copy, tens of MB each); reloaded when the file changes."""
    key = probes_key(path)
    if key not in _PROBES:
        for k in [k for k in _PROBES if k[0] == key[0]]:
            del _PROBES[k]                                   # an older version of the same file
            for d in [d for d in _DERIVED if d[0] == k]:
                del _DERIVED[d]
        with np.load(path, allow_pickle=False) as archive:
            arrays = dict(archive)
        for v in arrays.values():
            v.flags.writeable = False                        # shared: a primitive must not change them
        _PROBES[key] = arrays
    return _PROBES[key]


def load_end_states(path: Path, fallback_pair: tuple) -> tuple:
    """Successful execution endpoints and the world in which they were recorded."""
    with np.load(path, allow_pickle=False) as data:
        pair = tuple(map(str, data["pair"])) if "pair" in data else tuple(fallback_pair)
        return pair, data["states"], data["ctrls"]


def base_spot(env, n) -> Spot:
    """Virtual reference at the base of fixture n (its pose in the world)."""
    bid = env.fix_bid[n]
    p, q = env.model.body_pos[bid], env.model.body_quat[bid]
    return Spot(float(p[0]), float(p[1]), float(2 * np.arctan2(q[3], q[0])))


class DiscoveredPrimitive:
    def __init__(self, relations: RelationSet, target: str, *, kinds: tuple | None = None,
                 probes: str | None = None, steps: dict | None = None, scene: str | None = None) -> None:
        self.R = relations
        self.scene = scene                        # the learning scene its states live in (None: pair worlds)
        self.composed: list = []                  # scenes composed by the learning's dreams (start states)
        self.target = target                      # the primitive's key
        self.goal_rel = target                    # the relation it makes
        r = relations.get(self.goal_rel)
        if r.kind not in (CC, SC, HC):
            raise ValueError(f"unsupported relation kind {r.kind}")
        self.kind = r.kind
        self.rel_target = r
        self.goal_mode = relations.bit(self.goal_rel)
        # the hand-object relations under which X follows the hand (learned: their persistence under the hand's
        # moves, bep.babble.events): a hop then aims the hand where the node puts X (bep.motor.hog_motor.hand_target)
        self.carry_mask = sum(relations.bit(h.name) for h in relations.hc if h.carries)
        self.carry_rels = [h for h in relations.hc if h.carries]
        self.name = f"prim_{target}"
        self.eps = _ConstDict(EXPLORE["eps"])
        self.steps = dict(steps or EXPLORE["step0"])
        self.probes = load_probes(probes) if probes and Path(probes).exists() else None
        self._derived_key = (probes_key(probes), _vocabulary_key(relations)) if self.probes is not None else None
        self.probe_pairs = []
        if self.probes is not None:
            names = self.probes.get("types", LEGACY_TYPES)
            self.probe_pairs = [(str(names[a]), str(names[b])) for a, b in self.probes["pair"]]
        self.kinds = tuple(kinds) if kinds else self._dominant_kinds()
        self.target_tilt = self.R.rest_tilt
        # coordinates of z that tell two instances of the target relation apart (goal_gap)
        self.goal_slice = {SC: np.array([Z_QX]), HC: np.array([5, 6, 7, 8, 9, 10, Z_OPEN]),
                           CC: np.array([0, 1, 2])}[self.kind]
        self.training_pairs = (self.kinds,)
        pairs = set(self.probe_pairs)
        if len(pairs) > 1 and not (self.x_is_part or self.y_is_part or self.y_spot):
            roles = set(self.observed_roles())
            self.training_pairs = tuple(sorted({self.kinds} | {
                p for p in pairs if not any(is_fixture(k) for k in p)
                and (p if self.kind == CC else (p[0], "")) in roles}))
        if self.table_goal:
            self.training_pairs = tuple(sorted(set(self.training_pairs) | {(self.kinds[0], "spot")}))
        self.chain: list = []                     # (pair of kinds, end states, controls) from earlier primitives
        self.metric: dict = {}                    # mode -> learned distance weights (default: W)
        self.pools = self._member_pools() if self.probes is not None else {}

    # ------------------------------------------------------------ data from the probe
    def _shared(self, name: str, fn):
        """``fn()``, computed once per probes file and vocabulary in this process: every primitive of a vocabulary
        (exploration's, the library's, one per schema) derives the same from the probe."""
        if self._derived_key is None:
            return fn()
        k = (*self._derived_key, name)
        if k not in _DERIVED:
            for old in [d for d in _DERIVED if d[0] == k[0] and d[1] != k[1]]:
                del _DERIVED[old]                            # an earlier vocabulary of the same probe
            _DERIVED[k] = fn()
        return _DERIVED[k]

    @property
    def table_goal(self) -> bool:
        """Also explored with the table as Y (see the module's docstring)."""
        return (self.scene is not None and EXPLORE["table_goal"] and self.kind == CC and not self.y_spot
                and not self.x_is_part and not self.y_is_part
                and self.rel_target.faces[1] in (FACE_ANY, FACE_NAMES.index("+z")))

    def world(self, pair=None, body: str | None = None):
        """The world configurations are realised and archived states restored in: the learning scene (its
        bodies A and B in the roles), else the two-body world of ``pair``'s kinds."""
        if self.scene is not None:
            from ..world.scenes import scene_world
            return scene_world(self.scene, body)
        return pair_world(*(pair or self.kinds), body=body)

    def world_of(self, ctx, body: str | None = None):
        return self.world(ctx_pair(ctx), body)

    def relabel(self, state, ctrl, x: str, target):
        """A scene state with the call's bodies in the roles: x's pose and motion moved to A, the target's to B
        (and theirs to where x and the target were); None when the roles' kinds differ or the state is not of
        this scene."""
        if self.scene is None:
            return None
        env = self.world(body="float")
        if np.size(state) != env.nstate or x not in env.free:
            return None
        names = {x: "A"}
        if self.kind == CC and isinstance(target, str) and target in env.free:
            names[target] = "B"
        if any(env.kinds.get(a) != env.kinds.get(b) for a, b in names.items()):
            return None
        where = {n: n for n in env.free}                 # body -> the name whose slot it takes
        for a, b in names.items():
            other = next(k for k, v in where.items() if v == b)
            where[other], where[a] = where[a], b
        scratch = getattr(env, "_relabel", None)
        if scratch is None:
            scratch = env._relabel = mujoco.MjData(env.model)
        env.set_state(state, ctrl, data=scratch)
        qpos, qvel = scratch.qpos.copy(), scratch.qvel.copy()
        for src, dst in where.items():
            a, b = env.cube_qadr[dst], env.cube_qadr[src]
            qpos[a:a + 7] = scratch.qpos[b:b + 7]
            a, b = env.cube_dadr[dst], env.cube_dadr[src]
            qvel[a:a + 6] = scratch.qvel[b:b + 6]
        scratch.qpos[:], scratch.qvel[:] = qpos, qvel
        mujoco.mj_forward(env.model, scratch)
        return env.get_state(scratch), np.array(ctrl, float)

    def oriented(self, key: str = "s2"):
        """Probe rest states in both role orders: (views, pairs of kinds) with the swapped copies appended."""
        s, pairs = self.probes[key], self.probe_pairs
        if key != "s2":
            return s, pairs
        return self._shared("oriented", lambda: (np.concatenate([s, swap_view(s)]), pairs + [(b, a) for a, b in pairs]))

    def _holds(self, which: str) -> dict:
        """Every relation's membership over the probe's oriented rest states ("s2") or its events ("ev")."""
        if which == "s2":
            return self._shared("holds_s2", lambda: self.R.holds_all(self.oriented()[0], VIEW_S))
        return self._shared("holds_ev", lambda: self.R.holds_all(self.probes["ev_s"], VIEW_S))

    def _dominant_kinds(self) -> tuple:
        """The pair of body kinds the target relation was observed with most often in the probe (either
        role order); object-object primitives need a free X."""
        if self.probes is None:
            raise ValueError("primitive kinds or probe data are required")
        if self.kind == HC:                       # hand-object: the body kinds of the events where it held
            holds = self._holds("ev")[self.goal_rel]
            pairs = [self.probe_pairs[i] for i in self.probes["ev_probe"][holds]]
            if not pairs:
                raise ValueError(f"relation {self.goal_rel} never held in the probe")
            subject = Counter(p[0] for p in pairs).most_common(1)[0][0]
            return Counter(p for p in pairs if p[0] == subject).most_common(1)[0][0]
        s2, pairs = self.oriented()
        holds = self._holds("s2")[self.goal_rel]
        if self.kind == SC:
            holds = holds & (s2[:, VIEW_S.A_art] > 0)
        c = Counter(p for p, h in zip(pairs, holds) if h and (self.kind == SC or not is_fixture(p[0])))
        if not c:
            raise ValueError(f"relation {self.goal_rel} never held with a free subject in the probe")
        return c.most_common(1)[0][0]

    def observed_roles(self, share: float = 0.05) -> list:
        """Every (X kind, Y kind) the target relation held with in the probe, for at least ``share`` of its
        occurrences (hand-object and state relations: Y is irrelevant, recorded as "")."""
        if self.probes is None:
            return [tuple(self.kinds)]
        if self.kind == HC:
            holds = self._holds("ev")[self.goal_rel]
            c = Counter((self.probe_pairs[i][0], "") for i in self.probes["ev_probe"][holds])
        else:
            s2, pairs = self.oriented()
            holds = self._holds("s2")[self.goal_rel]
            if self.kind == SC:
                holds = holds & (s2[:, VIEW_S.A_art] > 0)
            c = Counter((p[0], "") if self.kind == SC else p for p, h in zip(pairs, holds) if h)
        n = sum(c.values())
        return sorted(k for k, v in c.items() if v >= share * n) if n else [tuple(self.kinds)]

    def _member_pools(self) -> dict:
        """Probe states in which each relation held, in object units (shared by the vocabulary's primitives)."""
        def build():
            pools = {}
            for r in self.R:
                if r.kind == CC:
                    s = self.oriented()[0]
                    sel = self._holds("s2")[r.name]
                    c = cc_features(s[sel], VIEW_S, "AB")
                    pools[r.name] = (r.kind, c["p"], c["yaw"])
                elif r.kind == HC:
                    s = self.probes["ev_s"]
                    sel = self._holds("ev")[r.name]
                    h = hc_features(s[sel], VIEW_S)
                    pools[r.name] = (r.kind, h["p"], h["R_m"], h["width"])
            return {k: v for k, v in pools.items() if len(v[1])}
        return self._shared("pools", build)

    # ------------------------------------------------------------ roles and state
    @property
    def x_is_part(self) -> bool:
        return is_fixture(self.kinds[0])

    @property
    def y_spot(self) -> bool:
        """Y is a virtual table spot (a single-body scene: X is probed against the virtual reference)."""
        return self.kinds[1] == "spot"

    @property
    def y_is_part(self) -> bool:
        return is_fixture(self.kinds[1]) and self.kind == CC

    @property
    def virtual_y(self) -> bool:
        """State and hand-object primitives have no second body: Y is a virtual reference."""
        return self.kind != CC

    def reference(self, env, x="A", target=None):
        """Y's role: the target body (None: the world's current Y, body B or a table spot, ``env.ref``); for a
        state primitive the virtual spot at X's base; for a hand-object primitive a virtual spot on the table under
        X (only whether X touches its support is used: the pair view reads "touches the table" as "touches the
        table or another body", ObjWorld.support_spec)."""
        if self.kind == CC:
            if target is None:
                return getattr(env, "ref", "B")
            if isinstance(target, str) and target not in getattr(env, "cubes", [target]):
                return getattr(env, "ref", target)      # single-body world: the virtual reference
            return target
        if x in getattr(env, "fixtures", {}):
            return base_spot(env, x)
        return Spot(0.0, 0.0, 0.0, support=True)

    def accepts_spot(self, env, x: str) -> bool:
        """Whether this learned object relation can hold with the table as Y: its face of Y accepts the table's
        top (the table spot's +z)."""
        return self.kind == CC and self.rel_target.faces[1] in (FACE_ANY, FACE_NAMES.index("+z"))

    def role_pair(self, env, x: str, target) -> tuple[str, str]:
        return env.kinds[x], env.kinds[target] if isinstance(target, str) else "spot"

    def rel(self, env, sens, S=None, x="A", target=None):
        """Relational quantities from raw sensors (pair view of x and its reference), or from a view (S)."""
        if S is None:
            sens, S = env.pair_view(sens, x, self.reference(env, x, target)), VIEW_S
        features = pair_features(sens, S)
        z = relational_z(sens, S, features=features)
        if self.kind == HC and not self.x_is_part:
            z[..., 0:3] = 0.0                    # a grasp is the hand relative to X: X's pose relative to the table
            z[..., 3:5] = 0.0                    # is not part of it (lifted or not is the mode: support contact)
        raw_mode = self.R.mode(sens, S, features=features)
        on_table = features[0]["c_xt"]           # with a table spot as reference: X touches its support
        mode = np.where((raw_mode & self.goal_mode) != 0, self.goal_mode, raw_mode)
        held = np.zeros(np.shape(raw_mode), bool)      # the hand holds X: a carry relation's grip, X anywhere
        for h in self.carry_rels:
            held = held | h.grips_f(features[1])
        out = {"z": z, "mode": mode, "raw_mode": raw_mode, "held": held, "tiltB": features[0]["tilt_y"],
               "B_speed": np.linalg.norm(sens[..., S.B_vel], axis=-1) / characteristic_length(sens[..., S.B_ext]),
               "A_speed": np.linalg.norm(sens[..., S.A_vel], axis=-1) / characteristic_length(sens[..., S.A_ext]),
               "width_m": features[1]["width_m"],
               "on_table": on_table}
        out["pXY"] = out["z"][..., 0:3]
        return out

    def is_goal(self, rel):
        return rel["mode"] == self.goal_mode

    def goal_gap(self, z, z_target):
        """Distance (object units) between two instances of the target relation: the coordinates it constrains
        (a goal node is tracked by its own instance, any instance of the relation being a goal)."""
        return np.abs(np.asarray(z)[..., self.goal_slice] - np.asarray(z_target)[..., self.goal_slice]).sum(axis=-1)

    def safety(self, rel, dt: float = CONTROL_DT):
        """Leave Y alone: its tilt (relative to the learned resting tilt) and its speed, priced like time
        spent away from the goal."""
        w = EXEC["side_effect_weight"] * EXEC["phi_weight"] * dt
        return w * (rel["tiltB"] / self.R.rest_tilt + rel["B_speed"])

    def failed(self, rel):
        return "knocked_Y" if np.any(rel["tiltB"] > EXPLORE["knock_factor"] * self.target_tilt) else None

    def transient(self, rel) -> bool:
        """X moving freely: no discovered relation holds and X is not at rest (falling, tipping)."""
        return int(rel["mode"]) == 0 and float(rel["A_speed"]) > PROBE["rest_speed"] and not self.x_is_part

    def metric_of(self, mode, *, held: bool = False) -> np.ndarray:
        """Weights of the distance in a mode: the fixed weights W, or (once exploration has learned how fast
        each coordinate moves in that mode, bep.explore.field.learned_metric) W rescaled per coordinate.
        ``held``: X follows the hand (a relation of carry_mask holds), so a hop moves X but cannot change the
        hand's coordinates relative to X: those are not compared."""
        weights = self.metric.get(int(mode), W)
        if not held:
            return weights
        weights = weights.copy()
        weights[Z_PEX.start:Z_OPEN + 1] = 0.0
        return weights

    def set_metric(self, metric: dict) -> None:
        self.metric = {int(m): np.asarray(w, float) for m, w in (metric or {}).items()}

    def distance(self, z, Z, mode, *, held: bool = False):
        return np.linalg.norm((np.asarray(z) - Z) * self.metric_of(mode, held=held), axis=-1)

    def z_of_cfg(self, cfg) -> np.ndarray:
        """The relational state a configuration should produce, as ``rel`` reads it (before settling)."""
        z = z_of(cfg, self.kind)
        if self.kind == HC and not self.x_is_part:     # the hand relative to X only (see rel)
            z[0:3] = 0.0
            z[3:5] = 0.0
        return z

    # ------------------------------------------------------- hand of god
    def sample_ctx(self, rng, pair=None):
        pair = tuple(pair or self.kinds)
        fx = next((k for k in pair if is_fixture(k)), None)
        if pair[1] == "spot":              # the table as Y: one of the bodies' designated spots (home_spots), unturned
            from ..world.scenes import home_spots
            homes = sorted(home_spots(self.world()).values())
            hx, hy = homes[int(rng.integers(len(homes)))]
            return np.r_[hx, hy, 0.0, TYPES.index(pair[0]), TYPES.index(pair[1])]
        if fx:
            reg = FIXTURES[fx].region
            anchor = np.array([rng.uniform(*reg[0]), rng.uniform(*reg[1]), rng.uniform(*reg[2])])
        else:
            anchor = TRAIN_REGION.sample(rng)
        return np.r_[anchor, TYPES.index(pair[0]), TYPES.index(pair[1])]

    def precheck(self, cfg: GConfig, ctx) -> bool:
        return precheck(cfg, ctx) is None

    def realize(self, env, cfg: GConfig, ctx, q_hint=None, backdrop=None, rng=None):
        """Realise cfg in the primitive's world (``env`` is ignored, kept for the baseline API); in a scene, the
        bystanders from ``backdrop`` (a state of it) where they stand clear (bep.world.hog.lay_bystanders)."""
        cfg = cfg.copy()
        cfg.pair = ctx_pair(ctx)
        cfg.park = self.virtual_y
        cfg.virtual_y = self.virtual_y
        scene = self.world_of(ctx) if self.scene is not None else None
        r = realize(cfg, ctx, q_hint=q_hint, settle_s=EXPLORE["settle_s"], world=scene, backdrop=backdrop, rng=rng)
        if isinstance(r, str):
            return r
        env, state, ctrl, _ = r
        rel = self.rel(env, env.sensors())
        if rel["tiltB"] > self.target_tilt:
            return "unsettled"
        return state, ctrl, rel

    def robust(self, state, ctrl, ctx, rng) -> bool:
        """The goal state stays (EXPLORE['robust_*']): from it, the scene settles under gravity tilted toward
        a few directions (the table tilted a little), the commands held; the goal must still hold with what
        the hand leaves alone at rest, in every trial."""
        from ..world.objects import at_rest
        env = self.world_of(ctx)
        g0 = env.model.opt.gravity.copy()
        n_settle = max(1, int(round(EXPLORE["robust_settle_s"] / env.model.opt.timestep)))
        n, tilt = EXPLORE["robust_trials"], EXPLORE["robust_tilt"]
        phase = rng.uniform(0.0, 2 * np.pi)
        try:
            for k in range(n):
                a = phase + 2 * np.pi * k / n
                env.model.opt.gravity[:] = np.linalg.norm(g0) * np.array([np.sin(tilt) * np.cos(a),
                                                                          np.sin(tilt) * np.sin(a), -np.cos(tilt)])
                restore(env, state, ctrl, ctx)
                mujoco.mj_step(env.model, env.data, nstep=n_settle)
                sens = env.sensors()
                view = env.pair_view(sens, "A", self.reference(env))
                if not (bool(self.is_goal(self.rel(env, sens))) and bool(at_rest(view, in_hand=True))):
                    return False
        finally:
            env.model.opt.gravity[:] = g0
        return True

    def cfg_from_view(self, view, ctrl, pair) -> GConfig:
        c = cc_features(view, VIEW_S, "AB")
        h = hc_features(view, VIEW_S)
        g = float(ctrl[-1])
        grip = GRIP_CLOSE if g < 1.0 else (GRIP_OPEN if g > 254.0 else GRIP_HOLD)
        pXY, yawXY = np.array(c["p_m"]), float(c["yaw"])
        if self.kind == HC and not self.x_is_part:          # not part of the state (see rel); the height is kept
            pXY[:2], yawXY = 0.0, 0.0                       # to realise the node: above X's support (hand_target)

        def tilt(quat):
            rotation = quat_to_mat(quat)
            yaw = np.arctan2(rotation[1, 0], rotation[0, 0])
            relative = yaw_rot(-yaw) @ rotation
            return relative if np.max(np.abs(relative - np.eye(3))) > 1e-4 else None

        return GConfig(pXY, yawXY, np.array(h["p_m"]), np.array(h["R_m"]),
                       float(h["width_m"]), grip, tuple(pair), float(joint_norm(view, VIEW_S, "A")),
                       float(joint_norm(view, VIEW_S, "B")), tilt_x=tilt(view[VIEW_S.A_quat]),
                       tilt_y=tilt(view[VIEW_S.B_quat]))

    def cfg_from_z(self, z, pair, grip=GRIP_HOLD, rng=None) -> GConfig:
        """A metric configuration for ``pair`` with the relational state z (object units); the hand's rotation
        about its closing axis, which z does not fix, is the most downward approach (random with ``rng``)."""
        sx = kind_shape(pair[0])
        sy = kind_shape(pair[1]) if self.kind == CC else _spot_shape()
        pXY, pEX = to_metric_shapes(z[0:3], z[Z_PEX], sx, sy)
        if self.kind == HC:
            pXY[:2] = 0.0
        unit = GRIP_MAX if sx.kind == "compound" else sx.grasp_width
        return GConfig(pXY, decode_angle(z[3:5], sx.sym), pEX, hand_from_axis(z[Z_AXIS], rng),
                       float(np.clip(z[Z_OPEN] * unit, 0.0, GRIP_MAX)), grip, tuple(pair), float(z[Z_QX]),
                       float(z[Z_QY]))

    def node_cfg(self, nd) -> GConfig:
        """An archived node's configuration, read in a scratch copy of its world's data (the world itself
        may be running a call: restoring into it would teleport its bodies)."""
        pair = ctx_pair(nd.B_pose)
        # Archives produced by bep.learn store floating-hand states even when the solver drives the arm.
        env = self.world(pair, body="float")
        if env.nstate != nd.state.size:
            env = self.world(pair, body="robot")
        scratch = getattr(env, "_scratch", None)
        if scratch is None:
            scratch = env._scratch = mujoco.MjData(env.model)
        env.set_state(nd.state, nd.ctrl, data=scratch)
        set_reference(env, nd.B_pose)
        view = env.pair_view(env.sensors(scratch), "A", self.reference(env))
        return self.cfg_from_view(view, nd.ctrl, pair)

    def retarget(self, cfg: GConfig, pair: tuple[str, str]) -> GConfig:
        """Express an archived hand target in the current bodies' dimensions."""
        if cfg.pair == pair or (self.kind != CC and cfg.pair[0] == pair[0]):
            return cfg
        z = z_of(cfg, self.kind)
        sx = kind_shape(pair[0])
        sy = kind_shape(pair[1]) if self.kind == CC else _spot_shape()
        pxy, pex = to_metric_shapes(z[:3], z[Z_PEX], sx, sy)
        width_unit = GRIP_MAX if sx.kind == "compound" else sx.grasp_width
        out = cfg.copy()
        out.pair, out.pXY, out.pEX = pair, pxy, pex
        out.width = float(np.clip(z[Z_OPEN] * width_unit, 0, GRIP_MAX))
        return out

    # --------------------------------------------------------- operators
    def step_length(self, op: str, pair: tuple[str, str]) -> float:
        sx = kind_shape(pair[0]).length
        if op == "EX" or self.kind != CC:
            return sx
        return (sx + kind_shape(pair[1]).length) / 2.0

    def propose(self, cfg: GConfig, rng, op: str | None = None) -> tuple[str, GConfig]:
        op = op or str(rng.choice(EXPLORE["ops"]))
        c = cfg.copy()
        if op == "swap" and len(self.training_pairs) == 1:
            op = "joint" if (self.x_is_part or self.y_is_part) else "XY"
        if op == "joint" and not (self.x_is_part or self.y_is_part):
            op = "XY"
        if op == "XY" and self.x_is_part:
            op = "joint"
        if op == "swap":
            pairs = [p for p in self.training_pairs if p != cfg.pair]
            pair = pairs[int(rng.integers(len(pairs)))]
            return "swap", self.cfg_from_z(z_of(c, self.kind), pair, cfg.grip, rng)
        if op == "joint":
            if self.x_is_part and (not self.y_is_part or rng.random() < 0.5):
                c.qx = float(np.clip(c.qx + rng.normal(0, EXPLORE["joint_step"]), 0, 1))
            else:
                c.qy = float(np.clip(c.qy + rng.normal(0, EXPLORE["joint_step"]), 0, 1))
            return "joint", c
        if op == "rel" and self.pools:
            name = str(rng.choice(sorted(self.pools)))
            pool = self.pools[name]
            j = int(rng.integers(len(pool[1])))
            if pool[0] == CC and not self.x_is_part:
                c.pXY = to_metric(pool[1][j], np.zeros(3), c.pair)[0]
                c.yawXY = float(pool[2][j])
            elif pool[0] == HC:
                sx = kind_shape(c.pair[0])
                c.pEX = to_metric(np.zeros(3), pool[1][j], c.pair)[1]
                c.rEX = np.array(pool[2][j])
                unit = GRIP_MAX if sx.kind == "compound" else sx.grasp_width
                c.width = float(np.clip(pool[3][j] * unit, 0, GRIP_MAX))
                c.grip = int(rng.choice([GRIP_OPEN, GRIP_CLOSE, GRIP_HOLD]))
            return f"rel:{name}", c
        if op == "rel":
            op = "EX"
        if op in ("XY", "EX"):
            v = rng.normal(size=3)
            v /= np.linalg.norm(v)
            key = "pXY" if op == "XY" else "pEX"
            step = self.steps.get(f"{op}|{'-'.join(c.pair)}", self.steps[op]) * self.step_length(op, c.pair)
            setattr(c, key, getattr(c, key) + v * step * rng.uniform(0.3, 1.0))
            if op == "XY":
                c.yawXY = float(c.yawXY + rng.normal(0, 0.2))
            else:
                c.rEX = rotvec_mat(rng.normal(0, 0.2, 3)) @ c.rEX
        elif op == "rot":                                # turn the hand about the pinch point, any amount
            c.rEX = rotvec_mat(rng.normal(0, EXPLORE["rot_step"], 3)) @ c.rEX
        else:
            c.width = float(rng.uniform(0.0, GRIP_MAX))
            c.grip = int(rng.choice([GRIP_OPEN, GRIP_CLOSE, GRIP_HOLD]))
        return op, c

    def toward(self, cfg: GConfig, target: GConfig, rng) -> tuple[str, GConfig]:
        """Directed variant: step the quantity with the larger gap toward ``target`` (same pair)."""
        c = cfg.copy()
        gaps = {"EX": np.linalg.norm(target.pEX - cfg.pEX) / self.step_length("EX", c.pair)}
        if not self.x_is_part:
            gaps["XY"] = np.linalg.norm(target.pXY - cfg.pXY) / self.step_length("XY", c.pair)
        if self.x_is_part or self.y_is_part:
            gaps["joint"] = abs(target.qx - cfg.qx) + abs(target.qy - cfg.qy)
        ops = list(gaps)
        p = np.array([gaps[o] for o in ops]) + 1e-9
        op = ops[int(rng.choice(len(ops), p=p / p.sum()))]
        if op == "joint":
            for k in ("qx", "qy"):
                g = getattr(target, k) - getattr(c, k)
                setattr(c, k, float(getattr(c, k) + np.clip(g, -EXPLORE["joint_step"], EXPLORE["joint_step"])))
            return "joint*", c
        key = "pXY" if op == "XY" else "pEX"
        x, t = getattr(c, key), getattr(target, key)
        gap = float(np.linalg.norm(t - x))
        if gap > 1e-6:
            d = (t - x) / gap + 0.3 * rng.normal(size=3)
            d /= np.linalg.norm(d)
            step = self.steps.get(f"{op}|{'-'.join(c.pair)}", self.steps[op]) * self.step_length(op, c.pair)
            setattr(c, key, x + d * min(gap, step * rng.uniform(0.3, 1.0)))
        if op == "EX":                                   # and turn the hand toward the target's orientation
            v = mat_rotvec(target.rEX @ c.rEX.T)
            n = float(np.linalg.norm(v))
            if n > 1e-9:
                c.rEX = rotvec_mat(v * min(1.0, EXPLORE["rot_step"] / n)) @ c.rEX
        return op + "*", c

    def set_chain(self, ends) -> None:
        """Where the primitives explored before this one actually end: the physical end states of their
        executed calls (``[(states, ctrls)]``, bep.explore.explore saves them as ends.npz).  A chained
        primitive starts from them (each primitive only needs to connect to what its siblings produce)."""
        self.chain = [(pair, states, ctrls) for pair, states, ctrls in ends
                      if pair[0] == self.kinds[0] and len(states)]

    def _start_from_end(self, rng):
        """A start state: an end state of an earlier primitive's executed call, as it is (the hand, its grip,
        the body it holds), with this primitive's own Y placed on the table relative to X as in a probe rest
        state (object-object primitives with a free Y; in a scene, the bystanders moved out of its way)."""
        env = self.world()
        env.ref = "B"
        for _ in range(100):
            source, S, C = self.chain[int(rng.integers(len(self.chain)))]
            k = int(rng.integers(len(S)))
            if not self._set_end_state(env, source, S[k], C[k]):
                continue
            if self.kind == CC and not self.y_is_part:
                row = self._s2o[int(rng.choice(self._start_rows))]
                c = cc_features(row[None], VIEW_S, "AB")
                view = env.pair_view(env.sensors(), "A", "B")
                pA, qA = view[VIEW_S.A_pos], view[VIEW_S.A_quat]
                yawA = float(np.arctan2(2 * (qA[0] * qA[3] + qA[1] * qA[2]), 1 - 2 * (qA[2] ** 2 + qA[3] ** 2)))
                yawB = yawA - float(c["yaw"][0])
                pB = pA - yaw_rot(yawB) @ np.asarray(c["p_m"][0], float)
                if not (TRAIN_REGION.x[0] - 0.1 < pB[0] < TRAIN_REGION.x[1] + 0.1 and abs(pB[1]) < 0.3):
                    continue
                env.place("B", float(pB[0]), float(pB[1]), yawB)
                if self.scene is not None:
                    from ..world.hog import lay_bystanders
                    if not lay_bystanders(env, ["A", "B"], rng, (env.get_state(), env.data.ctrl.copy())):
                        continue
                mujoco.mj_forward(env.model, env.data)
                if env.bad_penetration():
                    continue
            rel = self.rel(env, env.sensors())
            view = env.pair_view(env.sensors(), "A", self.reference(env))
            return self.cfg_from_view(view, env.data.ctrl, self.kinds), env, rel["z"], rel["mode"]
        raise RuntimeError("no start state from the earlier primitives' end states")

    def _stacked_start(self, rng):
        """A start with the table as Y: a state where X (A) rests on another body (an end state of the chained
        primitives, or a scene composed by dreams, the hand at home), the reference a designated table spot (as
        every table goal, ``sample_ctx``); None when none is at hand.  The configuration carries the state and the
        spot (exact restarts)."""
        env = self.world()
        sources = [(None, S, C) for _, S, C in self.chain] + \
            [(sc, None, None) for sc in self.composed if np.size(sc["state"]) == env.nstate]
        if not sources:
            return None
        for _ in range(30):
            sc, S, C = sources[int(rng.integers(len(sources)))]
            if sc is not None:
                env.set_state(sc["state"], sc["ctrl"])
                if env.floating:
                    env.set_hand(*HAND_HOME)
                env.turn_home_hand(rng)
                env.data.ctrl[env.gi] = 255.0
            else:
                k = int(rng.integers(len(S)))
                env.set_state(S[k], C[k])
            mujoco.mj_forward(env.model, env.data)
            sens = env.sensors()
            if not self._rests_on_body(env, "A", sens):        # X does not rest on another body
                continue
            ctx = self.sample_ctx(rng, (self.kinds[0], "spot"))
            set_reference(env, ctx)
            rel = self.rel(env, sens)
            if bool(self.is_goal(rel)) or int(rel["raw_mode"]) & self.carry_mask:   # (on the table, or held)
                continue
            cfg = self.cfg_from_view(env.pair_view(sens, "A", env.ref), env.data.ctrl, (self.kinds[0], "spot"))
            cfg.backdrop, cfg.ctx = (env.get_state(), env.data.ctrl.copy()), ctx
            return cfg, env, rel["z"], rel["mode"]
        return None

    @staticmethod
    def _rests_on_body(env, n, sens) -> bool:
        p, h = sens[env.sidx[f"{n}_pos"]], env.shape(n).half
        top = env.support_top(p, h, sens)
        return top > 0.0 and p[2] - h[2] - top <= 0.01

    def _scene_start(self, rng, sc):
        """A start from a scene (one of babble's restart states, bep.learn.Loop.schema_bases) with the hand at
        home, its bodies in random roles: X and (object-object) the target drawn among the bodies of their kinds,
        moved into the roles A and B (relabel); None when no draw leaves the target relation unmet."""
        env = self.world()
        if np.size(sc["state"]) != env.nstate:
            return None
        xs = [n for n in env.free if env.kinds[n] == self.kinds[0]]
        two = self.kind == CC and not self.y_spot
        for _ in range(10):
            x = xs[int(rng.integers(len(xs)))]
            ys = [n for n in env.free if n != x and env.kinds[n] == self.kinds[1]] if two else [None]
            if not ys:
                return None
            st = self.relabel(sc["state"], sc["ctrl"], x, ys[int(rng.integers(len(ys)))])
            if st is None:
                continue
            env.set_state(*st)
            env.ref = "B"
            if env.floating:
                env.set_hand(*HAND_HOME)
            env.turn_home_hand(rng)
            env.data.ctrl[env.gi] = 255.0
            mujoco.mj_forward(env.model, env.data)
            if env.bad_penetration():
                continue
            rel = self.rel(env, env.sensors())
            if bool(self.is_goal(rel)):
                continue
            view = env.pair_view(env.sensors(), "A", self.reference(env))
            cfg = self.cfg_from_view(view, env.data.ctrl, self.kinds)
            # an exact restart (as _stacked_start): the scene itself, and the context its configuration was read
            # in, so that realising the configuration again (the forward arm, a directed step toward it) puts the
            # roles back where the scene has them (X resting on another body stays there).  The context is Y's
            # frame, or for a virtual Y (hand-object) X's own: the configuration keeps only X's height over it.
            from ..world.hog import _frame
            p, yaw = _frame(env, "B" if two else "A")
            ctx = self.sample_ctx(rng, self.kinds)
            ctx[:3] = p[0], p[1], yaw
            cfg.backdrop, cfg.ctx = (env.get_state(), env.data.ctrl.copy()), ctx
            return cfg, env, rel["z"], rel["mode"]
        return None

    def _set_end_state(self, env, source_pair, state, ctrl) -> bool:
        """Put an end state (saved on the learning's body, the floating hand) into ``env``: as it is on the same
        body; on the robot the Hand-of-God way, same bodies, finger opening and grip, the arm teleported by IK
        to the same hand pose (False if the arm cannot take it)."""
        src = self.world(tuple(source_pair), body="float")
        if env is src:
            env.set_state(state, ctrl)
            return True
        scratch = getattr(src, "_scratch", None)
        if scratch is None:
            scratch = src._scratch = mujoco.MjData(src.model)
        src.set_state(state, ctrl, data=scratch)
        pE, RE = src.hand_pose(scratch)
        d = env.data
        env.reset_robot()
        for n in env.free:
            if env.kinds[n] == src.kinds.get(n) and n in src.free:
                a, b = env.cube_qadr[n], src.cube_qadr[n]
                d.qpos[a:a + 7] = scratch.qpos[b:b + 7]
        for n in env.fixtures:
            if env.kinds[n] == src.kinds.get(n) and n in src.fixtures:
                d.qpos[env.joint_qadr[n]] = scratch.qpos[src.joint_qadr[n]]
        if env.floating:
            env.set_hand(pE, RE)
        else:
            q, ok = teleport_ik(env, pE, RE)
            if not ok:
                return False
            d.qpos[env.arm_qadr] = q
            d.ctrl[:7] = q
        d.qpos[env.finger_qadr] = scratch.qpos[src.finger_qadr]
        d.ctrl[env.gi] = float(ctrl[-1])
        mujoco.mj_forward(env.model, d)
        return True

    def _start_rows_of(self):
        S = VIEW_S
        s2, pairs = self.oriented()
        self._s2o, self._s2o_pairs = s2, pairs
        rest = (np.linalg.norm(s2[:, S.A_vel], axis=1) < PROBE["rest_speed"] * characteristic_length(s2[:, S.A_ext])) & \
               (np.linalg.norm(s2[:, S.B_vel], axis=1) < PROBE["rest_speed"] * characteristic_length(s2[:, S.B_ext]))
        if self.kind != CC:
            same = np.array([p[0] == self.kinds[0] for p in pairs])
            ok = same & rest & ~self.R.holds_all(s2, S)[self.goal_rel]
        else:
            # a table spot as Y: X resting on the table wherever the probe left it relative to the other body
            same = np.array([p[0] == self.kinds[0] if self.y_spot else p == self.kinds for p in pairs])
            f = cc_features(s2, S, "AB")
            upright = np.maximum(f["tilt_x"], f["tilt_y"]) <= self.R.rest_tilt
            ok = same & rest & upright & (self.R.mode(s2, S) == 0)
            if self.y_spot:
                ok &= f["c_xt"]
        return np.nonzero(ok)[0]

    def sample_start(self, rng, chain: bool | None = None):
        """A start configuration: with probability composed_p (in a scene, once dreams composed some), a scene
        recombined from memory with the hand at home; else with probability chain_p (when earlier primitives
        exist), an end state of one of their executed calls (``_start_from_end``; an ordinary start when none can
        be set up); otherwise the hand at home and
        the roles as in a probe rest state in which the target does not hold.
        Returns (cfg, pair world, z, mode)."""
        from ..world.hog import _place
        if self.probes is None:
            raise RuntimeError("probe data needed for start states")
        if not hasattr(self, "_start_rows"):
            self._start_rows = self._start_rows_of()
        pair = self.kinds
        env = self.world()
        if self.table_goal and chain is None and rng.random() < EXPLORE["table_p"]:
            got = self._stacked_start(rng)                   # the table as Y, X on another body
            if got is not None:
                return got
        if self.composed and chain is None and rng.random() < EXPLORE["composed_p"]:
            got = self._scene_start(rng, self.composed[int(rng.integers(len(self.composed)))])
            if got is not None:                              # one of babble's restart states, roles drawn
                return got
        if self.chain and (rng.random() < EXPLORE["chain_p"] if chain is None else chain):
            try:
                return self._start_from_end(rng)            # where an earlier primitive actually ended
            except RuntimeError:                            # none could be set up: an ordinary start (unless
                if chain:                                   # a chained one was required)
                    raise
        ctx = self.sample_ctx(rng, pair)
        if self.kind == HC and not self.x_is_part:          # X resting on the table under the reference
            sx = kind_shape(pair[0])
            cfg = GConfig(np.array([0.0, 0.0, sx.half[2] + _spot_shape().half[2]]), float(rng.uniform(-np.pi, np.pi)),
                          np.zeros(3), ee_down_rot(0.0), GRIP_MAX, GRIP_OPEN, pair)
        else:
            row = int(rng.choice(self._start_rows))
            cfg = self.cfg_from_view(self._s2o[row], np.r_[HOME_Q, 255.0], self._s2o_pairs[row])
            cfg = self.retarget(cfg, pair)                  # in Y's units (a table spot: same relative layout)
        cfg.park = cfg.virtual_y = self.virtual_y
        d = env.data
        env.reset_robot()                                   # the hand (or the arm) at home, fingers open
        env.turn_home_hand(rng)                             # ... turned by a random yaw (floating hand)
        _place(env, cfg, ctx)
        if self.scene is not None:
            from ..world.hog import lay_bystanders, role_names
            lay_bystanders(env, role_names(env, cfg), rng)
        mujoco.mj_forward(env.model, d)
        rel = self.rel(env, env.sensors())
        view = env.pair_view(env.sensors(), "A", self.reference(env))
        return self.cfg_from_view(view, d.ctrl, pair), env, rel["z"], rel["mode"]


def set_reference(env, ctx) -> None:
    """The world's Y: a virtual table spot standing at the context pose (pair kind "spot"), else body B."""
    if ctx_pair(ctx)[1] == "spot":
        env.ref = Spot(float(ctx[0]), float(ctx[1]), float(ctx[2]))
    else:
        env.ref = "B"


def restore(env, state, ctrl, ctx):
    """Set a world to an archived state; in a pair world, fixture bases (model-level poses) come from the context."""
    for role, k in zip(("A", "B"), ctx_pair(ctx)):
        if is_fixture(k) and role in getattr(env, "fixtures", {}):
            env.place_fixture(role, *ctx[:3])
    set_reference(env, ctx)
    env.set_state(state, ctrl)
    mujoco.mj_forward(env.model, env.data)


def _spot_shape():
    from ..world.objects import SPOT
    return SPOT


def z_of(cfg: GConfig, kind=CC) -> np.ndarray:
    """Relational state (object units) of a metric configuration (inverse of cfg_from_z)."""
    sx = kind_shape(cfg.pair[0])
    sy = kind_shape(cfg.pair[1]) if kind == CC else _spot_shape()
    rx = max(sx.half[0], sx.half[1])
    pn = np.asarray(cfg.pXY) / np.array([sy.half[0] + rx, sy.half[1] + rx, sx.half[2] + sy.half[2]])
    pen = np.asarray(cfg.pEX) / sx.ext
    unit = GRIP_MAX if sx.kind == "compound" else sx.grasp_width
    return np.concatenate([pn, sym_code(cfg.yawXY, sx.sym), pen, axis_code(np.asarray(cfg.rEX)[:, CLOSING], sx.sym),
                           [cfg.width / unit, cfg.qx, cfg.qy]])



class _ConstDict(dict):
    def __init__(self, v):
        super().__init__()
        self.v = v

    def __getitem__(self, k):
        return self.v

    def get(self, k, default=None):
        return self.v
