"""Transit: a collision-free path of the floating hand (and the body it carries) to a hand pose.

The Hand-of-God motor's hops are straight lines.  Along a validated edge of a primitive's roadmap that is
what exploration checked; but entering the roadmap from wherever the hand is (play, tasks) is a straight line
nobody checked, and it can sweep the carried body through another one (e.g. into the side of the body it is to
be put on).  ``plan_transit`` replaces that line by waypoints found by RRT-Connect over hand poses, with a
purely kinematic check: the hand (and the carried body, rigidly with it) posed in a scratch copy of the world,
collision detection only, no dynamics.  A pose is valid when every pair of bodies that was not already touching
when the hop started keeps a clearance: half the remaining distance to the target, at most ``TRANSIT['clear']``
(less ``TRANSIT['tol']``).  What touches at the start, such as the grip, may keep touching; the target pose
itself is not checked (a node may ask for a contact), and the narrowing clearance makes a contact the target
asks for come along its normal (a carried body put down from above, not slid in at the height it rests at:
the real motion is not exactly the planned one).  Rotations are taken
along the start-to-target rotation (as the straight hop turns), positions anywhere in a box around both.
"""
from __future__ import annotations

import mujoco
import numpy as np

from ..config import TRANSIT
from ..world.geometry import mat_rotvec, rotvec_mat
from ..world.objects import PINCH


def _quat(R) -> np.ndarray:
    q = np.empty(4)
    mujoco.mju_mat2Quat(q, np.asarray(R, float).reshape(-1))
    return q


class _Checker:
    """Pose validity in a scratch copy of the world: the hand at a pose, the carried body following it."""

    def __init__(self, env, held: str | None) -> None:
        self.env = env
        m = getattr(env, "_transit_model", None)
        if m is None:                    # a copy whose contacts are reported up to the clearance away
            import copy
            m = env._transit_model = copy.deepcopy(env.model)
            m.geom_margin[:] = np.maximum(m.geom_margin, TRANSIT["clear"])
            m.geom_gap[:] = 0.0
        self.m = m
        self.d = mujoco.MjData(self.m)
        self.d.qpos[:] = env.data.qpos
        self.d.qvel[:] = 0.0
        self.d.mocap_pos[:], self.d.mocap_quat[:] = env.data.mocap_pos, env.data.mocap_quat
        pE, RE = env.hand_pose()
        self.held = None
        if held is not None and held in getattr(env, "cube_qadr", {}):
            a = env.cube_qadr[held]
            pX = np.array(env.data.qpos[a:a + 3])
            RX = np.empty(9)
            mujoco.mju_quat2Mat(RX, env.data.qpos[a + 3:a + 7])
            RX = RX.reshape(3, 3)
            self.held = (a, RE.T @ (pX - pE), RE.T @ RX)        # X in the pinch frame
        mujoco.mj_fwdPosition(self.m, self.d)
        self.allowed = self._pairs(TRANSIT["tol"])               # touching at the start: allowed to keep touching

    def _pairs(self, below: float) -> set:
        out = set()
        bid = self.m.geom_bodyid
        for i in range(self.d.ncon):
            c = self.d.contact[i]
            if c.dist < below:
                out.add(frozenset((int(bid[c.geom1]), int(bid[c.geom2]))))
        return out

    def ok(self, p, R, need: float = TRANSIT["clear"]) -> bool:
        a = self.env.hand_qadr
        self.d.qpos[a:a + 3] = p - R @ PINCH
        self.d.qpos[a + 3:a + 7] = _quat(R)
        if self.held is not None:
            b, pXE, RXE = self.held
            self.d.qpos[b:b + 3] = p + R @ pXE
            self.d.qpos[b + 3:b + 7] = _quat(R @ RXE)
        mujoco.mj_fwdPosition(self.m, self.d)
        return not (self._pairs(need - TRANSIT["tol"]) - self.allowed)


class _Path:
    """Poses parametrised by (position, s): the rotation is R0 turned by the fraction s of the start-to-target
    rotation."""

    def __init__(self, R0, R1) -> None:
        self.R0, self.w = np.asarray(R0, float), mat_rotvec(np.asarray(R1, float) @ np.asarray(R0, float).T)
        self.angle = float(np.linalg.norm(self.w))

    def R(self, s: float):
        return rotvec_mat(self.w * s) @ self.R0

    def n(self, a, b) -> int:
        return max(1, int(np.ceil(max(np.linalg.norm(b[:3] - a[:3]) / TRANSIT["step"],
                                      abs(b[3] - a[3]) * self.angle / TRANSIT["rot_step"]))))


def plan_transit(env, p0, R0, p1, R1, held: str | None, rng=None) -> list | None:
    """Waypoints (p, R) from the hand pose (p0, R0) to (p1, R1), the last one being the target; [target] when the
    straight line is clear, None when no path was found (the caller keeps the straight hop)."""
    chk = _Checker(env, held)
    path = _Path(R0, R1)
    a, b = np.r_[np.asarray(p0, float), 0.0], np.r_[np.asarray(p1, float), 1.0]

    def need(x) -> float:
        return min(TRANSIT["clear"], 0.5 * float(np.linalg.norm(x[:3] - b[:3])))

    if not chk.ok(p0, R0, need(a)):                           # already near a body: it may stay that near
        chk.allowed |= chk._pairs(need(a) - TRANSIT["tol"])

    def valid(x) -> bool:
        return chk.ok(x[:3], path.R(x[3]), need(x))

    def clear(u, v, end: bool = False) -> bool:
        n = path.n(u, v)
        for k in range(1, n + (0 if end else 1)):             # (the target pose itself is not checked)
            if not valid(u + (v - u) * k / n):
                return False
        return True

    if clear(a, b, end=True):
        return [(np.asarray(p1, float), np.asarray(R1, float))]
    rng = np.random.default_rng(0) if rng is None else rng
    lo = np.minimum(a[:3], b[:3]) - TRANSIT["margin"]
    hi = np.maximum(a[:3], b[:3]) + TRANSIT["margin"]
    lo[2] = max(lo[2], 0.0)
    trees = [([a], [-1]), ([b], [-1])]                        # (nodes, parents): from the start, from the target

    def extend(tree, x):
        nodes, parents = tree
        d = np.array([np.linalg.norm(n[:3] - x[:3]) + abs(n[3] - x[3]) * 0.1 for n in nodes])
        i = int(np.argmin(d))
        y = nodes[i] + (x - nodes[i]) * min(1.0, TRANSIT["extend"] / max(d[i], 1e-9))
        if not valid(y) or not clear(nodes[i], y):
            return None
        nodes.append(y)
        parents.append(i)
        return len(nodes) - 1

    def connect(tree, x):
        while True:
            j = extend(tree, x)
            if j is None:
                return None
            if np.allclose(tree[0][j], x):
                return j

    def chain(tree, j):
        out = []
        while j >= 0:
            out.append(tree[0][j])
            j = tree[1][j]
        return out

    for it in range(TRANSIT["iters"]):
        x = np.r_[rng.uniform(lo, hi), rng.uniform(0.0, 1.0)]
        t_a, t_b = trees[it % 2], trees[1 - it % 2]
        j = extend(t_a, x)
        if j is None:
            continue
        k = connect(t_b, t_a[0][j])
        if k is None:
            continue
        ends = (chain(t_a, j), chain(t_b, k))
        if it % 2:
            ends = ends[::-1]
        pts = ends[0][::-1] + ends[1][1:]                     # start ... target
        # shortcut: from each waypoint, straight to the farthest one in clear sight
        short, i = [pts[0]], 0
        while i < len(pts) - 1:
            j = len(pts) - 1
            while j > i + 1 and not clear(pts[i], pts[j], end=(j == len(pts) - 1)):
                j -= 1
            short.append(pts[j])
            i = j
        return [(x[:3].copy(), path.R(x[3])) for x in short[1:]]
    return None
