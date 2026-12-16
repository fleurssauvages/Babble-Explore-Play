"""Hand of God for two bodies (roles X = A, Y = B) and the hand E, in the learning scene's world.

Each role is a free body of some shape or the moving part of a fixture.  There is no
intended contact mode: the configuration is placed, settled under gravity with the given
gripper command, and whatever physics produces is measured.

Placement rule (the same for every pairing): a fixture's base stands at the context pose and
its joint is set to the configuration's normalised value; a free Y stands on the table at
the context pose; a free X is placed relative to Y's frame (``pXY``); a free Y paired with a
fixture X is placed so that X relative to Y is ``pXY``.  The hand is placed relative to X.

In a scene (``world``), the roles are the scene's bodies A and B and every other body is a bystander: it stays
where a backdrop state (the parent node's, a recorded scene) has it unless it would overlap a role or the hand
(a body under X stays under it) or it rested on a role that moved; else it is laid on the table apart from them
(with whatever rests on it).

``precheck`` runs the purely geometric tests without simulating, so proposals can be
resampled cheaply; ``realize`` simulates the settle and rejects IK failures, contact
penetration and scenes still moving.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import mujoco
import numpy as np

from .env import width_to_ctrl, yaw_rot
from ..config import GRIP_MAX, PROBE, REACH
from .objects import VIEW_S, is_fixture, kind_shape, overlap, pair_world

GRIP_OPEN, GRIP_CLOSE, GRIP_HOLD = 0, 1, 2
PARK = (0.95, -0.55, 0.0)             # where an uninvolved free body waits (out of reach)


@dataclass
class Region:
    """Workspace region from which the anchor body's world pose is drawn (x, y, yaw)."""
    x: tuple = (0.45, 0.60)
    y: tuple = (-0.10, 0.10)
    yaw: tuple = (-0.3, 0.3)

    def sample(self, rng) -> np.ndarray:
        return np.array([rng.uniform(*self.x), rng.uniform(*self.y), rng.uniform(*self.yaw)])


TRAIN_REGION = Region()
_UNSETTLED = 4.0 * PROBE["rest_speed"]
HAND_MIN_Z = 0.012                    # pinch point above the table (gripper geometry)


@dataclass
class GConfig:
    pXY: np.ndarray        # X relative to Y (Y's gravity-aligned frame), metres
    yawXY: float
    pEX: np.ndarray        # hand (pinch point) relative to X, metres, in X's yaw frame
    rEX: np.ndarray        # the hand's full rotation in X's yaw frame (any orientation: 6-DoF Hand of God)
    width: float           # initial finger opening (m)
    grip: int              # gripper command: open / close / hold the opening
    pair: tuple            # kinds of X and Y (shape or fixture)
    qx: float = 0.0        # normalised joint value of X / Y when they are moving parts
    qy: float = 0.0
    park: bool = False     # place a free Y out of reach (state primitives: Y plays no part)
    virtual_y: bool = False  # Y is a virtual reference on the table at the context pose (X placed relative to it)
    tilt_x: np.ndarray | None = None           # body rotations relative to their own yaw frames
    tilt_y: np.ndarray | None = None
    backdrop: tuple | None = None              # a scene state (state, ctrl) this configuration was read from, exact
    ctx: np.ndarray | None = None              # ... and its context (where Y, or its table spot, stood)

    def copy(self) -> "GConfig":
        return replace(self, pXY=np.array(self.pXY, float), pEX=np.array(self.pEX, float),
                       rEX=np.array(self.rEX, float))

    def grip_ctrl(self) -> float:
        if self.grip == GRIP_CLOSE:
            return 0.0
        if self.grip == GRIP_OPEN:
            return 255.0
        return float(width_to_ctrl(self.width))


def _frame(env, n):
    """World position and yaw of a body's frame (after kinematics)."""
    bid = int(mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_BODY, f"cube{n}"))
    R = env.data.xmat[bid].reshape(3, 3)
    return env.data.xpos[bid].copy(), float(np.arctan2(R[1, 0], R[0, 0]))


def _place(env, cfg: GConfig, ctx, lift: float = 0.0):
    """Place both roles (and fixtures' joints) in env.data; return (pA, yawA) of X's frame.  ``lift``: a free
    Y stands this much above the table (on what supports it in the backdrop, _lift)."""
    tx, ty = cfg.pair
    sx, sy = kind_shape(tx), kind_shape(ty)
    x0, y0, yaw0 = ctx[:3]
    d, m = env.data, env.model
    env.ref = "B"                                    # Y's role in pair views (a Spot when there is no body B)

    def place_free(role, shape, pos, yaw, tilt):
        pos[2] = max(pos[2], shape.floor_clearance(tilt))
        if tilt is None:
            env.place(role, pos[0], pos[1], yaw, pos[2])
        else:
            quat = np.empty(4)
            mujoco.mju_mat2Quat(quat, (yaw_rot(yaw) @ tilt).reshape(-1))
            env.place_cube(role, pos[0], pos[1], yaw, pos[2], quat=quat)

    if ty == "spot":
        from .objects import SPOT, Spot
        env.ref = Spot(float(x0), float(y0), float(yaw0))
        if is_fixture(tx):
            env.place_fixture("A", x0, y0, yaw0)
            env.set_joint("A", cfg.qx)
            mujoco.mj_kinematics(m, d)
            return _frame(env, "A")
        pB, yawB = np.array([x0, y0, -SPOT.half[2]]), yaw0
        pA = pB + yaw_rot(yawB) @ np.array(cfg.pXY, float)
        place_free("A", sx, pA, yawB + cfg.yawXY, cfg.tilt_x)
        return pA, yawB + cfg.yawXY
    if is_fixture(ty):
        env.place_fixture("B", x0, y0, yaw0)
        env.set_joint("B", cfg.qy)
    if is_fixture(tx):
        env.place_fixture("A", x0, y0, yaw0)
        env.set_joint("A", cfg.qx)
    mujoco.mj_kinematics(m, d)
    if is_fixture(tx):
        pA, yawA = _frame(env, "A")
        if cfg.park and not is_fixture(ty):
            env.place("B", *PARK)
        elif not is_fixture(ty):                     # free Y such that X relative to Y is pXY
            yawB = yawA - cfg.yawXY
            pB = pA - yaw_rot(yawB) @ np.asarray(cfg.pXY, float)
            place_free("B", sy, pB, yawB, cfg.tilt_y)
        return pA, yawA
    if cfg.virtual_y:
        from .objects import SPOT
        pB, yawB = np.array([x0, y0, -SPOT.half[2]]), yaw0
        if not is_fixture(ty):
            env.place("B", *PARK)
    elif is_fixture(ty):
        pB, yawB = _frame(env, "B")
    else:
        pB, yawB = np.array([x0, y0, sy.floor_clearance(cfg.tilt_y) + lift]), yaw0
        place_free("B", sy, pB, yawB, cfg.tilt_y)
    pXY = np.array(cfg.pXY, float)
    pA = pB + yaw_rot(yawB) @ pXY
    yawA = yawB + cfg.yawXY
    place_free("A", sx, pA, yawA, cfg.tilt_x)
    return pA, yawA


HALF_TURN = np.diag([-1.0, -1.0, 1.0])     # about the approach axis: the same grasp, fingers swapped


def teleport_ik(env, pE, RE, q_hint=None):
    """Joint angles putting the hand at (pE, RE) (the arm is teleported there, no motion is planned): tried from
    the hint and from home, with the hand as given and turned by half a turn about its approach axis (the
    symmetric gripper makes the same contacts)."""
    from .env import HOME_Q
    for R in (RE, RE @ HALF_TURN):
        for q0 in ((q_hint, HOME_Q) if q_hint is not None else (HOME_Q,)):
            q, ok = env.solve_ik(pE, R, q0)
            if ok:
                return q, True
    return None, False


def precheck(cfg: GConfig, ctx) -> str | None:
    """Geometric tests that need no simulation (free-body interpenetration, reach)."""
    tx, ty = cfg.pair
    if not is_fixture(tx) and not is_fixture(ty) and not cfg.virtual_y:
        sx, sy = kind_shape(tx), kind_shape(ty)
        pXY = np.array(cfg.pXY, float)
        pXY[2] = max(pXY[2], sx.half[2] - sy.half[2])
        if cfg.tilt_x is None and cfg.tilt_y is None and overlap(pXY, cfg.yawXY, sx, sy):
            return "overlap"
        pA = np.array(ctx[:2]) + yaw_rot(ctx[2])[:2, :2] @ pXY[:2]
        if not (REACH[0] < np.hypot(pA[0], pA[1]) < REACH[1]):
            return "out_of_reach"
    return None


def role_names(env, cfg: GConfig) -> list[str]:
    """The scene bodies playing roles: X (A), and Y (B) unless Y is virtual or a table spot."""
    roles = ["A"]
    if not cfg.virtual_y and not cfg.park and cfg.pair[1] != "spot" and "B" in env.cubes:
        roles.append("B")
    return roles


def lay_bystanders(env, roles, rng, backdrop=None, *, clearance: float = 0.03) -> bool:
    """Every free body that plays no role: where ``backdrop`` (a state of env) has it unless it would overlap a
    role or the hand where they are now (in 3-D: a body under a role stays under it), or it rested on a role
    that moved; else laid on the table apart from them (a body resting on one that is moved is moved too).
    False when nothing fits."""
    from .scenes import table_spot_fn
    d = env.data
    others = [n for n in env.free if n not in roles]
    if not others:
        return True
    half = {n: np.asarray(env.shape(n).half, float) for n in env.free}
    radius = {n: float(np.hypot(*half[n][:2])) for n in env.free}
    mujoco.mj_kinematics(env.model, d)
    pinch, _ = env.hand_pose()
    new = {n: d.qpos[env.cube_qadr[n]:env.cube_qadr[n] + 3].copy() for n in roles}
    keep = set()
    if backdrop is not None:
        scratch = getattr(env, "_backdrop", None)
        if scratch is None:
            scratch = env._backdrop = mujoco.MjData(env.model)
        env.set_state(backdrop[0], backdrop[1], data=scratch)
        old = {n: scratch.qpos[env.cube_qadr[n]:env.cube_qadr[n] + 7].copy() for n in env.free}

        def over(a, pa, b, pb, slack=0.0):               # footprints overlap (xy) and heights overlap (z)
            return (np.linalg.norm(pa[:2] - pb[:2]) < radius[a] + radius[b] + slack
                    and abs(pa[2] - pb[2]) < half[a][2] + half[b][2] - 0.002)

        def rests_on(a, b):                              # a stood on b in the backdrop
            return (np.linalg.norm(old[a][:2] - old[b][:2]) < radius[a] + radius[b]
                    and old[a][2] > old[b][2] + 0.5 * (half[a][2] + half[b][2]))
        moved = {r for r in roles if np.linalg.norm(new[r] - old[r][:3]) > 0.002}
        keep = {n for n in others
                if not any(over(n, old[n], r, new[r], clearance) for r in roles)
                and not (np.linalg.norm(old[n][:2] - pinch[:2]) < radius[n] + 0.04
                         and pinch[2] < old[n][2] + half[n][2] + 0.02)
                and not any(rests_on(n, r) for r in moved)}
        changed = True
        while changed:                                   # a body resting on one that moves moves too
            changed = False
            for n in sorted(keep):
                if any(rests_on(n, o) for o in others if o not in keep):
                    keep.discard(n)
                    changed = True
        for n in keep:
            a, v = env.cube_qadr[n], env.cube_dadr[n]
            d.qpos[a:a + 7] = old[n]
            d.qvel[v:v + 6] = 0.0
    taken = [(new[n][:2], radius[n]) for n in roles] + [(pinch[:2].copy(), 0.05)]
    taken += [(d.qpos[env.cube_qadr[n]:env.cube_qadr[n] + 2].copy(), radius[n]) for n in keep]
    spot = table_spot_fn(env)
    for n in others:
        if n in keep:
            continue
        for _ in range(200):
            p = np.array(spot(rng))
            if all(np.linalg.norm(p - q) > radius[n] + r + clearance for q, r in taken):
                break
        else:
            return False
        env.place(n, float(p[0]), float(p[1]), env.shape(n).sample_yaw(rng))
        taken.append((p, radius[n]))
    return True


def _lift(env, cfg: GConfig, ctx, backdrop) -> float:
    """How far above the table a free Y stood in the backdrop where the context puts it (resting on another
    body: a proposal keeps the target on its support), 0 elsewhere."""
    ty = cfg.pair[1]
    if ty == "spot" or is_fixture(ty) or cfg.virtual_y or "B" not in env.free:
        return 0.0
    scratch = getattr(env, "_backdrop", None)
    if scratch is None:
        scratch = env._backdrop = mujoco.MjData(env.model)
    env.set_state(backdrop[0], backdrop[1], data=scratch)
    pB = scratch.qpos[env.cube_qadr["B"]:env.cube_qadr["B"] + 3]
    if np.hypot(pB[0] - ctx[0], pB[1] - ctx[1]) > 0.005:
        return 0.0
    lift = float(pB[2] - kind_shape(ty).floor_clearance(cfg.tilt_y))
    return lift if lift > 0.005 else 0.0


def realize(cfg: GConfig, ctx, *, q_hint=None, settle_s: float = 0.15, check_speed: bool = True, world=None,
            backdrop=None, rng=None):
    """Return (env, state, ctrl, pair-view sensors) or a failure string.  ``world``: the scene to realise cfg in
    (default: the two-body world of cfg's kinds), its other bodies placed from ``backdrop`` (lay_bystanders)."""
    why = precheck(cfg, ctx)
    if why:
        return why
    env = world if world is not None else pair_world(*cfg.pair)
    d, m = env.data, env.model
    mujoco.mj_resetData(m, d)
    lift = _lift(env, cfg, ctx, backdrop) if world is not None and backdrop is not None else 0.0
    pA, yawA = _place(env, cfg, ctx, lift)
    if not (REACH[0] < np.hypot(pA[0], pA[1]) < REACH[1] + 0.1):
        return "out_of_reach"
    pE = pA + yaw_rot(yawA) @ np.asarray(cfg.pEX, float)
    RE = yaw_rot(yawA) @ np.asarray(cfg.rEX, float)
    if pE[2] < HAND_MIN_Z:
        return "ee_below_table"
    if env.floating:                         # the floating hand goes anywhere the arm could take it
        from .reach import reach_map
        if not bool(reach_map().reachable(pE, RE)):
            return "unreachable"
        env.set_hand(pE, RE)
    else:                                    # the arm teleported there
        q, ok = teleport_ik(env, pE, RE, q_hint)
        if not ok:
            return "ik"
        d.qpos[env.arm_qadr] = q
        d.ctrl[:7] = q
    d.qpos[env.finger_qadr] = float(np.clip(cfg.width, 0.0, GRIP_MAX)) / 2
    d.ctrl[env.gi] = cfg.grip_ctrl()
    if world is not None and not lay_bystanders(env, role_names(env, cfg),
                                                rng if rng is not None else np.random.default_rng(), backdrop):
        return "crowded"
    mujoco.mj_forward(m, d)
    if env.bad_penetration(d):
        return "penetration"
    mujoco.mj_step(m, d, nstep=max(1, int(settle_s / env.dt)))
    view = env.pair_view(env.sensors(d), "A", getattr(env, "ref", "B"))
    if check_speed:
        speeds = (np.linalg.norm(view[VIEW_S.A_vel]), np.linalg.norm(view[VIEW_S.B_vel]))
        if any(speed / kind_shape(kind).length > _UNSETTLED for speed, kind in zip(speeds, cfg.pair)):
            return "unsettled"
        if world is not None and any(np.linalg.norm(d.qvel[env.cube_dadr[n]:env.cube_dadr[n] + 3])
                                     / env.shape(n).length > _UNSETTLED for n in env.free):
            return "unsettled"
    d.time = 0.0
    return env, env.get_state(d), d.ctrl.copy(), view
