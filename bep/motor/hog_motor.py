"""The Hand-of-God motor: an ideal hand that goes where it is told, within the robot's reach.

Learning (explore, play) moves the floating hand (bep.world.objects, body "float") with this motor instead
of Spike-MPPI; the robot and its controller come in at validation and in the final tasks.

* ``HandMotor``: the hand moves in a straight line, speed-limited (``HOG['v_max']``, ``HOG['w_max']``),
  toward a hand pose.  A hop's target must lie in the robot's reachability map (bep.world.reach); the short
  straight path to it is not checked (a hand resting just outside the map must be able to come back).
* ``hand_target``: where a graph node of a primitive puts the hand, given the current scene.  The node's
  configuration says where X is relative to Y and the hand relative to X (bep.explore.primitive).  If the
  hand holds X (a hand relation on X holds), X is carried to its place relative to Y with the current grip;
  otherwise the hand goes to its place relative to X.  Dimensions the primitive does not use (a hand-object
  primitive's X position on the table) keep their current value.
* a *hop* to a node: its hand pose (fixed in the world when the hop starts) and its gripper command
  (open, close, hold an opening): a body in hand is gripped tighter before it is carried; otherwise the
  command is applied on arrival.
  A hop that enters the roadmap (``run_primitive_hop``: no validated edge leads to its node) follows a path
  planned around the bodies instead of the straight line (bep.motor.transit).
* ``hog_validate``: exploration's forward validation of a backward candidate (one hop toward the target
  node), with the same success test as with Spike-MPPI; ``run_primitive_hog``: a whole call, validated
  motions replayed exactly (straight hops along the primitive's roadmap) and everything else (reaching the
  graph) planned by Spike-MPPI on the floating hand with Phi and the barrier (bep.motor.hand_mppi).
"""
from __future__ import annotations

import mujoco
import numpy as np

from ..config import CONTROL_DT, EXEC, EXPLORE, GRIP_MAX, HOG, SUBSTEPS, TABLE
from ..world.env import yaw_rot
from ..world.geometry import mat_rotvec, quat_to_mat, rotvec_mat
from ..world.graph import BreakWatch, relation_graph
from ..world.objects import VIEW_S, at_rest
from ..world.reach import reach_map
from ..world.relations import CC, HC

_EPS = 1e-6          # cost-to-go tolerance: a node of lower cost-to-go (or, entering the graph, the entry itself)


class HandMotor:
    def __init__(self, env):
        assert env.floating, "the Hand-of-God motor moves the floating hand"
        self.env = env
        d = env.data
        self.p = d.mocap_pos[env.mocap_id].copy()
        q = d.mocap_quat[env.mocap_id].copy()
        R = np.empty(9)
        mujoco.mju_quat2Mat(R, q)
        from ..world.objects import PINCH
        self.R = R.reshape(3, 3)
        self.p = self.p + self.R @ PINCH                     # the target's pinch point
        self.dt = CONTROL_DT

    def step_toward(self, p_t, R_t) -> bool:
        """One control step toward the hand pose (p_t, R_t).  Returns arrived."""
        dp = np.asarray(p_t, float) - self.p
        n = float(np.linalg.norm(dp))
        vmax = HOG["v_max"] * self.dt
        p = self.p + (dp if n <= vmax else dp * vmax / n)
        w = mat_rotvec(np.asarray(R_t, float) @ self.R.T)
        a = float(np.linalg.norm(w))
        wmax = HOG["w_max"] * self.dt
        R = (rotvec_mat(w) if a <= wmax else rotvec_mat(w * wmax / a)) @ self.R
        self.p, self.R = p, R
        self.env.move_hand(p, R)
        mujoco.mj_step(self.env.model, self.env.data, nstep=SUBSTEPS)
        return n <= vmax and a <= wmax

    def hold(self) -> None:
        mujoco.mj_step(self.env.model, self.env.data, nstep=SUBSTEPS)


def _frame(view, which: str):
    """World position and yaw of role A or B from a pair view."""
    p = view[getattr(VIEW_S, f"{which}_pos")]
    q = view[getattr(VIEW_S, f"{which}_quat")]
    w, x, y, z = q
    return np.asarray(p, float), float(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))


def holding(rel, view=None) -> bool:
    """The hand holds X: the grip of a relation under which X follows the hand (a carry relation, learned by
    its persistence) holds, whatever X rests on (Relation.holds_f, Primitive.rel's "held"): the grip that is to
    lift X counts.  With the pair ``view``, the Hand-of-God motor's own test too: both fingers touch X (a learned
    grip may not say whether the fingers close on X, and an open hand around X does not take X along)."""
    held = bool(rel["held"])
    if held and view is not None:
        held = bool(view[VIEW_S.lf_A] > 0 and view[VIEW_S.rf_A] > 0)
    return held


def hand_target(prim, env, view, rel, cfg):
    """The hand pose a node configuration asks for in the current scene (see the module docstring)."""
    pA, yawA = _frame(view, "A")
    pB, yawB = _frame(view, "B")
    pE, RE = env.hand_pose()
    keep_xy = prim.kind == HC and not prim.x_is_part             # X stays where it is, lifted above its support
    if holding(rel, view):
        # X carried to its place relative to Y, the hand keeping its current grip on X
        if keep_xy:                            # the node's height above the table, above what X stands over
            from ..world.objects import SPOT
            top = env.support_top(pA, view[VIEW_S.A_ext])
            pX, yawX = np.array([pA[0], pA[1], top + cfg.pXY[2] - SPOT.half[2]]), yawA
        else:
            pX, yawX = pB + yaw_rot(yawB) @ np.asarray(cfg.pXY, float), yawB + cfg.yawXY
        Rx_now = quat_to_mat(view[VIEW_S.A_quat])
        Rx_new = yaw_rot(yawX)
        if cfg.tilt_x is not None:
            Rx_new = Rx_new @ cfg.tilt_x
        return pX + Rx_new @ (Rx_now.T @ (pE - pA)), Rx_new @ (Rx_now.T @ RE)
    return pA + yaw_rot(yawA) @ np.asarray(cfg.pEX, float), yaw_rot(yawA) @ np.asarray(cfg.rEX, float)


class Hop:
    """Go to a node: its hand pose, then its gripper command (applied on arrival, given HOG['grip_s'] to act):
    the fingers close around a body once they are there, and a carried body is let go once it is in place.
    The pose target is fixed in the world when the hop starts (where the node puts the hand in the scene as it
    is then): a target that followed X would chase a body the hand pushes instead of holding.  ``transit``: X's
    name, the way there planned around the bodies (a graph entry: no validated edge leads there)."""

    def __init__(self, env, motor, prim, cfg, transit: str | None = None):
        self.env, self.motor, self.prim, self.cfg = env, motor, prim, cfg
        self.target, self.t_grip, self.phase = None, 0.0, "move"
        self.transit, self.waypoints = transit, []            # transit: X's name, plan the way (bep.motor.transit)

    def step(self, view, rel) -> str:
        """One control step: "moving", "gripping", "done" or "unreachable"."""
        if self.phase == "move":
            if self.target is None:
                self.target = hand_target(self.prim, self.env, view, rel, self.cfg)
                if not bool(reach_map().reachable(*self.target)):
                    return "unreachable"
                if self.transit is not None:
                    from .transit import plan_transit
                    held = self.transit if holding(rel, view) else None
                    way = plan_transit(self.env, self.motor.p, self.motor.R, *self.target, held)
                    self.waypoints = list(way[:-1]) if way else []
            if self.waypoints:
                if self.motor.step_toward(*self.waypoints[0]):
                    self.waypoints.pop(0)
                return "moving"
            if self.motor.step_toward(*self.target):
                self.env.data.ctrl[self.env.gi] = self.cfg.grip_ctrl()
                self.phase = "grip"
            return "moving"
        self.motor.hold()
        self.t_grip += self.motor.dt
        return "done" if self.t_grip >= HOG["grip_s"] else "gripping"


class MacroHop:
    """Replay a forward-arm edge's recorded motor command (bep.explore.explore._forward): a straight move of the
    hand (stored in X's yaw frame, turned into X's current frame when the replay starts) with its turn, at
    babble's speed, or a finger command; then the scene settles as it did when the edge was found.  This is how
    a push found forward is executed: the hand moves through where X is, which no hop to a hand pose relative to
    X can say."""

    def __init__(self, env, motor, cmd):
        from ..config import BABBLE
        from ..babble.probe import _steps
        self.env, self.motor, self.cmd = env, motor, np.asarray(cmd, float)
        self.kind = int(round(self.cmd[0]))
        self.n_cmd = _steps(BABBLE["move_s"] if self.kind == 1 else BABBLE["grip_s"])
        self.n_settle = max(1, int(round(EXPLORE["fwd_settle_s"] / motor.dt)))
        self.k, self.path = 0, None

    def step(self, view, rel) -> str:
        """One control step: "moving", "done" or "unreachable"."""
        if self.path is None:
            if self.kind == 1:
                from ..world.hog import HAND_MIN_Z
                _, yawA = _frame(view, "A")
                p0, R0 = self.motor.p.copy(), self.motor.R.copy()
                p1 = p0 + yaw_rot(yawA) @ self.cmd[1:4]
                p1[2] = max(p1[2], HAND_MIN_Z + 0.005)
                R1 = rotvec_mat(np.array([0.0, 0.0, self.cmd[4]])) @ R0
                if not bool(reach_map().reachable(p1, R1)):
                    return "unreachable"
                self.path = (p0, p1, R0)
            else:
                self.env.data.ctrl[self.env.gi] = float(self.cmd[5])
                self.path = ()
        self.k += 1
        if self.k <= self.n_cmd and self.kind == 1:
            p0, p1, R0 = self.path
            a = self.k / self.n_cmd
            self.motor.step_toward(p0 + a * (p1 - p0), rotvec_mat(np.array([0.0, 0.0, a * self.cmd[4]])) @ R0)
            return "moving"
        self.motor.hold()
        return "done" if self.k >= self.n_cmd + self.n_settle else "moving"


# ------------------------------------------------------------------ exploration: forward validation
def hog_validate(prim, env, rel0, task, out, view_fn):
    """One hop toward the task's target node (configuration ``task['cfg_target']``) from the realised state;
    success = the goal held, or a solved node of cost-to-go <= task['D_max'] reached within eps (in the
    current mode), as with Spike-MPPI (bep.explore.explore._validate)."""
    from ..explore.explore import TRANSIENT
    Zs, Ms, Ds, ids = task["solved"]
    eligible = Ds <= task["D_max"] + _EPS
    by_mode = {}
    m0 = int(rel0["mode"])
    motor = HandMotor(env)
    macro = task.get("cmd") is not None and int(round(task["cmd"][0])) > 0
    hop = MacroHop(env, motor, task["cmd"]) if macro else Hop(env, motor, prim, task["cfg_target"])
    traj_z, traj_m = [rel0["z"]], [m0]
    goal_hold, dt = 0, motor.dt
    best, since = np.inf, 0
    stall_steps = int(round(EXPLORE["stall_s"] / dt))
    rel, view = rel0, view_fn()
    for step in range(task["max_steps"]):
        st = hop.step(view, rel)
        if st == "unreachable":
            out["status"] = "fail:unreachable"
            return out
        out["sim_steps"] = step + 1
        view = view_fn()
        rel = prim.rel(env, view, VIEW_S)
        m = int(rel["mode"])
        traj_z.append(rel["z"])
        traj_m.append(TRANSIENT if prim.transient(rel) else m)
        why = prim.failed(rel)
        if why:
            out["status"] = "fail:" + why
            return out
        goal_hold = goal_hold + 1 if bool(prim.is_goal(rel)) and bool(at_rest(view, in_hand=True)) else 0   # (it stays)
        reached, Dj = -1, np.inf
        if goal_hold * dt >= EXPLORE["goal_hold_s"]:
            reached, Dj = -2, 0.0
        elif m != prim.goal_mode:
            if m not in by_mode:
                sel = np.nonzero((Ms == m) & eligible)[0]
                by_mode[m] = (Zs[sel], Ds[sel], ids[sel])
            candidates, costs, indices = by_mode[m]
            if len(candidates):
                dd = prim.distance(rel["z"], candidates, m)
                hit = np.flatnonzero(dd < EXPLORE["eps"])
                if len(hit):
                    b = hit[np.argmin(costs[hit])]
                    reached, Dj = int(indices[b]), float(costs[b])
        if reached != -1:
            out.update(status="success", z0=rel0["z"], m0=m0, reached=reached, D_reached=Dj, cost=(step + 1) * dt,
                       traj_z=np.array(traj_z), traj_m=np.array(traj_m), dt=dt)
            return out
        if st == "done":                                     # the hop is over and nothing was reached
            out["status"] = "fail:missed"
            return out
        if macro:                                            # a replayed command has its own length: no stall test
            continue
        d = float(prim.goal_gap(rel["z"], task["z_target"])) if task["m_target"] == prim.goal_mode else \
            float(prim.distance(rel["z"], task["z_target"], task["m_target"]))
        d += EXEC["hop_mode_penalty"] * (m != task["m_target"])
        if d < best * (1.0 - EXPLORE["stall_rel"]):
            best, since = d, 0
        elif st == "moving":
            since += 1
            if since >= stall_steps:
                out["status"] = "fail:stalled"
                return out
    out["status"] = "fail:timeout"
    return out


# ------------------------------------------------------------------ execution of a call
def _hand_ctl(env):
    """The floating hand's Spike-MPPI (one per world; one thread inside pool workers)."""
    ctl = getattr(env, "_hand_ctl", None)
    if ctl is None:
        import multiprocessing as mp
        import os
        from .hand_mppi import HandMPPI
        from .mppi import MPPIConfig
        threads = 1 if mp.current_process().name != "MainProcess" else min(8, os.cpu_count() or 1)
        ctl = env._hand_ctl = HandMPPI(env, MPPIConfig(threads=threads, seed=0, horizon=HOG["horizon"],
                                                       replan_max=HOG["replan"], replan_drift=HOG["drift"],
                                                       rollout_substeps=HOG["substeps"]))
    return ctl


# ------------------------------------------------------------------ what a call leaves for the cognitive map
class CallTrace:
    """A call's last QMAP['trace_s'] seconds of states outside the goal mode (every QMAP['trace_every'] control
    steps), labelled once the goal holds with the time left until it first held: upper bounds on the time-to-goal
    along a real execution, which the map's refit uses where the explored graphs are thin (bep.explore.qmap)."""

    def __init__(self, dt: float):
        from collections import deque
        from ..config import QMAP
        self.dt, self.every = dt, max(1, int(QMAP["trace_every"]))
        self.buf = deque(maxlen=max(1, int(round(QMAP["trace_s"] / (dt * self.every)))))

    def add(self, k: int, z, in_goal: bool) -> None:
        if k % self.every == 0 and not in_goal:
            self.buf.append((k, np.round(np.asarray(z, float), 3)))

    def labelled(self, k_goal: int) -> dict:
        """{"z": [[...]], "L": [...]}: the states before step ``k_goal`` (the goal's first step of its final hold)."""
        rows = [(z, (k_goal - k) * self.dt) for k, z in self.buf if k < k_goal]
        return {"z": [z.tolist() for z, _ in rows], "L": [round(float(t), 3) for _, t in rows]}


# ------------------------------------------------------------------ diagnostics: a per-step log of the executor
import os as _os
_STEP_LOG = _os.environ.get("BEP_EXEC_LOG")           # a JSONL path: one line per control step (off by default)


def _log_step(env, cost, prim, x, target, k, view, rel, mode, phi, hold, aim) -> None:
    """One control step's cost terms: mode, Phi as used and the map's network value before the goal mode's zero,
    the goal reward's share (nearest validated goal instance), the goal test, rest, the hand's position."""
    import json
    from ..world.objects import at_rest
    from .costs import goal_distance
    z = rel["z"]
    f = cost.field
    net = float(f.raw_value(z, -1)) if hasattr(f, "raw_value") else None
    share = dmin = None
    if cost.goals is not None:
        G, w_open, scale = cost.goals[:3]
        d = goal_distance(prim, np.asarray(z)[None], G, w_open)
        dmin = float(d.min())
        share = float((cost.goal_w * np.exp(-d / scale)).max())
    hand = env.data.xpos[env.model.body("hand").id] if "hand" in [env.model.body(i).name for i in range(env.model.nbody)] else None
    row = dict(call=f"{prim.name}({x},{target if isinstance(target, str) else 'spot'})", t=round(k * CONTROL_DT, 3),
               mode=int(mode), goal_mode=int(prim.goal_mode), is_goal=bool(prim.is_goal(rel)),
               rest=bool(at_rest(view, in_hand=True)), hold=int(hold), phi=phi, phi_net=net, goal_d=dmin,
               goal_share=share, waypoint=aim is not None, held=bool(rel.get("held", False)),
               hand=None if hand is None else [round(float(v), 4) for v in hand],
               grip=float(env.data.ctrl[env.gi]))
    with open(_STEP_LOG, "a") as fh:
        fh.write(json.dumps(row) + "\n")


def run_primitive_hog(env, R, prim, field, x: str, target, *, timeout: float = EXEC["timeout_s"],
                      on_step=None, stop=None, ctl=None) -> dict:
    """A call (primitive, X, target) planned by Spike-MPPI with the primitive's cost (bep.motor.costs.PrimitiveCost:
    Phi, the goal reward and the barrier): on the floating hand (bep.motor.hand_mppi, ctl None) or the arm (ctl, a
    bep.motor.mppi.SpikeMPPI).
    Ends when the goal holds for EXEC['hold_s'] with what the hand leaves alone at rest (done: it stays),
    Phi stops improving for EXEC['stall_s'] (stalled), a watched relation breaks (broken), or at the timeout
    (results: done, stalled, broken, timeout or interrupted, with the time taken).

    Recovery (up to EXEC['recoveries'] per call): when Phi stalls, the call returns to the primitive's validated
    graph, as Go-Explore returns to a cell: it enters at the nearest node of low cost-to-go (Roadmap.entry) and
    follows the graph's edges, each hop aimed as during validation (Roadmap.aim, PrimitiveCost.set_waypoint),
    until a node of lower cost-to-go is reached; a hop that does not reach one within EXEC['hop_stall'] typical
    edge times ends the recovery, and Phi takes over again."""
    from .costs import PrimitiveCost
    graph = {i for i in relation_graph(env, R) if i.y != TABLE}      # (the table instances are the brain's)
    watch = BreakWatch([i for i in graph if i.rel in [r.name for r in R.cc] and i.x != x])
    cost = PrimitiveCost(env, prim, field, x, target)
    pair = prim.role_pair(env, x, target)
    ctl = _hand_ctl(env) if ctl is None else ctl
    ctl.reset(g_cmd=float(env.data.ctrl[env.gi] * GRIP_MAX / 255.0))
    dt = CONTROL_DT
    every = max(1, int(round(EXEC["watch_s"] / dt)))
    stall = int(round(EXEC["stall_s"] / dt))
    best, since, hold, recoveries = np.inf, 0, 0, 0
    aim, aim_entry, recovery_entry, failed_entries = None, -1, -1, set()
    macro = None                                      # a forward edge's command being replayed (floating hand)
    nav = field.roadmap
    hop_s = EXEC["hop_stall"] * (nav.edge_s + 0.5)
    trace = CallTrace(dt)
    for k in range(int(round(timeout / dt))):
        sensors = env.sensors()
        view, rel = cost.now(sensors)
        mode = int(rel["mode"])
        trace.add(k, rel["z"], mode == prim.goal_mode)
        held = prim.kind == CC and holding(rel) and mode != prim.goal_mode   # X's place matters, the grasp
                                                                              # is kept: not compared
        if aim is not None:                                   # recovering: follow the graph's edges
            cur, k_hop = aim
            limit = nav.D[cur] + _EPS if cur == aim_entry else nav.D[cur] - _EPS
            j = nav.reached(rel["z"], mode, limit, pair=pair, held=held) if k > k_hop else None
            if j is not None and (j != cur or cur == aim_entry):
                aim_entry = -1
                if nav.goal[j]:
                    aim = None
                    cost.clear_waypoint()
                    best, since = np.inf, 0
                else:
                    aim = (j, k)
                    cost.set_waypoint(*nav.aim(j))
                    if env.floating and nav.command(j) is not None:     # a forward edge: replay its command
                        macro = MacroHop(env, HandMotor(env), nav.command(j))
            elif (k - k_hop) * dt > hop_s:
                aim = None
                failed_entries.update((recovery_entry, cur))
                cost.clear_waypoint()
                best, since = np.inf, 0
        if cost.done(sensors):                                # the goal holds and stays
            hold += 1
            if hold * dt >= EXEC["hold_s"]:
                return {"result": "done", "time": k * dt, "trace": trace.labelled(k - hold + 1)}
        else:
            hold = 0
        phi = float(cost.phi(rel["z"], mode))
        if _STEP_LOG:
            _log_step(env, cost, prim, x, target, k, view, rel, mode, phi, hold, aim)
        if hold or phi < best * (1.0 - EXEC["stall_rel"]):
            best, since = min(best, phi), 0
        else:
            since += 1
            if since >= stall and aim is None and recoveries < EXEC["recoveries"]:
                recoveries += 1
                aim_entry = nav.entry(rel["z"], mode, exclude=failed_entries, pair=pair, held=held)
                recovery_entry, aim = aim_entry, (aim_entry, k)
                cost.set_waypoint(nav.Z[aim_entry], int(nav.M[aim_entry]))
            elif since >= stall and aim is None:
                return {"result": "stalled", "time": (k + 1) * dt}
        if macro is not None:                                 # a recorded command replayed, the planner idle
            if macro.step(view, rel) != "moving":
                macro = None
                ctl.reset(g_cmd=float(env.data.ctrl[env.gi] * GRIP_MAX / 255.0))
        else:
            ctl.apply(env.data, ctl.step(env.data, cost))
        if on_step is not None:
            on_step(k)
        if stop is not None and stop():
            return {"result": "interrupted", "time": (k + 1) * dt}
        if watch and k % every == every - 1:
            if watch.broken(relation_graph(env, R), (k + 1) * dt):
                return {"result": "broken", "time": (k + 1) * dt}
    return {"result": "timeout", "time": timeout}


def run_primitive_hop(env, R, prim, field, x: str, target, *, timeout: float = EXEC["timeout_s"],
                      on_step=None, stop=None) -> dict:
    """A call (primitive, X, target) by the Hand-of-God motor along the primitive's roadmap, as exploration
    validated it (the learning's motor: fast, no sampling planner): enter the graph at a nearby node of low
    cost-to-go, then straight hops from node to node of lower cost-to-go, until the goal holds for
    EXEC['hold_s'], a watched relation breaks, entries keep failing, or the timeout (same results as
    run_primitive_hog)."""
    nav = field.roadmap
    ref = prim.reference(env, x, target)
    pair = prim.role_pair(env, x, target)
    view_fn = lambda: env.pair_view(env.sensors(), x, ref)         # noqa: E731
    graph = {i for i in relation_graph(env, R) if i.y != TABLE}      # (bodies only, as run_primitive_hog)
    watch = BreakWatch([i for i in graph if i.rel in [r.name for r in R.cc] and i.x != x])
    motor = HandMotor(env)
    dt = motor.dt
    every = max(1, int(round(EXEC["watch_s"] / dt)))
    failed: set = set()                                     # nodes not to enter again
    n_failed = 0

    def fail(i) -> bool:
        """Node i failed: it and the nodes sharing its successor (the same last step, retried the same way) are
        not entered again.  Returns whether the call has failed too often."""
        nonlocal n_failed
        n_failed += 1
        failed.add(int(i))
        if nav.succ[i] >= 0:
            failed.update(np.flatnonzero(nav.succ == nav.succ[i]).tolist())
        return n_failed > HOG["max_reentries"]
    cur = hop = None
    joining = False
    t_hop, hold = 0.0, 0
    hop_limit = EXEC["hop_stall"] * (nav.edge_s + 0.5) + HOG["grip_s"]
    trace = CallTrace(dt)
    for k in range(int(round(timeout / dt))):
        view = view_fn()
        rel = prim.rel(env, view, VIEW_S)
        z, m = rel["z"], int(rel["mode"])
        trace.add(k, z, m == prim.goal_mode)
        held = prim.kind == CC and holding(rel, view) and m != prim.goal_mode    # (as run_primitive_hog)
        if prim.is_goal(rel) and at_rest(view, in_hand=True):            # the goal holds and stays (nothing still falling)
            hold += 1
            if hold * dt >= EXEC["hold_s"]:
                return {"result": "done", "time": k * dt, "trace": trace.labelled(k - hold + 1)}
        else:
            hold = 0
        if cur is not None:                                  # progress: a node of lower cost-to-go within eps
            limit = nav.D[cur] + _EPS if joining else nav.D[cur] - _EPS
            r = nav.reached(z, m, limit, pair=pair, held=held)
            if r is not None and (joining or r != cur):
                cur, hop, t_hop = r, None, 0.0
                joining = False
        if cur is None or (hop is not None and t_hop > hop_limit):
            if cur is not None and fail(cur):
                return {"result": "stalled", "time": k * dt}
            cur, hop, t_hop = nav.entry(z, m, exclude=failed, pair=pair, held=held), None, 0.0
            joining = True
            hop = Hop(env, motor, prim, prim.retarget(nav.cfg(cur), pair), transit=x)
        if hop is None:
            cmd = nav.command(cur)
            hop = MacroHop(env, motor, cmd) if cmd is not None else \
                Hop(env, motor, prim, prim.retarget(nav.aim_cfg(cur), pair))
        st = hop.step(view, rel)
        t_hop += dt
        if st == "unreachable":
            if fail(cur):
                return {"result": "stalled", "time": (k + 1) * dt}
            cur = None
        elif st == "done":
            hop = None                                       # next hop from wherever this one ended
            if not nav.goal[cur] and nav.reached(z, m, nav.D[cur] - _EPS, pair=pair, held=held) is None:
                if fail(cur):                                # the hop did not get anywhere new
                    return {"result": "stalled", "time": (k + 1) * dt}
                cur = None
        if on_step is not None:
            on_step(k)
        if stop is not None and stop():
            return {"result": "interrupted", "time": (k + 1) * dt}
        if watch and k % every == every - 1:
            if watch.broken(relation_graph(env, R), (k + 1) * dt):
                return {"result": "broken", "time": (k + 1) * dt}
    return {"result": "timeout", "time": timeout}
