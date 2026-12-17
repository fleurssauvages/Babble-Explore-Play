"""Task-space Spike-MPPI for the Franka + gripper.

Motion channels: end-effector linear velocity and angular rates. The gripper
samples open/close schedules. Motion noise is drawn by the Spike motor-pool proposal (one
antagonistic motor pool per channel).

The velocity plan is integrated into joint position targets with the pinch
Jacobian evaluated along the nominal trajectory (the same linearisation as the
"effector" noise space of Franka_MPPI), with a null-space posture term; roll and pitch
are sampled channels (free_tilt) or servoed to keep the gripper pointing down.  Rollouts
are full MuJoCo physics, simulated and scored by the primitive's cost in C++
(bep.motor.native: bep.motor.costs.PrimitiveCost).
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass

import mujoco
import numpy as np

from ..config import CONTROL_DT, EXEC, SUBSTEPS
from ..world.env import GRIPPER_MAX_WIDTH
from ..world.objects import ObjWorld
from .lbps import lbps_temperature
from .native.bridge import engine
from .spike_motor_pool import SpikeMotorPoolSampler

NCH = 4          # vx vy vz (m/s), yaw rate (rad/s); + roll and pitch rates with free_tilt


@dataclass
class MPPIConfig:
    horizon: int = 50
    num_rollouts: int = 32
    rollout_substeps: int = 2        # the rollouts' physics steps per control step (CONTROL_DT): fewer, coarser
                                     # steps look as far ahead for less; the real simulation keeps SUBSTEPS
    lin_std: float = 0.20            # m/s
    yaw_std: float = 1.0             # rad/s
    max_lin: float = 0.35
    max_yaw: float = 1.5
    ori_gain: float = 8.0            # keep the gripper pointing down (1/s)
    elbow_gain: float = 1.0          # null space (N = I - J+ J): qdot_des = elbow_gain (elbow_q - q) on joint elbow_joint
    elbow_joint: int = 0             # only (elbow up), the hand's motion untouched (1/s)
    elbow_q: float = 0.0
    tilt_gain: float = 1.0           # free_tilt: weak pull of roll and pitch toward pointing down (1/s), added to the
                                     # sampled rates (undirected noise decays; a tilt the cost pays for is still taken)
    effort_weight: float = 0.002     # cost on commanded velocity (per step)
    lbps_delta: float = 0.95
    lead_limit: float = 0.15         # anti-windup: |q_cmd - q| (rad)
    replan_max: int = 1              # rollouts at most this many control steps apart; in between, the body follows the
                                     # plan of the last update (shifted), at the full control rate ...
    replan_drift: float = float("inf")   # ... while the world stays within this distance (m) of what that plan
                                     # predicted: the pinch point and every free body (PlanWatch)
    threads: int = 8
    # Spike proposal (defaults of Franka_MPPI)
    base_rate_hz: float = 8.0
    recruitment_levels: int = 6
    twitch_rise_s: float = 0.016
    twitch_decay_s: float = 0.064
    twitch_duration_s: float = 0.200
    seed: int = 0
    # orientation: 6-DoF by default (free_tilt: roll and pitch rates are two more sampled channels, nothing
    # servos them); free_tilt=False keeps the gripper pointing down (roll and pitch servoed by ori_gain).
    free_tilt: bool = True
    tilt_std: float = 0.5            # rad/s
    max_tilt: float = 1.0            # rad/s


@contextmanager
def rollout_options(model, cfg):
    """The model's physics for the rollouts: no no-slip pass (the real simulation keeps the model's; it is ~35% of
    the rollouts' time) and the timestep of cfg.rollout_substeps; restored afterwards for the real step."""
    old = model.opt.noslip_iterations, model.opt.timestep
    model.opt.noslip_iterations = 0
    model.opt.timestep = CONTROL_DT / cfg.rollout_substeps
    try:
        yield
    finally:
        model.opt.noslip_iterations, model.opt.timestep = old


def spike_sampler(cfg, nch: int):
    """The Spike motor-pool proposal over nch channels and its scale (unit RMS)."""
    s = SpikeMotorPoolSampler(n=cfg.num_rollouts, h=cfg.horizon, nu=nch, dt=CONTROL_DT, levels=cfg.recruitment_levels,
                              base_rate_hz=cfg.base_rate_hz, twitch_rise_s=cfg.twitch_rise_s,
                              twitch_decay_s=cfg.twitch_decay_s, twitch_duration_s=cfg.twitch_duration_s)
    return s, 1.0 / max(s.estimate_unit_rms(), 1e-12)


def mppi_weights(costs: np.ndarray, delta: float) -> np.ndarray:
    """The rollouts' weights: exp(-cost / temperature), the temperature by LBPS over the finite costs."""
    finite = np.isfinite(costs)
    w = np.zeros(len(costs))
    if not finite.any():
        w[0] = 1.0
        return w
    c = costs[finite]
    w[finite] = np.exp(-(c - c.min()) / lbps_temperature(c, delta))
    return w / w.sum()


class PlanWatch:
    """The plan an update selected, simulated once with the rollouts' physics: the pinch point's and the free
    bodies' positions after each of its control steps.  ``drift(data, k)``: how far the world, k + 1 control steps
    after the update, is from it (the largest distance over those points)."""

    def __init__(self, env):
        self.env = env
        self.d = mujoco.MjData(env.model)
        self.dk = mujoco.MjData(env.model)
        self.qadr = [env.cube_qadr[n] for n in env.free]
        self.pred = None

    def _points(self, d) -> np.ndarray:
        mujoco.mj_kinematics(self.env.model, d)
        return np.vstack([d.site_xpos[self.env.pinch_sid][None]] + [d.qpos[a:a + 3][None] for a in self.qadr])

    def predict(self, s0, ctrl, cfg, mocap=None) -> None:
        """The plan's controls ctrl (h, nu) (and, for the floating hand, its mocap poses (h, 7): position and
        quaternion) from the state s0 (mjSTATE_FULLPHYSICS)."""
        m, d = self.env.model, self.d
        mujoco.mj_setState(m, d, np.asarray(s0, float), mujoco.mjtState.mjSTATE_FULLPHYSICS)
        if mocap is not None:
            d.mocap_pos[:], d.mocap_quat[:] = self.env.data.mocap_pos, self.env.data.mocap_quat
        out = np.empty((len(ctrl), 1 + len(self.qadr), 3))
        with rollout_options(m, cfg):
            for k in range(len(ctrl)):
                d.ctrl[:] = ctrl[k]
                if mocap is not None:
                    d.mocap_pos[self.env.mocap_id], d.mocap_quat[self.env.mocap_id] = mocap[k, :3], mocap[k, 3:]
                mujoco.mj_step(m, d, nstep=cfg.rollout_substeps)
                out[k] = self._points(d)
        self.pred = out

    def drift(self, data, k: int) -> float:
        if k >= len(self.pred):
            return float("inf")
        self.dk.qpos[:] = data.qpos
        return float(np.max(np.linalg.norm(self._points(self.dk) - self.pred[k], axis=-1)))


def keep_following(ctl, data) -> bool:
    """Between two updates (cfg.replan_max, cfg.replan_drift): whether the body keeps following its last plan."""
    cfg, watch = ctl.cfg, ctl.watch
    return watch.pred is not None and ctl._since < cfg.replan_max - 1 and \
        watch.drift(data, ctl._since) <= cfg.replan_drift


class BinaryGripper:
    """Sample open/close schedules and keep the selected sequence for the next horizon."""

    def __init__(self, rng, horizon: int, width: float):
        self.rng = rng
        self.plan = np.full(horizon, width >= GRIPPER_MAX_WIDTH / 2)

    def sample(self, n: int, h: int, command: float) -> np.ndarray:
        open_now = command >= 127.5
        first = np.arange(n) % 2 == 0
        switch = self.rng.integers(1, h + 1, size=n)
        switch[np.arange(n) % 4 < 2] = h
        plans = first[:, None] ^ (np.arange(h) >= switch[:, None])
        if n > 2:
            plans[0] = self.plan
            plans[1] = open_now
            plans[2] = not open_now
        return plans

    @staticmethod
    def switch_cost(plans: np.ndarray, command: float, cost_fn, horizon: int) -> np.ndarray:
        """EXEC['grip_switch'] x phi_max (PrimitiveCost.phi_max) per change of the gripper along each sampled
        schedule (from the current command), charged only to the rollouts the goal reward was not given in
        (cost_fn.last_goal, from its last evaluation): where the gripper does not matter (approaching, nothing
        between the fingers) keeping it is strictly cheaper, so it is not switched at random; a switch on the way
        to the goal is free."""
        open_now = command >= 127.5
        n_switch = (plans[:, 0] != open_now).astype(float) + (plans[:, 1:] != plans[:, :-1]).sum(axis=1)
        return EXEC["grip_switch"] * cost_fn.phi_max(horizon) * n_switch * (cost_fn.last_goal <= 0.0)

    def select(self, plans: np.ndarray, weights: np.ndarray, command: float) -> tuple[bool, np.ndarray]:
        """Choose the first command by posterior mass, then average motion conditional on it."""
        opens = plans[:, 0]
        mass = float(weights @ opens)
        open_next = mass > 0.5 if mass != 0.5 else command >= 127.5
        conditional = weights * (opens == open_next)
        conditional /= conditional.sum()
        best = plans[np.argmax(conditional)]
        self.plan = np.r_[best[1:], best[-1]]
        return open_next, conditional

    def follow(self) -> bool:
        """The next command of the kept schedule, the schedule shifted (a step between two updates)."""
        g = bool(self.plan[0])
        self.plan = np.r_[self.plan[1:], self.plan[-1]]
        return g


class SpikeMPPI:
    """``reset(g_cmd)`` before a call, then ``step(data, cost)`` -> action and ``apply(data, action)`` per control
    step."""

    def __init__(self, env: ObjWorld, cfg: MPPIConfig | None = None) -> None:
        self.env = env
        self.cfg = cfg = cfg or MPPIConfig()
        self.rng = np.random.default_rng(cfg.seed)
        self.engine = engine(cfg.threads)
        self.nch = NCH + 2 * bool(cfg.free_tilt)
        self.std = np.array([cfg.lin_std] * 3 + [cfg.yaw_std] + [cfg.tilt_std] * 2 * cfg.free_tilt)
        self.vmax = np.array([cfg.max_lin] * 3 + [cfg.max_yaw] + [cfg.max_tilt] * 2 * cfg.free_tilt)
        self.sampler, self.spike_scale = spike_sampler(cfg, self.nch)
        self._nargs = (np.asarray(env.arm_qadr, np.int32), np.asarray(env.arm_dadr, np.int32), int(env.pinch_sid),
                       float(cfg.ori_gain), float(cfg.tilt_gain), float(cfg.elbow_gain), int(cfg.elbow_joint),
                       float(cfg.elbow_q), float(CONTROL_DT), np.asarray(env.jnt_low, float),
                       np.asarray(env.jnt_high, float))
        self.watch = PlanWatch(env)

    def reset(self, g_cmd: float) -> None:
        """A new call: the arm's command from where it is, the gripper's opening g_cmd (m), no plan."""
        self.U = np.zeros((self.cfg.horizon, self.nch))
        self.q_cmd = self.env.arm_q()
        self.gripper = BinaryGripper(self.rng, self.cfg.horizon, g_cmd)
        self._since, self.watch.pred = 0, None

    def _nominal_maps(self, q_base: np.ndarray, U: np.ndarray):
        """Integrate the nominal plan U (in C++): per-step 7 x (hand channels) maps and joint targets."""
        return self.engine.f.nominal_maps(self.env.model._address, np.asarray(q_base, float), np.ascontiguousarray(U),
                                          *self._nargs)

    def step(self, data, cost_fn) -> np.ndarray:
        env, cfg = self.env, self.cfg
        n, h, dt = cfg.num_rollouts, cfg.horizon, CONTROL_DT
        q_meas = env.arm_q(data)
        q_base = np.clip(self.q_cmd, q_meas - cfg.lead_limit, q_meas + cfg.lead_limit)
        command = float(data.ctrl[-1])
        if keep_following(self, data):
            return self._follow(q_base)
        self._since = 0

        eps = self.sampler.sample(self.rng) * self.spike_scale * self.std
        eps[0] = 0.0                     # the warm-started nominal itself
        V = np.clip(self.U[None] + eps, -self.vmax, self.vmax)
        V[1] = 0.0                       # a 'hold still' candidate is always available
        dV = V - self.U[None]            # effective perturbation after clipping
        P, Qn = self._nominal_maps(q_base, self.U)
        # Linearised joint targets: nominal + cumulative mapped perturbation.
        dq = np.einsum("tjc,ntc->ntj", P, dV) * dt
        Q = Qn[None] + np.cumsum(dq, axis=1)
        np.clip(Q, env.jnt_low, env.jnt_high, out=Q)
        grip_plans = self.gripper.sample(n, h, command)

        ctrl = np.empty((n, h, env.model.nu))
        ctrl[:, :, :7] = Q
        ctrl[:, :, 7] = 255.0 * grip_plans
        s0 = env.get_state(data)
        with rollout_options(env.model, cfg):
            costs = self.engine.evaluate(cost_fn, env.model, s0, ctrl, cfg.rollout_substeps)
        costs = costs + cfg.effort_weight * np.sum((V / self.vmax) ** 2, axis=(1, 2))
        costs = costs + self.gripper.switch_cost(grip_plans, command, cost_fn, h)

        w = mppi_weights(costs, cfg.lbps_delta)
        open_next, motion_weights = self.gripper.select(grip_plans, w, command)
        U_new = np.einsum("n,ntc->tc", motion_weights, V)

        # Apply the first step of the updated plan.
        q_next = Qn[0] + P[0] @ (U_new[0] - self.U[0]) * dt
        q_next = np.clip(q_next, env.jnt_low, env.jnt_high)
        self.q_cmd = q_next
        self.U = np.vstack([U_new[1:], U_new[-1:]])
        if cfg.replan_max > 1:
            # the plan as it will be followed: this step's command, then the shifted plan's joint targets
            _, Qp = self._nominal_maps(q_next, self.U[:h - 1])
            ctrl_p = np.empty((h, env.model.nu))
            ctrl_p[0, :7], ctrl_p[1:, :7] = q_next, Qp
            ctrl_p[:, 7] = 255.0 * np.r_[open_next, self.gripper.plan[:h - 1]]
            self.watch.predict(s0, ctrl_p, cfg)
        return np.concatenate([q_next, [255.0 * open_next]])

    def _follow(self, q_base: np.ndarray) -> np.ndarray:
        """A control step between two updates (keep_following): the first step of the current plan, then the plan
        and the gripper schedule shifted, as after an update."""
        _, Qn = self._nominal_maps(q_base, self.U[:1])
        self.q_cmd = Qn[0]
        self.U = np.vstack([self.U[1:], self.U[-1:]])
        self._since += 1
        return np.concatenate([Qn[0], [255.0 * self.gripper.follow()]])

    def apply(self, data, action: np.ndarray) -> None:
        data.ctrl[:] = action
        mujoco.mj_step(self.env.model, data, nstep=SUBSTEPS)
