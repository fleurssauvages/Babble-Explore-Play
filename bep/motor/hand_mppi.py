"""Spike-MPPI for the floating hand: the robot's sampling planner on the learning's ideal body.

Same noise (the Spike motor-pool proposal) over the same channels as bep.motor.mppi.SpikeMPPI with 6-DoF
hand motions: pinch-point velocity (3), yaw, roll and pitch rates, and a binary gripper command. Without an
arm there is no Jacobian: a rollout integrates the rates into a trajectory of hand poses, given to the
physics as the floating hand's mocap target (mujoco.rollout with mocap pose as control), and the cost is any
function of the rollout sensor data (in C++ when the cost has a native form: bep.motor.native.bridge), as for the robot (bep.motor.costs.PrimitiveCost: the primitive's field
Phi, the side-effect terms, the barrier and the discrete goal reward).  ``step`` / ``apply`` / ``reset`` match SpikeMPPI's,
so the same executor (bep.motor.execute) drives either body.
"""
from __future__ import annotations

import mujoco
import mujoco.rollout
import numpy as np

from ..world.env import GRIPPER_MAX_WIDTH, width_to_ctrl
from ..world.objects import PINCH
from .lbps import optimize_lbps_temperature
from .mppi import BinaryGripper, MPPIConfig, PlanWatch, keep_following, rollout_options, rollout_substeps
from .spike_motor_pool import SpikeMotorPoolSampler

NCH = 6                       # vx vy vz (m/s), yaw, roll and pitch rates (rad/s)
_SPEC = int(mujoco.mjtState.mjSTATE_CTRL | mujoco.mjtState.mjSTATE_MOCAP_POS | mujoco.mjtState.mjSTATE_MOCAP_QUAT)


def _quats(R: np.ndarray) -> np.ndarray:
    """Unit quaternions (w, x, y, z) of rotation matrices (..., 3, 3)."""
    w = np.sqrt(np.maximum(1 + R[..., 0, 0] + R[..., 1, 1] + R[..., 2, 2], 1e-12)) / 2
    x = np.copysign(np.sqrt(np.maximum(1 + R[..., 0, 0] - R[..., 1, 1] - R[..., 2, 2], 0)) / 2, R[..., 2, 1] - R[..., 1, 2])
    y = np.copysign(np.sqrt(np.maximum(1 - R[..., 0, 0] + R[..., 1, 1] - R[..., 2, 2], 0)) / 2, R[..., 0, 2] - R[..., 2, 0])
    z = np.copysign(np.sqrt(np.maximum(1 - R[..., 0, 0] - R[..., 1, 1] + R[..., 2, 2], 0)) / 2, R[..., 1, 0] - R[..., 0, 1])
    q = np.stack([w, x, y, z], axis=-1)
    return q / np.linalg.norm(q, axis=-1, keepdims=True)


def _rot(w: np.ndarray) -> np.ndarray:
    """Rotation matrices of rotation vectors (..., 3) (Rodrigues)."""
    th = np.linalg.norm(w, axis=-1, keepdims=True)
    k = w / np.maximum(th, 1e-12)
    K = np.zeros(w.shape[:-1] + (3, 3))
    K[..., 0, 1], K[..., 0, 2], K[..., 1, 0] = -k[..., 2], k[..., 1], k[..., 2]
    K[..., 1, 2], K[..., 2, 0], K[..., 2, 1] = -k[..., 0], -k[..., 1], k[..., 0]
    s, c = np.sin(th)[..., None], np.cos(th)[..., None]
    return np.eye(3) + s * K + (1 - c) * K @ K


class HandMPPI:
    def __init__(self, env, cfg: MPPIConfig | None = None) -> None:
        assert env.floating, "HandMPPI moves the floating hand"
        self.env = env
        self.cfg = cfg = cfg or MPPIConfig()
        self.rng = np.random.default_rng(cfg.seed)
        env.model.opt.timestep = cfg.control_dt / cfg.substeps
        self.sub = int(cfg.substeps)                    # the real simulation's physics steps per control step
        self.rsub = rollout_substeps(cfg)               # the rollouts'
        self.std = np.array([cfg.lin_std] * 3 + [cfg.yaw_std] + [cfg.tilt_std] * 2)
        self.vmax = np.array([cfg.max_lin] * 3 + [cfg.max_yaw] + [cfg.max_tilt] * 2)
        if cfg.sampling == "spike":
            self.sampler = SpikeMotorPoolSampler(
                n=cfg.num_rollouts, h=cfg.horizon, nu=NCH, dt=cfg.control_dt,
                levels=cfg.recruitment_levels, base_rate_hz=cfg.base_rate_hz,
                twitch_rise_s=cfg.twitch_rise_s, twitch_decay_s=cfg.twitch_decay_s,
                twitch_duration_s=cfg.twitch_duration_s, backend="auto")
            self.spike_scale = 1.0 / max(self.sampler.estimate_unit_rms(), 1e-12)
        n, steps = cfg.num_rollouts, cfg.horizon * self.rsub
        self.runner = mujoco.rollout.Rollout(nthread=cfg.threads)
        self._models = [env.model] * n
        self._datas = [mujoco.MjData(env.model) for _ in range(cfg.threads)]
        self._sens_out = np.empty((n, steps, env.model.nsensordata))
        self.watch = PlanWatch(env, env.model)
        self.reset()

    def reset(self, q_cmd=None, g_cmd=None) -> None:
        self.U = np.zeros((self.cfg.horizon, NCH))
        self.gripper = BinaryGripper(self.rng, self.cfg.horizon, g_cmd)
        self._since, self._info = 0, None
        self.updates = 0

    def _noise(self) -> np.ndarray:
        n, h = self.cfg.num_rollouts, self.cfg.horizon
        if self.cfg.sampling == "spike":
            z, _ = self.sampler.sample(self.rng)
            eps = z * self.spike_scale
        else:
            eps = self.rng.standard_normal((n, h, NCH))
        eps = eps * self.std
        eps[0] = 0.0                     # the warm-started nominal itself
        return eps

    def _target(self, data):
        """The mocap target's pinch point and rotation now."""
        env = self.env
        R = np.empty(9)
        mujoco.mju_quat2Mat(R, data.mocap_quat[env.mocap_id])
        R = R.reshape(3, 3)
        return data.mocap_pos[env.mocap_id] + R @ PINCH, R

    def _integrate(self, p0, R0, V):
        """Hand poses along rate plans V (n, h, NCH)."""
        dt = self.cfg.control_dt
        n, h = V.shape[:2]
        P = p0 + np.cumsum(V[:, :, :3], axis=1) * dt
        W = V[..., [4, 5, 3]] * dt      # world-frame rotation per step
        increments = _rot(W)
        R = np.empty((n, h, 3, 3))
        cur = np.broadcast_to(R0, (n, 3, 3))
        for t in range(h):
            cur = increments[:, t] @ cur
            R[:, t] = cur
        return P, R

    def step(self, data, cost_fn):
        env, cfg = self.env, self.cfg
        n, h = cfg.num_rollouts, cfg.horizon
        p0, R0 = self._target(data)
        command = float(data.ctrl[-1])
        if keep_following(self, data):
            return self._follow(p0, R0, command)
        self._since = 0
        self.updates += 1
        V = np.clip(self.U[None] + self._noise(), -self.vmax, self.vmax)
        V[1] = 0.0                       # a 'hold still' candidate is always available
        P, R = self._integrate(p0, R0, V)
        grip_plans = self.gripper.sample(n, h, command)
        body = P - np.einsum("nhij,j->nhi", R, PINCH)                    # mocap = the hand body's frame
        ctrl = np.concatenate([255.0 * grip_plans[..., None], body, _quats(R)], axis=-1)
        if not hasattr(cost_fn, "native"):
            from .native.bridge import attach
            attach(cost_fn)
        with rollout_options(env.model, cfg):     # the rollouts' physics (cfg.rollout_noslip)
            if cost_fn.native:
                # fused native rollouts: physics and cost in one C++ pass (bep.motor.native.bridge), as on the arm
                from .native.bridge import engine
                costs = np.array(engine(cfg.threads).evaluate(cost_fn, env.model, env.get_state(data), ctrl, self.rsub,
                                                              mocap=True))
            else:
                ctrl = np.ascontiguousarray(np.repeat(ctrl, self.rsub, axis=1))
                x0 = np.ascontiguousarray(np.tile(env.get_state(data), (n, 1)))
                self.runner.rollout(self._models, self._datas, x0, ctrl, control_spec=_SPEC, skip_checks=True,
                                    nstep=h * self.rsub, sensordata=self._sens_out,
                                    chunk_size=max(1, n // cfg.threads))
                costs = np.asarray(cost_fn(self._sens_out[:, self.rsub - 1::self.rsub].copy()), float)
        costs = costs + cfg.effort_weight * np.sum((V / self.vmax) ** 2, axis=(1, 2))
        costs = costs + self.gripper.switch_cost_unrewarded(grip_plans, command, cost_fn, h)
        costs = np.where(np.isfinite(costs), costs, np.inf)
        lb = optimize_lbps_temperature(costs, delta=cfg.lbps_delta, fallback_temperature=1.0)
        w = np.zeros(n)
        finite = np.isfinite(costs)
        if finite.any():
            c = costs[finite]
            w[finite] = np.exp(-(c - c.min()) / max(lb.temperature, 1e-12))
            w /= w.sum()
        else:
            w[0] = 1.0
        open_next, motion_weights = self.gripper.select(grip_plans, w, command)
        U_new = np.einsum("n,ntc->tc", motion_weights, V)
        p1, R1 = self._integrate(p0, R0, U_new[None, :1])
        self.U = np.vstack([U_new[1:], U_new[-1:]])
        if int(cfg.replan_max) > 1 and np.isfinite(cfg.replan_drift):
            # the plan as it will be followed: this step's target, then the shifted plan's
            Pp, Rp = self._integrate(p1[0, 0], R1[0, 0], self.U[None])
            Pp = np.concatenate([p1[0, :1], Pp[0, :h - 1]])
            Rp = np.concatenate([R1[0, :1], Rp[0, :h - 1]])
            gp = np.r_[open_next, self.gripper.plan[:h - 1]] if self.gripper.plan is not None else np.full(h, open_next)
            ctrl_p = np.repeat(data.ctrl[None], h, 0)
            ctrl_p[:, env.gi] = [width_to_ctrl(GRIPPER_MAX_WIDTH * g) for g in gp]
            mocap = np.concatenate([Pp - np.einsum("hij,j->hi", Rp, PINCH), _quats(Rp)], axis=-1)
            with rollout_options(env.model, cfg):
                self.watch.predict(env.get_state(data), ctrl_p, self.rsub, mocap=mocap)
        self._info = {"best_cost": float(costs.min()), "temperature": float(lb.temperature)}
        return (p1[0, 0], R1[0, 0], open_next * GRIPPER_MAX_WIDTH), self._info

    def _follow(self, p0, R0, command: float):
        """A control step between two updates (keep_following): the first step of the current plan, then the plan
        and the gripper schedule shifted, as after an update (bep.motor.mppi.SpikeMPPI._follow)."""
        p1, R1 = self._integrate(p0, R0, self.U[None, :1])
        self.U = np.vstack([self.U[1:], self.U[-1:]])
        plan = self.gripper.plan
        open_next = bool(plan[0]) if plan is not None else command >= 127.5
        if plan is not None:
            self.gripper.plan = np.r_[plan[1:], plan[-1]]
        self._since += 1
        return (p1[0, 0], R1[0, 0], open_next * GRIPPER_MAX_WIDTH), self._info

    def apply(self, data, action) -> None:
        p, R, g = action
        self.env.move_hand(p, R, data)
        data.ctrl[self.env.gi] = float(width_to_ctrl(g))
        mujoco.mj_step(self.env.model, data, nstep=self.sub)
