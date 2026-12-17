"""Spike-MPPI for the floating hand: the robot's sampling planner on the learning's ideal body.

Same noise (the Spike motor-pool proposal) over the same channels as bep.motor.mppi.SpikeMPPI with 6-DoF
hand motions: pinch-point velocity (3), yaw, roll and pitch rates, and a binary gripper command. Without an
arm there is no Jacobian: a rollout integrates the rates into a trajectory of hand poses, given to the
physics as the floating hand's mocap target, and simulated and scored by the primitive's cost in C++
(bep.motor.native: bep.motor.costs.PrimitiveCost), as for the robot.  ``reset`` / ``step`` / ``apply`` match
SpikeMPPI's, so the same executor (bep.motor.hog_motor.run_primitive_hog) drives either body.
"""
from __future__ import annotations

import mujoco
import numpy as np

from ..config import CONTROL_DT, SUBSTEPS
from ..world.env import GRIPPER_MAX_WIDTH, width_to_ctrl
from ..world.objects import PINCH
from .mppi import BinaryGripper, MPPIConfig, PlanWatch, keep_following, mppi_weights, rollout_options, spike_sampler
from .native.bridge import engine

NCH = 6                       # vx vy vz (m/s), yaw, roll and pitch rates (rad/s)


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
        self.engine = engine(cfg.threads)
        self.std = np.array([cfg.lin_std] * 3 + [cfg.yaw_std] + [cfg.tilt_std] * 2)
        self.vmax = np.array([cfg.max_lin] * 3 + [cfg.max_yaw] + [cfg.max_tilt] * 2)
        self.sampler, self.spike_scale = spike_sampler(cfg, NCH)
        self.watch = PlanWatch(env)

    def reset(self, g_cmd: float) -> None:
        """A new call: the gripper's opening g_cmd (m), no plan."""
        self.U = np.zeros((self.cfg.horizon, NCH))
        self.gripper = BinaryGripper(self.rng, self.cfg.horizon, g_cmd)
        self._since, self.watch.pred = 0, None

    def _target(self, data):
        """The mocap target's pinch point and rotation now."""
        env = self.env
        R = np.empty(9)
        mujoco.mju_quat2Mat(R, data.mocap_quat[env.mocap_id])
        R = R.reshape(3, 3)
        return data.mocap_pos[env.mocap_id] + R @ PINCH, R

    def _integrate(self, p0, R0, V):
        """Hand poses along rate plans V (n, h, NCH)."""
        n, h = V.shape[:2]
        P = p0 + np.cumsum(V[:, :, :3], axis=1) * CONTROL_DT
        increments = _rot(V[..., [4, 5, 3]] * CONTROL_DT)      # world-frame rotation per step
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
            return self._follow(p0, R0)
        self._since = 0
        eps = self.sampler.sample(self.rng) * self.spike_scale * self.std
        eps[0] = 0.0                     # the warm-started nominal itself
        V = np.clip(self.U[None] + eps, -self.vmax, self.vmax)
        V[1] = 0.0                       # a 'hold still' candidate is always available
        P, R = self._integrate(p0, R0, V)
        grip_plans = self.gripper.sample(n, h, command)
        body = P - np.einsum("nhij,j->nhi", R, PINCH)                    # mocap = the hand body's frame
        ctrl = np.concatenate([255.0 * grip_plans[..., None], body, _quats(R)], axis=-1)
        s0 = env.get_state(data)
        with rollout_options(env.model, cfg):
            costs = self.engine.evaluate(cost_fn, env.model, s0, ctrl, cfg.rollout_substeps, mocap=True)
        costs = costs + cfg.effort_weight * np.sum((V / self.vmax) ** 2, axis=(1, 2))
        costs = costs + self.gripper.switch_cost(grip_plans, command, cost_fn, h)
        open_next, motion_weights = self.gripper.select(grip_plans, mppi_weights(costs, cfg.lbps_delta), command)
        U_new = np.einsum("n,ntc->tc", motion_weights, V)
        p1, R1 = self._integrate(p0, R0, U_new[None, :1])
        self.U = np.vstack([U_new[1:], U_new[-1:]])
        if cfg.replan_max > 1:
            # the plan as it will be followed: this step's target, then the shifted plan's
            Pp, Rp = self._integrate(p1[0, 0], R1[0, 0], self.U[None, :h - 1])
            Pp = np.concatenate([p1[0, :1], Pp[0]])
            Rp = np.concatenate([R1[0, :1], Rp[0]])
            ctrl_p = np.repeat(data.ctrl[None], h, 0)
            ctrl_p[:, env.gi] = [width_to_ctrl(GRIPPER_MAX_WIDTH * g)
                                 for g in np.r_[open_next, self.gripper.plan[:h - 1]]]
            mocap = np.concatenate([Pp - np.einsum("hij,j->hi", Rp, PINCH), _quats(Rp)], axis=-1)
            self.watch.predict(s0, ctrl_p, cfg, mocap=mocap)
        return p1[0, 0], R1[0, 0], open_next * GRIPPER_MAX_WIDTH

    def _follow(self, p0, R0):
        """A control step between two updates (keep_following): the first step of the current plan, then the plan
        and the gripper schedule shifted, as after an update (bep.motor.mppi.SpikeMPPI._follow)."""
        p1, R1 = self._integrate(p0, R0, self.U[None, :1])
        self.U = np.vstack([self.U[1:], self.U[-1:]])
        self._since += 1
        return p1[0, 0], R1[0, 0], self.gripper.follow() * GRIPPER_MAX_WIDTH

    def apply(self, data, action) -> None:
        p, R, g = action
        self.env.move_hand(p, R, data)
        data.ctrl[self.env.gi] = float(width_to_ctrl(g))
        mujoco.mj_step(self.env.model, data, nstep=SUBSTEPS)
