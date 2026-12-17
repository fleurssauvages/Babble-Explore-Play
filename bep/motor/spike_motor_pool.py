"""Copied from Franka_MPPI/manipulation/mppi/spike_motor_pool.py.

Biologically structured motor-pool proposal for Spike-MPPI.

This module intentionally models only a compact set of motor-pool mechanisms
that are useful as an MPPI proposal distribution:

* antagonistic (+/-) motor pools rather than signed spikes, subtracted into one
  signed channel,
* common synaptic drive shared by the units in one actuator pool,
* ordered recruitment thresholds (size principle),
* firing-rate coding above threshold,
* refractory gamma-renewal discharge rather than Poisson firing,
* motor-unit-specific twitch strength and contraction time,
* recruitment/derecruitment hysteresis.
"""
from __future__ import annotations

import math

import numpy as np
from numba import njit


@njit(cache=True, nogil=True, fastmath=False)
def _normal_box_muller(rng) -> float:
    u1 = max(rng.random(), 1e-300)
    u2 = rng.random()
    return math.sqrt(-2.0 * math.log(u1)) * math.cos(2.0 * math.pi * u2)


@njit(cache=True, nogil=True, fastmath=False)
def _gamma3_interval(rng, mean_s: float) -> float:
    """Gamma(shape=3) draw with the requested mean, using uniforms only."""
    if mean_s <= 0.0:
        return 0.0
    product = max(rng.random() * rng.random() * rng.random(), 1e-300)
    return -(mean_s / 3.0) * math.log(product)


@njit(cache=True, nogil=True, fastmath=False)
def _renewal_interval(rng, rate_hz: float, refractory_s: float) -> float:
    """Shifted gamma renewal interval whose total mean is approximately 1/rate."""
    target = 1.0 / max(rate_hz, 1e-9)
    stochastic_mean = max(target - refractory_s, 1e-6)
    return refractory_s + _gamma3_interval(rng, stochastic_mean)


@njit(cache=True, nogil=True, fastmath=False)
def _spike_motor_pool_kernel(
    rng,
    out,
    dt: float,
    thresholds_on,
    thresholds_off,
    unit_strengths,
    unit_kernels,
    min_rate_hz: float,
    max_rate_hz: float,
    drive_rho: float,
    drive_sigma: float,
    refractory_s: float,
):
    """Fill ``out`` (n, h, nu) with motor-pool twitches: per channel, the agonist pool's minus the antagonist's."""
    out[:] = 0.0
    n, h, nu = out.shape
    levels = len(unit_strengths)
    kernel_len = unit_kernels.shape[1]

    active = np.zeros((2, levels), dtype=np.uint8)
    countdown = np.zeros((2, levels), dtype=np.float64)
    innovation_scale = drive_sigma * math.sqrt(max(0.0, 1.0 - drive_rho * drive_rho))

    for i in range(n):
        for j in range(nu):
            active[:] = 0
            countdown[:] = 0.0
            # Stationary zero-mean common command drive. Positive command excites
            # the agonist pool, negative command excites the antagonist pool.
            command = drive_sigma * _normal_box_muller(rng)

            for t in range(h):
                command = drive_rho * command + innovation_scale * _normal_box_muller(rng)
                plus_drive = min(max(command, 0.0), 1.0)
                minus_drive = min(max(-command, 0.0), 1.0)
                for pool in range(2):
                    drive = plus_drive if pool == 0 else minus_drive
                    sign = 1.0 if pool == 0 else -1.0
                    for u in range(levels):
                        was_active = active[pool, u] != 0
                        is_active = was_active
                        if not was_active and drive >= thresholds_on[u]:
                            is_active = True
                            active[pool, u] = 1
                            # Desynchronise units when a pool is recruited rather
                            # than emitting an artificial simultaneous volley.
                            frac = (drive - thresholds_on[u]) / max(1.0 - thresholds_on[u], 1e-9)
                            frac = min(max(frac, 0.0), 1.0)
                            rate = min_rate_hz + (max_rate_hz - min_rate_hz) * frac
                            countdown[pool, u] = rng.random() * _renewal_interval(
                                rng, rate, refractory_s
                            )
                        elif was_active and drive <= thresholds_off[u]:
                            is_active = False
                            active[pool, u] = 0
                            countdown[pool, u] = 0.0

                        if not is_active:
                            continue
                        frac = (drive - thresholds_on[u]) / max(1.0 - thresholds_on[u], 1e-9)
                        frac = min(max(frac, 0.0), 1.0)
                        rate = min_rate_hz + (max_rate_hz - min_rate_hz) * frac
                        countdown[pool, u] -= dt
                        if countdown[pool, u] <= 0.0:
                            # A unit may only contribute a positive twitch to its
                            # muscle pool; antagonism is introduced at pool level.
                            strength = unit_strengths[u]
                            kmax = min(kernel_len, h - t)
                            for lag in range(kmax):
                                out[i, t + lag, j] += sign * strength * unit_kernels[u, lag]
                            countdown[pool, u] += _renewal_interval(
                                rng, rate, refractory_s
                            )


def make_motor_unit_pool(levels: int):
    """Return exponentially spaced recruitment thresholds and ordered strengths.

    The threshold spacing gives many low-threshold units and progressively wider
    gaps toward the high-threshold end of the pool, a compact size-principle
    approximation.  Strengths remain a separate, fixed ordered hierarchy.
    """
    levels = max(1, int(levels))
    threshold_min = 0.10
    threshold_max = 0.85
    if levels == 1:
        on = np.array([threshold_min], dtype=np.float64)
    else:
        phase = np.linspace(0.0, 1.0, levels, dtype=np.float64)
        on = threshold_min * np.exp(phase * math.log(threshold_max / threshold_min))
    # Lower derecruitment threshold models simple recruitment hysteresis.
    off = np.maximum(0.0, on - (0.06 + 0.08 * on))
    raw_strength = np.arange(1, levels + 1, dtype=np.float64)
    strengths = raw_strength / float(np.sum(raw_strength))
    return on, off, strengths


def make_heterogeneous_twitch_bank(
    levels: int,
    dt: float,
    base_rise_s: float,
    base_decay_s: float,
    duration_s: float,
):
    """Slow/weak low-threshold units and faster high-threshold units."""
    levels = max(1, int(levels))
    steps = max(1, int(math.ceil(duration_s / dt)))
    # Evaluate the twitch in the control bin in which the discharge occurs,
    # matching the fixed Poisson decoder. Sampling exactly at t=0 would force
    # every first-horizon perturbation to zero for a difference-of-exponentials
    # kernel and introduce an unintended one-control-step delay.
    t = (np.arange(steps, dtype=np.float64) + 1.0) * float(dt)
    kernels = np.zeros((levels, steps), dtype=np.float64)
    for u in range(levels):
        phase = 0.0 if levels == 1 else u / float(levels - 1)
        # Low-threshold units are slower; high-threshold units are faster.
        rise = base_rise_s * (1.30 - 0.55 * phase)
        decay = base_decay_s * (1.45 - 0.65 * phase)
        k = np.exp(-t / decay) - np.exp(-t / rise)
        peak = float(np.max(k))
        if peak > 0.0:
            k /= peak
        kernels[u] = k
    return kernels


class SpikeMotorPoolSampler:
    """Reusable antagonistic motor-pool proposal sampler."""

    def __init__(
        self,
        *,
        n: int,
        h: int,
        nu: int,
        dt: float,
        levels: int,
        base_rate_hz: float,
        twitch_rise_s: float,
        twitch_decay_s: float,
        twitch_duration_s: float,
        drive_sigma: float = 0.20,
        drive_tau_s: float = 0.05,
    ) -> None:
        self.n, self.h, self.nu = int(n), int(h), int(nu)
        self.dt = float(dt)
        self.levels = max(1, int(levels))
        self.base_rate_hz = float(base_rate_hz)
        self.thresholds_on, self.thresholds_off, self.unit_strengths = make_motor_unit_pool(self.levels)
        self.unit_kernels = make_heterogeneous_twitch_bank(
            self.levels, self.dt, float(twitch_rise_s), float(twitch_decay_s), float(twitch_duration_s))
        self.out = np.zeros((self.n, self.h, self.nu), dtype=np.float64)

        # Fixed physiological proposal constants. They are deliberately not CLI
        # knobs: the research comparison is the complete motor-pool mechanism.
        self.max_rate_hz = 3.0 * self.base_rate_hz
        self.drive_rho = math.exp(-self.dt / float(drive_tau_s))
        self.drive_sigma = float(drive_sigma)
        # The real absolute refractory period is shorter than a 20 ms control bin;
        # keep it explicit in the renewal model even though binning limits temporal
        # resolution. Max rate is low enough that same-bin doublets are not needed.
        self.refractory_s = 0.005

    def _fill(self, rng, out) -> None:
        _spike_motor_pool_kernel(rng, out, self.dt, self.thresholds_on, self.thresholds_off, self.unit_strengths,
                                 self.unit_kernels, self.base_rate_hz, self.max_rate_hz, self.drive_rho,
                                 self.drive_sigma, self.refractory_s)

    def sample(self, rng) -> np.ndarray:
        """Fresh twitches (n, h, nu), in a buffer reused by the next call."""
        self._fill(rng, self.out)
        return self.out

    def estimate_unit_rms(self, *, seed: int = 918273, n_calibration: int = 256) -> float:
        """Deterministic calibration independent of the controller's RNG stream."""
        temp = np.zeros((int(n_calibration), self.h, 1), dtype=np.float64)
        self._fill(np.random.default_rng(int(seed)), temp)
        return float(np.sqrt(np.mean(temp * temp)))
