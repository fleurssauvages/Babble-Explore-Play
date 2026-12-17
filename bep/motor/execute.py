"""Closed-loop execution of one primitive call (bep.motor.hog_motor): the Hand-of-God motor's hops along the
validated graph on the floating hand in learning, Spike-MPPI on either body in tasks."""
from __future__ import annotations

from ..config import EXEC


def execute_call(env, R, prim, field, ctl, x: str, target, *, timeout: float = EXEC["timeout_s"], on_step=None,
                 stop=None, learning: bool = False) -> dict:
    """One primitive call in a world with N bodies, the same in play and in tasks: the primitive on these roles
    (X, target), watching every relation between bodies that holds and does not involve X as subject, and
    stopping as "broken" once one of them has stayed broken for EXEC['hold_s'] (e.g. grasping a body that
    supports another).  On the
    floating hand in learning (play), the Hand-of-God motor's straight hops along the validated graph (fast);
    in tasks, Spike-MPPI on either body (the floating hand's planner, or ``ctl`` for the arm) with the same
    cost and loop (bep.motor.hog_motor.run_primitive_hog)."""
    if env.floating and learning:
        from .hog_motor import run_primitive_hop
        return run_primitive_hop(env, R, prim, field, x, target, timeout=timeout, on_step=on_step, stop=stop)
    from .hog_motor import run_primitive_hog       # the same executor for both bodies: Phi + barrier + goal reward
    return run_primitive_hog(env, R, prim, field, x, target, timeout=timeout, on_step=on_step, stop=stop,
                             ctl=None if env.floating else ctl)
