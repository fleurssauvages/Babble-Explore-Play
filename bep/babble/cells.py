"""Babble's Go-Explore memory: where to return to, and which command to try there.

A *cell* (bep.babble.events.cell_of) is a coarse, discrete code of a settled state, used only to choose restarts
and commands, never a symbol: the contact flags, X's position relative to Y, the hand's position relative to X
and the gripper's opening relative to X's grasp width, all in the bodies' own units.

The archive keeps, per cell:

* how often it was seen, and how many returns to it since the last one that led to a new cell (``stale``);
* at most BABBLE['cell_states'] physical states, reservoir-sampled among its visits, and states for at most
  BABBLE['cells_max'] cells (the most seen cells give theirs up first): its memory is bounded by the number of
  cells, not by time, and rare cells found long ago stay reachable;
* per command class (``CLASSES``), how often it was tried from the cell and the summed novelty
  1 / sqrt(1 + seen) of the cells it led to (``bandit``).

Return: a cell holding states is chosen with the Go-Explore count score 1 / sqrt(1 + seen) +
1 / sqrt(1 + stale) (Ecoffet et al. 2021), then one of its states.  Explore: the command class is the argmax of an
upper confidence bound on its novelty from the current cell (``choose_class``), untried classes first; the
command's exact direction and length are drawn at random within the class (bep.babble.probe).
"""
from __future__ import annotations

import numpy as np

from ..config import BABBLE

CLASSES = ("open", "close", "move-up", "move-down", "move-flat")


def choose_class(rng, stats, avail: list[str]) -> str:
    """The command class to issue from a cell: ``stats`` its bandit row (len(CLASSES), 2): tries, summed novelty
    (None: never left by a chosen command); ``avail`` the classes possible now.  Untried classes come first, drawn
    uniformly; then the upper confidence bound."""
    idx = [CLASSES.index(c) for c in avail]
    tries = np.zeros(len(avail)) if stats is None else np.asarray(stats, float)[idx, 0]
    untried = tries == 0
    if untried.any():
        return avail[int(rng.choice(np.flatnonzero(untried)))]
    rew = np.asarray(stats, float)[idx, 1]
    ucb = rew / tries + BABBLE["ucb_c"] * np.sqrt(np.log(tries.sum()) / tries)
    best = np.flatnonzero(ucb >= ucb.max() - 1e-12)
    return avail[int(rng.choice(best))]


class Cells:
    def __init__(self, seed: int = 0):
        self.rng = np.random.default_rng(seed)
        self.seen: dict[str, int] = {}
        self.stale: dict[str, int] = {}                 # returns since the cell last led to a new cell
        self.states: dict[str, list] = {}               # cell -> [(pair or None, state, ctrl)], at most cell_states
        self.bandit: dict[str, np.ndarray] = {}         # cell -> (len(CLASSES), 2): tries, summed novelty

    def __len__(self) -> int:
        return len(self.seen)

    def visit(self, cells: list[str], cmds: list[dict], pair, origin: str | None) -> None:
        """One probe: ``cells[0]`` its settled start, ``cells[j + 1]`` the settled state after command j;
        ``origin``: the cell it returned to (None: a fresh start or a schema's state); ``pair``: the two-body
        world's kinds its states belong to (None: states of the learning scene)."""
        self.seen[cells[0]] = self.seen.get(cells[0], 0) + 1
        new = False
        for j, c in enumerate(cmds):
            nxt = cells[j + 1]
            n = self.seen.get(nxt, 0)
            new |= n == 0
            if not c["reset"] and c.get("cls") in CLASSES:
                b = self.bandit.setdefault(cells[j], np.zeros((len(CLASSES), 2), np.float32))
                k = CLASSES.index(c["cls"])
                b[k, 0] += 1
                b[k, 1] += 1.0 / np.sqrt(1.0 + n)
            self.seen[nxt] = n + 1
            if "state" in c:
                self._keep(nxt, n + 1, (None if pair is None else tuple(pair), c["state"], c["ctrl"]))
        if origin is not None and new:
            self.stale[origin] = 0

    def _keep(self, cell: str, n: int, item) -> None:
        """Reservoir sampling of the cell's states over its ``n`` visits."""
        lst = self.states.setdefault(cell, [])
        k = BABBLE["cell_states"]
        if len(lst) < k:
            lst.append(item)
        elif self.rng.random() < k / n:
            lst[int(self.rng.integers(k))] = item

    def forget(self) -> None:
        """States for at most BABBLE['cells_max'] cells: the most seen cells (the least likely returns) give
        theirs up.  The counts and bandits stay for at most 4 x cells_max cells: beyond it, cells without stored
        states and with the fewest visits are forgotten (a cell forgotten and met again counts as new)."""
        extra = len(self.states) - BABBLE["cells_max"]
        if extra > 0:
            for c in sorted(self.states, key=lambda c: (-self.seen[c], c))[:extra]:
                del self.states[c]
        extra = len(self.seen) - 4 * BABBLE["cells_max"]
        if extra > 0:
            for c in sorted((c for c in self.seen if c not in self.states), key=lambda c: (self.seen[c], c))[:extra]:
                del self.seen[c]
                self.stale.pop(c, None)
                self.bandit.pop(c, None)

    def pick(self, rng, n: int) -> list[dict]:
        """n restarts: a cell by its count score, then one of its states."""
        names = sorted(self.states)
        if not names or n <= 0:
            return []
        w = np.array([1.0 / np.sqrt(1.0 + self.seen[c]) + 1.0 / np.sqrt(1.0 + self.stale.get(c, 0))
                      for c in names])
        out = []
        for i in rng.choice(len(names), size=n, p=w / w.sum()):
            c = names[i]
            self.stale[c] = self.stale.get(c, 0) + 1
            lst = self.states[c]
            pair, state, ctrl = lst[int(rng.integers(len(lst)))]
            out.append({"pair": pair, "state": state, "ctrl": ctrl, "cell": c})
        return out
