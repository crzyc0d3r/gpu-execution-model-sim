"""SIMT execution of one warp: one instruction stream, 32 lanes, an active mask.

All lanes of a warp receive the same instruction. When lanes disagree at a branch,
the warp runs *both* sides one after the other, masking off the lanes that took the
other side, and reconverges afterwards. This module counts what that costs.

A kernel body is a small tree of ops:

    Alu("fma")                                  one instruction
    Branch(pred, then=[...], orelse=[...])      pred(global_thread_id) -> bool
    Loop(trips, body=[...])                     trips(global_thread_id) -> int
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Sequence, Union

from .hardware import WARP_SIZE
from .launch import KernelLaunch, warps


@dataclass(frozen=True)
class Alu:
    name: str = "alu"


@dataclass(frozen=True)
class Branch:
    pred: Callable[[int], bool]
    then: Sequence["Op"] = ()
    orelse: Sequence["Op"] = ()
    name: str = "branch"


@dataclass(frozen=True)
class Loop:
    trips: Callable[[int], int]
    body: Sequence["Op"] = ()
    name: str = "loop"


Op = Union[Alu, Branch, Loop]


@dataclass
class WarpStats:
    issues: int = 0                 # instructions the warp scheduler had to issue
    lane_ops: int = 0               # sum over issues of active lanes (useful work)
    divergent_branches: int = 0     # branches where lanes split both ways
    trace: list[tuple[str, int]] = field(default_factory=list)

    def merge(self, other: "WarpStats") -> None:
        self.issues += other.issues
        self.lane_ops += other.lane_ops
        self.divergent_branches += other.divergent_branches

    @property
    def simt_efficiency(self) -> float:
        """Fraction of lane slots doing useful work (1.0 = no divergence, full warps)."""
        return self.lane_ops / (self.issues * WARP_SIZE) if self.issues else 1.0


def _issue(stats: WarpStats, name: str, active: Sequence[int], trace: bool) -> None:
    stats.issues += 1
    stats.lane_ops += len(active)
    if trace:
        stats.trace.append((name, len(active)))


def _run(ops: Sequence[Op], active: list[int], stats: WarpStats, trace: bool) -> None:
    for op in ops:
        if not active:
            return
        if isinstance(op, Alu):
            _issue(stats, op.name, active, trace)
        elif isinstance(op, Branch):
            _issue(stats, op.name, active, trace)            # evaluate the predicate
            taken = [t for t in active if op.pred(t)]
            not_taken = [t for t in active if not op.pred(t)]
            if taken and not_taken:
                stats.divergent_branches += 1
            # Both sides execute serially; a side with no lanes is skipped entirely.
            _run(op.then, taken, stats, trace)
            _run(op.orelse, not_taken, stats, trace)
            # reconverge: continue with the full `active` mask
        elif isinstance(op, Loop):
            trips = {t: op.trips(t) for t in active}
            i = 0
            while True:
                checking = [t for t in active if trips[t] >= i]   # lanes still in the loop
                live = [t for t in checking if trips[t] > i]      # lanes that run iteration i
                _issue(stats, f"{op.name}-check", checking, trace)
                if not live:
                    break
                _run(op.body, live, stats, trace)
                i += 1
        else:  # pragma: no cover
            raise TypeError(op)


def run_warp(program: Sequence[Op], thread_ids: Sequence[int], trace: bool = False) -> WarpStats:
    """Execute `program` for one warp whose active lanes hold `thread_ids`."""
    if len(thread_ids) > WARP_SIZE:
        raise ValueError("a warp has at most 32 lanes")
    stats = WarpStats()
    _run(program, list(thread_ids), stats, trace)
    return stats


def run_kernel(launch: KernelLaunch, program: Sequence[Op], n_elements: int | None = None) -> WarpStats:
    """Execute every warp of a launch (with the usual `if (i < n)` guard) and sum the cost."""
    total = WarpStats()
    for w in warps(launch, n_elements):
        if w.lanes_useful == 0:
            total.issues += 1                       # the guard still runs, then the warp exits
            continue
        g0 = w.block * launch.block_threads + w.warp * WARP_SIZE
        total.merge(run_warp(program, range(g0, g0 + w.lanes_useful)))
    return total
