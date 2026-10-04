"""Cycle-level simulation of blocks being dispatched to SMs and warps being issued.

What is modelled:
  * A block dispatcher hands blocks to SMs independently, whenever an SM has a
    free block slot (limited by occupancy). Blocks never talk to each other.
  * Every SM keeps its resident warps' state on-chip. Each warp scheduler issues
    at most one instruction per cycle from any *ready* warp, so switching warps
    costs nothing. Two selection policies are available:
      - "lrr" (loose round-robin, default): rotate through the ready warps.
      - "gto" (greedy-then-oldest): keep issuing from the warp that issued last
        until it stalls, then switch to the oldest ready warp. Old warps finish
        first, so the young ones end up running with too few peers to hide
        latency: a tail effect you can see by comparing the two.
  * A warp's next instruction depends on its previous one: after an `alu`
    instruction it waits `alu_latency` cycles, after a `mem` load `mem_latency`
    (optionally jittered). With *fixed* latency, identical warps launched together
    stay in lockstep under round-robin and all wait on memory at the same moment
    (a "convoy"); a little jitter, as real DRAM has, breaks that up.

What is not: caches, bandwidth limits, dual issue, divergence (see simt.py).
"""
from __future__ import annotations

import random
from collections import deque
from dataclasses import dataclass, field, replace
from typing import Sequence

from .hardware import GPUSpec, SMSpec
from .launch import KernelLaunch
from .occupancy import occupancy

ALU, MEM = "alu", "mem"


def memory_bound_program(loads: int, alu_per_load: int) -> list[str]:
    """`loads` times: one global load followed by `alu_per_load` dependent ALU ops."""
    return ([MEM] + [ALU] * alu_per_load) * loads


@dataclass
class _Warp:
    block: int
    sched: int
    pc: int = 0
    ready_at: int = 0


@dataclass
class SimResult:
    cycles: int
    issued: int
    issue_slots: int                         # cycles * SMs * schedulers
    sm_busy_cycles: list[int]                # cycles each SM had >= 1 resident warp
    block_sm: dict[int, int] = field(default_factory=dict)
    block_start: dict[int, int] = field(default_factory=dict)
    block_end: dict[int, int] = field(default_factory=dict)
    blocks_per_sm: int = 0

    @property
    def issue_utilization(self) -> float:
        return self.issued / self.issue_slots if self.issue_slots else 0.0

    @property
    def sm_utilization(self) -> float:
        return sum(self.sm_busy_cycles) / (len(self.sm_busy_cycles) * self.cycles) if self.cycles else 0.0


def simulate(gpu: GPUSpec, launch: KernelLaunch, program: Sequence[str],
             max_blocks_per_sm: int | None = None, policy: str = "lrr",
             mem_jitter: float = 0.0, seed: int = 0,
             max_cycles: int = 50_000_000) -> SimResult:
    """Run every block of `launch` (each warp executing `program`) to completion.

    `mem_jitter` spreads each load's latency uniformly over +/- that fraction of
    `mem_latency` (real DRAM latency varies with contention); 0 = fixed latency.
    """
    if policy not in ("gto", "lrr"):
        raise ValueError("policy must be 'gto' or 'lrr'")
    sm: SMSpec = gpu.sm
    occ = occupancy(gpu, launch)
    if not occ.fits:
        raise ValueError(f"launch does not fit on an SM (limited by {occ.limiter})")
    cap = occ.blocks_per_sm if max_blocks_per_sm is None else min(occ.blocks_per_sm, max_blocks_per_sm)
    wpb = launch.warps_per_block
    lat = {ALU: sm.alu_latency, MEM: sm.mem_latency}
    n_prog = len(program)
    jit = int(sm.mem_latency * mem_jitter)
    rng = random.Random(seed)

    pending = deque(range(launch.grid_blocks))
    resident: list[dict[int, int]] = [dict() for _ in range(gpu.num_sms)]   # block -> warps left
    sched_q: list[list[list[_Warp]]] = [[[] for _ in range(sm.schedulers)] for _ in range(gpu.num_sms)]
    rr: list[list[int]] = [[0] * sm.schedulers for _ in range(gpu.num_sms)]
    last: list[list[_Warp | None]] = [[None] * sm.schedulers for _ in range(gpu.num_sms)]
    slot_ctr = [0] * gpu.num_sms
    res = SimResult(0, 0, 0, [0] * gpu.num_sms, blocks_per_sm=cap)

    t = 0
    while pending or any(resident):
        # 1) dispatch: give each waiting block to the least-loaded SM with a free slot
        while pending:
            sm_id = min(range(gpu.num_sms), key=lambda s: (len(resident[s]), s))
            if len(resident[sm_id]) >= cap:
                break
            b = pending.popleft()
            resident[sm_id][b] = wpb
            res.block_sm[b], res.block_start[b] = sm_id, t
            for _ in range(wpb):
                s = slot_ctr[sm_id] % sm.schedulers
                slot_ctr[sm_id] += 1
                sched_q[sm_id][s].append(_Warp(block=b, sched=s, ready_at=t))

        # 2) issue: every scheduler picks one ready warp
        issued_now = 0
        for s_id in range(gpu.num_sms):
            if resident[s_id]:
                res.sm_busy_cycles[s_id] += 1
            for q_id, q in enumerate(sched_q[s_id]):
                if not q:
                    continue
                pick = None
                if policy == "gto":
                    g = last[s_id][q_id]
                    if g is not None and g.pc < n_prog and g.ready_at <= t:
                        pick = g
                    else:   # q is kept in arrival order, so the first ready warp is the oldest
                        pick = next((w for w in q if w.pc < n_prog and w.ready_at <= t), None)
                else:
                    start = rr[s_id][q_id] % len(q)
                    for k in range(len(q)):
                        w = q[(start + k) % len(q)]
                        if w.pc < n_prog and w.ready_at <= t:
                            pick = w
                            rr[s_id][q_id] = (start + k + 1) % len(q)
                            break
                if pick is not None:
                    op = program[pick.pc]
                    delay = lat[op]
                    if op == MEM and jit:
                        delay += rng.randint(-jit, jit)
                    pick.ready_at = t + delay
                    pick.pc += 1
                    issued_now += 1
                    last[s_id][q_id] = pick

        # 3) retire warps whose last instruction has completed; free finished blocks
        for s_id in range(gpu.num_sms):
            for q in sched_q[s_id]:
                done = [w for w in q if w.pc >= n_prog and w.ready_at <= t + 1]
                for w in done:
                    q.remove(w)
                    resident[s_id][w.block] -= 1
                    if resident[s_id][w.block] == 0:
                        del resident[s_id][w.block]
                        res.block_end[w.block] = t + 1
        res.issued += issued_now
        t += 1

        # 4) nothing could issue: jump to the next cycle at which something becomes ready
        if issued_now == 0 and any(resident):
            # a finished warp retires one step early (step 3 checks `ready_at <= t + 1`)
            nxt = min(w.ready_at - (w.pc >= n_prog) for qs in sched_q for q in qs for w in q)
            if nxt > t:
                for s_id in range(gpu.num_sms):
                    if resident[s_id]:
                        res.sm_busy_cycles[s_id] += nxt - t
                t = nxt
        if t > max_cycles:
            raise RuntimeError("simulation did not finish")

    res.cycles = t
    res.issue_slots = t * gpu.num_sms * sm.schedulers
    return res


def latency_hiding_curve(sm: SMSpec, program: Sequence[str], warp_counts: Sequence[int],
                         policy: str = "lrr", mem_jitter: float = 0.25) -> list[tuple[int, int, float]]:
    """(resident warps, total cycles, issue utilization) on one SM for each warp count.

    Every warp runs the same `program`; the only thing that changes is how many
    warps the scheduler can choose from.
    """
    out = []
    for n in warp_counts:
        one_sm = GPUSpec("one-sm", 1, replace(sm, max_blocks=max(sm.max_blocks, n),
                                              max_warps=max(sm.max_warps, n),
                                              max_threads=max(sm.max_threads, 32 * n)))
        r = simulate(one_sm, KernelLaunch(grid_blocks=n, block_threads=32, regs_per_thread=0), program,
                     max_blocks_per_sm=n, policy=policy, mem_jitter=mem_jitter)
        out.append((n, r.cycles, r.issue_utilization))
    return out
