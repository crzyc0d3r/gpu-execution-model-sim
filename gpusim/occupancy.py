"""Occupancy: how many blocks (and therefore warps) of a launch can live on one SM at once,
which resource is the bottleneck, and how many "waves" the grid needs to drain.

Resident warps are what the warp scheduler picks from while other warps wait on
memory, so occupancy is the budget for latency hiding.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from .hardware import WARP_SIZE, GPUSpec
from .launch import KernelLaunch


@dataclass(frozen=True)
class Occupancy:
    blocks_per_sm: int
    warps_per_sm: int
    occupancy: float            # resident warps / max warps
    limiter: str                # which resource capped blocks_per_sm
    per_limit: dict[str, int]   # blocks allowed by each individual resource

    @property
    def fits(self) -> bool:
        return self.blocks_per_sm > 0


def occupancy(gpu: GPUSpec, launch: KernelLaunch) -> Occupancy:
    sm = gpu.sm
    wpb = launch.warps_per_block
    threads_alloc = wpb * WARP_SIZE                     # threads are allocated a warp at a time
    regs_per_block = launch.regs_per_thread * threads_alloc
    limits = {
        "blocks": sm.max_blocks,
        "threads": sm.max_threads // threads_alloc,
        "warps": sm.max_warps // wpb,
    }
    if regs_per_block:                     # a resource the kernel does not use cannot limit it
        limits["registers"] = sm.registers // regs_per_block
    if launch.smem_per_block:
        limits["shared_mem"] = sm.shared_mem_bytes // launch.smem_per_block
    blocks = min(limits.values())
    # Every resource that reaches the minimum is a limiter (ties are common).
    limiter = "=".join(k for k, v in limits.items() if v == blocks)
    warps_res = blocks * wpb
    return Occupancy(blocks, warps_res, warps_res / sm.max_warps, limiter, limits)


@dataclass(frozen=True)
class Waves:
    concurrent_blocks: int      # blocks the whole GPU can hold at once
    waves: int                  # ceil(grid / concurrent)
    last_wave_fill: float       # fraction of slots busy during the final wave
    sm_utilization: float       # average fraction of block slots busy across all waves
    idle_sms_first_wave: int    # SMs with nothing to do because the grid is too small


def waves(gpu: GPUSpec, launch: KernelLaunch) -> Waves:
    occ = occupancy(gpu, launch)
    if not occ.fits:
        raise ValueError(f"launch does not fit on one SM (limited by {occ.limiter})")
    slots = occ.blocks_per_sm * gpu.num_sms
    n_waves = math.ceil(launch.grid_blocks / slots)
    last = launch.grid_blocks - (n_waves - 1) * slots
    idle = max(0, gpu.num_sms - launch.grid_blocks)
    return Waves(slots, n_waves, last / slots, launch.grid_blocks / (n_waves * slots), idle)


def warps_to_hide_latency(mem_latency: int, alu_per_load: int, alu_latency: int = 1) -> int:
    """Little's-law estimate of warps one scheduler needs so it always has a ready warp.

    Each warp repeats: one load, then `alu_per_load` dependent arithmetic
    instructions. One round trip of a single warp therefore takes
    mem_latency + alu_per_load * alu_latency cycles but only occupies
    (alu_per_load + 1) issue slots. To keep a scheduler busy every cycle you need
    enough warps to fill the gap: round_trip / issue_slots_per_round_trip.
    """
    round_trip = mem_latency + alu_per_load * max(1, alu_latency)
    return math.ceil(round_trip / (alu_per_load + 1))
