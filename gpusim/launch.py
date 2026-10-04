"""Kernel launch -> grid -> thread blocks -> warps -> threads.

A kernel launch describes *all* the work of one call. This module breaks it down
exactly the way the hardware sees it, using 1-D grids and blocks (the 2-D/3-D
cases only change how indices are computed, not the hierarchy).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterator

from .hardware import WARP_SIZE


@dataclass(frozen=True)
class KernelLaunch:
    grid_blocks: int                 # blocks in the grid (gridDim.x)
    block_threads: int               # threads per block (blockDim.x)
    regs_per_thread: int = 32
    smem_per_block: int = 0          # bytes of shared memory per block
    name: str = "kernel"

    def __post_init__(self) -> None:
        if self.grid_blocks < 1 or self.block_threads < 1:
            raise ValueError("grid and block must be non-empty")
        if self.block_threads > 1024:
            raise ValueError("a block may hold at most 1024 threads")

    @classmethod
    def for_elements(cls, n: int, block_threads: int = 256, **kw) -> "KernelLaunch":
        """The usual `ceil(n / blockDim)` launch for an element-wise kernel."""
        return cls(grid_blocks=math.ceil(n / block_threads), block_threads=block_threads, **kw)

    @property
    def warps_per_block(self) -> int:
        return math.ceil(self.block_threads / WARP_SIZE)

    @property
    def total_threads(self) -> int:
        return self.grid_blocks * self.block_threads

    @property
    def total_warps(self) -> int:
        return self.grid_blocks * self.warps_per_block


@dataclass(frozen=True)
class ThreadCoord:
    global_id: int
    block: int        # blockIdx.x
    thread: int       # threadIdx.x
    warp: int         # warp index inside the block
    lane: int         # lane inside the warp (0..31)


def coord(launch: KernelLaunch, global_id: int) -> ThreadCoord:
    """Where a global thread id lives: global = blockIdx * blockDim + threadIdx."""
    if not 0 <= global_id < launch.total_threads:
        raise IndexError(global_id)
    block, thread = divmod(global_id, launch.block_threads)
    warp, lane = divmod(thread, WARP_SIZE)
    return ThreadCoord(global_id, block, thread, warp, lane)


@dataclass(frozen=True)
class WarpInfo:
    block: int
    warp: int
    lanes_launched: int   # < 32 when blockDim is not a multiple of 32
    lanes_useful: int     # lanes whose global id is < n (the `if (i < n)` guard)


def warps(launch: KernelLaunch, n_elements: int | None = None) -> Iterator[WarpInfo]:
    """Every warp the launch creates, with how many of its 32 lanes do useful work."""
    n = launch.total_threads if n_elements is None else n_elements
    for b in range(launch.grid_blocks):
        for w in range(launch.warps_per_block):
            first = w * WARP_SIZE
            launched = min(WARP_SIZE, launch.block_threads - first)
            g0 = b * launch.block_threads + first
            useful = max(0, min(launched, n - g0))
            yield WarpInfo(b, w, launched, useful)


def lane_utilization(launch: KernelLaunch, n_elements: int) -> float:
    """Useful lanes / (32 * warps). Partial warps and the tail block lower it."""
    ws = list(warps(launch, n_elements))
    return sum(w.lanes_useful for w in ws) / (WARP_SIZE * len(ws))
