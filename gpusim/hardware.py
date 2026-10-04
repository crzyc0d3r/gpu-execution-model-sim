"""Hardware descriptions: what one streaming multiprocessor (SM) can hold and how many SMs a GPU has.

Only the limits that shape *how work is organized* are modelled: residency limits
(threads, warps, blocks, registers, shared memory), the number of warp schedulers,
and two latencies (arithmetic and global-memory). Everything else (caches, tensor
cores, clocks, register-allocation granularity) is deliberately left out.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

WARP_SIZE = 32


@dataclass(frozen=True)
class SMSpec:
    max_threads: int = 2048          # resident threads per SM
    max_warps: int = 64              # resident warps per SM
    max_blocks: int = 32             # resident thread blocks per SM
    registers: int = 65_536          # 32-bit registers per SM
    shared_mem_bytes: int = 164 * 1024
    schedulers: int = 4              # warp schedulers; each issues <= 1 instruction / cycle
    alu_latency: int = 4             # cycles before a dependent instruction can issue
    mem_latency: int = 400           # cycles for a global-memory load to return

    def __post_init__(self) -> None:
        if self.max_warps * WARP_SIZE < self.max_threads:
            raise ValueError("max_warps * 32 must cover max_threads")
        if self.schedulers < 1:
            raise ValueError("an SM needs at least one warp scheduler")


@dataclass(frozen=True)
class GPUSpec:
    name: str
    num_sms: int
    sm: SMSpec

    def with_sms(self, n: int) -> "GPUSpec":
        return replace(self, num_sms=n)


# Residency limits follow NVIDIA's published numbers for compute capability 8.0
# (A100): 108 SMs, 2048 threads / 64 warps / 32 blocks / 64K registers / up to
# 164 KB shared memory per SM, 4 warp schedulers per SM. Latencies are round
# illustrative values, not measurements.
A100_LIKE = GPUSpec("a100-like", num_sms=108, sm=SMSpec())

# A small device that keeps cycle-level simulations fast and their output readable.
TOY = GPUSpec(
    "toy",
    num_sms=4,
    sm=SMSpec(max_threads=1024, max_warps=32, max_blocks=8, registers=32_768,
              shared_mem_bytes=48 * 1024, schedulers=2, alu_latency=4, mem_latency=200),
)

PRESETS = {g.name: g for g in (A100_LIKE, TOY)}
