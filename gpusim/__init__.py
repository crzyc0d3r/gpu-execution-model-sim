"""A small, readable model of how a GPU organizes work: kernel -> grid -> blocks -> warps -> threads,
blocks placed on SMs, warps issued by schedulers that hide memory latency."""
from .hardware import A100_LIKE, PRESETS, TOY, WARP_SIZE, GPUSpec, SMSpec
from .launch import KernelLaunch, coord, lane_utilization, warps
from .occupancy import occupancy, warps_to_hide_latency, waves
from .scheduler import latency_hiding_curve, memory_bound_program, simulate
from .simt import Alu, Branch, Loop, run_kernel, run_warp

__all__ = [
    "A100_LIKE", "PRESETS", "TOY", "WARP_SIZE", "GPUSpec", "SMSpec",
    "KernelLaunch", "coord", "lane_utilization", "warps",
    "occupancy", "warps_to_hide_latency", "waves",
    "latency_hiding_curve", "memory_bound_program", "simulate",
    "Alu", "Branch", "Loop", "run_kernel", "run_warp",
]
