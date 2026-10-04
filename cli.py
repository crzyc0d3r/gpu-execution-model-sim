"""Walk through how a GPU organizes work, one level of the hierarchy at a time.

    python cli.py hierarchy     kernel -> grid -> blocks -> warps -> threads
    python cli.py divergence    what an if/else inside a warp costs
    python cli.py occupancy     how many warps fit on an SM, and what limits it
    python cli.py latency       resident warps vs. memory-latency hiding (cycle sim)
    python cli.py waves         too few blocks leave SMs idle (cycle sim)
    python cli.py all
"""
from __future__ import annotations

import argparse
from collections import Counter

from gpusim import (A100_LIKE, TOY, Alu, Branch, KernelLaunch, Loop, coord, lane_utilization,
                    latency_hiding_curve, memory_bound_program, occupancy, run_kernel, run_warp,
                    simulate, warps, warps_to_hide_latency, waves)


def rule(title: str) -> None:
    print(f"\n=== {title} " + "=" * max(0, 66 - len(title)))


def demo_hierarchy() -> None:
    rule("1) kernel -> grid -> blocks -> warps -> threads")
    n = 10_000
    k = KernelLaunch.for_elements(n, block_threads=256, name="vector_add")
    print(f"vector_add over n={n:,} elements, blockDim=256")
    print(f"  grid           : {k.grid_blocks} blocks  (ceil({n}/256))")
    print(f"  each block     : {k.block_threads} threads = {k.warps_per_block} warps of 32")
    print(f"  whole launch   : {k.total_threads:,} threads in {k.total_warps} warps")
    tail = [w for w in warps(k, n) if w.block == k.grid_blocks - 1]
    print(f"  last block     : useful lanes per warp = {[w.lanes_useful for w in tail]}"
          f"  (the `if (i < n)` guard idles the rest)")
    print(f"  lane utilization over the launch: {lane_utilization(k, n):.2%}")
    print("  where a few global thread ids live:")
    for g in (0, 31, 32, 255, 256, 9_999):
        c = coord(k, g)
        print(f"    i={g:>5}  ->  blockIdx={c.block:>2}  threadIdx={c.thread:>3}  warp={c.warp}  lane={c.lane:>2}")
    k33 = KernelLaunch(grid_blocks=1, block_threads=33)
    print(f"  blockDim=33 still costs {k33.warps_per_block} warps "
          f"(the 2nd warp runs 1 of 32 lanes): pick multiples of 32")
    r = simulate(TOY, KernelLaunch(grid_blocks=12, block_threads=128), memory_bound_program(2, 4))
    per_sm = Counter(r.block_sm.values())
    print(f"  block placement on the {TOY.num_sms}-SM toy GPU (independent, greedy): "
          + ", ".join(f"SM{s}: {per_sm[s]} blocks" for s in range(TOY.num_sms)))


def demo_divergence() -> None:
    rule("2) warp divergence: one instruction stream, 32 lanes")
    body = [Alu("load"), Branch(lambda i: i % 2 == 0, then=[Alu("a")] * 8, orelse=[Alu("b")] * 8), Alu("store")]
    uniform = [Alu("load"), Branch(lambda i: (i // 32) % 2 == 0, then=[Alu("a")] * 8, orelse=[Alu("b")] * 8),
               Alu("store")]
    s_div = run_warp(body, range(32))
    s_uni_even = run_warp(uniform, range(0, 32))
    print("if/else with 8 instructions per side:")
    print(f"  split by (i % 2)        -> {s_div.issues} issues, SIMT efficiency {s_div.simt_efficiency:.0%}"
          "  (both sides run, half the lanes masked each time)")
    print(f"  split by (i / 32) % 2   -> {s_uni_even.issues} issues, SIMT efficiency {s_uni_even.simt_efficiency:.0%}"
          "  (whole warp agrees, other side skipped)")
    k = KernelLaunch.for_elements(4096, 256)
    a, b = run_kernel(k, body, 4096), run_kernel(k, uniform, 4096)
    print(f"  over a 4096-thread launch: {a.issues} vs {b.issues} warp-instructions "
          f"({a.issues / b.issues:.2f}x more for the divergent layout)")
    loop = [Loop(lambda i: 1 + (i % 32), body=[Alu("work")] * 2)]
    s = run_warp(loop, range(32))
    print(f"  loop with per-lane trip counts 1..32: warp runs 32 iterations for everyone, "
          f"SIMT efficiency {s.simt_efficiency:.0%}")


def demo_occupancy() -> None:
    rule("3) occupancy: how many warps can wait on one SM")
    g = A100_LIKE
    cases = [
        ("256 thr, 32 regs", KernelLaunch(1000, 256, regs_per_thread=32)),
        ("256 thr, 64 regs", KernelLaunch(1000, 256, regs_per_thread=64)),
        ("256 thr, 128 regs", KernelLaunch(1000, 256, regs_per_thread=128)),
        ("256 thr, 48KB smem", KernelLaunch(1000, 256, smem_per_block=48 * 1024)),
        ("64 thr, 32 regs", KernelLaunch(1000, 64, regs_per_thread=32)),
        ("32 thr, 16 regs", KernelLaunch(1000, 32, regs_per_thread=16)),
    ]
    print(f"{g.name}: max {g.sm.max_warps} warps / {g.sm.max_blocks} blocks / "
          f"{g.sm.registers:,} regs / {g.sm.shared_mem_bytes // 1024} KB smem per SM")
    print(f"  {'launch':<20}{'blocks/SM':>10}{'warps/SM':>10}{'occupancy':>11}  limiter")
    for label, k in cases:
        o = occupancy(g, k)
        print(f"  {label:<20}{o.blocks_per_sm:>10}{o.warps_per_sm:>10}{o.occupancy:>11.0%}  {o.limiter}")


def demo_latency() -> None:
    rule("4) latency hiding: the scheduler always needs another ready warp")
    sm = TOY.sm
    alu_per_load = 8
    prog = memory_bound_program(loads=40, alu_per_load=alu_per_load)
    need = warps_to_hide_latency(sm.mem_latency, alu_per_load, sm.alu_latency)
    print(f"one SM, {sm.schedulers} schedulers, load latency {sm.mem_latency} cycles, "
          f"{alu_per_load} dependent ALU ops per load, 40 loads per warp")
    print(f"  Little's law: ~{need} warps per scheduler (~{need * sm.schedulers} per SM) to never stall")
    counts = [1, 4, 8, 16, 32, 48, 64, 96]
    jittered = latency_hiding_curve(sm, prog, counts, policy="lrr", mem_jitter=0.25)
    lockstep = latency_hiding_curve(sm, prog, counts, policy="lrr", mem_jitter=0.0)
    print(f"  {'warps':>6}{'cycles':>9}{'issue util':>12}   {'(fixed latency)':>15}")
    for (n, cyc, util), (_, _, u0) in zip(jittered, lockstep):
        bar = "#" * round(util * 30)
        note = "  <- beyond this SM's residency limit" if n > sm.max_warps else ""
        print(f"  {n:>6}{cyc:>9}{util:>12.0%}   {u0:>15.0%}  {bar:<30}{note}")
    print("  Each warp still waits the full latency; with more warps resident, those waits overlap\n"
          "  with other warps' arithmetic. Occupancy caps how far this goes. With perfectly fixed\n"
          "  latency, identical warps stay in lockstep and stall together (right column).")


def demo_waves() -> None:
    rule("5) workload size: too few blocks leave SMs idle")
    prog = memory_bound_program(4, 8)
    print(f"toy GPU: {TOY.num_sms} SMs; blocks of 128 threads (4 warps)")
    print(f"  {'blocks':>7}{'slots':>7}{'waves':>7}{'last-wave fill':>16}{'SM util':>9}{'cycles':>8}{'cyc/block':>11}")
    for nb in (2, 4, 8, 16, 32, 33, 64):
        k = KernelLaunch(nb, 128, regs_per_thread=32)
        w = waves(TOY, k)
        r = simulate(TOY, k, prog)
        print(f"  {nb:>7}{w.concurrent_blocks:>7}{w.waves:>7}{w.last_wave_fill:>16.0%}"
              f"{r.sm_utilization:>9.0%}{r.cycles:>8}{r.cycles / nb:>11.1f}")
    print("  A grid smaller than the GPU idles SMs; one block past a full wave buys a nearly empty extra wave.")


DEMOS = {"hierarchy": demo_hierarchy, "divergence": demo_divergence, "occupancy": demo_occupancy,
         "latency": demo_latency, "waves": demo_waves}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("demo", choices=[*DEMOS, "all"], nargs="?", default="all")
    args = p.parse_args()
    for name, fn in DEMOS.items():
        if args.demo in (name, "all"):
            fn()


if __name__ == "__main__":
    main()
