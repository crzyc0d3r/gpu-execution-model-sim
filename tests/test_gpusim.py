import pytest

from gpusim import (A100_LIKE, TOY, WARP_SIZE, Alu, Branch, KernelLaunch, Loop, coord, lane_utilization,
                    latency_hiding_curve, memory_bound_program, occupancy, run_kernel, run_warp, simulate,
                    warps, warps_to_hide_latency, waves)


# --- launch hierarchy -------------------------------------------------------

def test_grid_for_elements_rounds_up():
    k = KernelLaunch.for_elements(10_000, 256)
    assert k.grid_blocks == 40
    assert k.warps_per_block == 8
    assert k.total_warps == 320


def test_coord_round_trip():
    k = KernelLaunch(grid_blocks=7, block_threads=96)
    for g in range(k.total_threads):
        c = coord(k, g)
        assert c.block * k.block_threads + c.thread == g
        assert c.warp * WARP_SIZE + c.lane == c.thread
        assert 0 <= c.lane < WARP_SIZE


def test_partial_warp_and_tail_block():
    k = KernelLaunch(grid_blocks=1, block_threads=33)
    ws = list(warps(k))
    assert [w.lanes_launched for w in ws] == [32, 1]
    k2 = KernelLaunch.for_elements(10_000, 256)
    tail = [w.lanes_useful for w in warps(k2, 10_000) if w.block == 39]
    assert tail == [16, 0, 0, 0, 0, 0, 0, 0]
    assert lane_utilization(k2, 10_000) == pytest.approx(10_000 / 10_240)


def test_block_size_limit():
    with pytest.raises(ValueError):
        KernelLaunch(1, 2048)


# --- SIMT divergence ----------------------------------------------------------

def test_uniform_warp_skips_untaken_side():
    prog = [Branch(lambda i: True, then=[Alu()] * 5, orelse=[Alu()] * 5)]
    s = run_warp(prog, range(32))
    assert s.issues == 1 + 5
    assert s.divergent_branches == 0
    assert s.simt_efficiency == 1.0


def test_divergent_warp_runs_both_sides():
    prog = [Branch(lambda i: i % 2 == 0, then=[Alu()] * 5, orelse=[Alu()] * 5)]
    s = run_warp(prog, range(32))
    assert s.issues == 1 + 5 + 5
    assert s.divergent_branches == 1
    assert s.lane_ops == 32 + 16 * 5 + 16 * 5


def test_nested_divergence_serializes_every_path():
    inner = Branch(lambda i: i % 4 < 2, then=[Alu()], orelse=[Alu()])
    prog = [Branch(lambda i: i < 16, then=[inner], orelse=[inner])]
    s = run_warp(prog, range(32))
    # outer branch + 2 inner branches + 4 single-instruction paths
    assert s.issues == 1 + 2 + 4
    assert s.divergent_branches == 3


def test_loop_runs_until_slowest_lane():
    s = run_warp([Loop(lambda i: 1 + i, body=[Alu()])], range(32))
    # 32 iterations of body, 33 loop checks
    assert s.issues == 32 + 33
    body = sum(32 - i for i in range(32))                 # lanes still looping at iteration i
    checks = 32 + sum(33 - i for i in range(1, 33))       # lanes evaluating the i-th check
    assert s.lane_ops == body + checks


def test_run_kernel_counts_tail_warps():
    k = KernelLaunch(grid_blocks=2, block_threads=64)
    s = run_kernel(k, [Alu()] * 3, n_elements=40)
    # warps: 32 useful, 8 useful, 0, 0 -> two warps run 3 instr, two exit after guard
    assert s.issues == 3 + 3 + 1 + 1
    assert s.lane_ops == 3 * 32 + 3 * 8


# --- occupancy ----------------------------------------------------------------

def test_register_pressure_lowers_occupancy():
    lo = occupancy(A100_LIKE, KernelLaunch(10, 256, regs_per_thread=32))
    hi = occupancy(A100_LIKE, KernelLaunch(10, 256, regs_per_thread=128))
    assert lo.warps_per_sm == 64 and lo.occupancy == 1.0
    assert hi.blocks_per_sm == 2 and hi.limiter == "registers"


def test_shared_memory_limit():
    o = occupancy(A100_LIKE, KernelLaunch(10, 256, regs_per_thread=16, smem_per_block=48 * 1024))
    assert o.blocks_per_sm == 3 and o.limiter == "shared_mem"


def test_small_blocks_hit_block_limit():
    o = occupancy(A100_LIKE, KernelLaunch(10, 32, regs_per_thread=16))
    assert o.blocks_per_sm == 32 and o.limiter == "blocks" and o.occupancy == 0.5


def test_waves_and_tail():
    full = waves(TOY, KernelLaunch(32, 128))
    assert (full.waves, full.last_wave_fill) == (1, 1.0)
    over = waves(TOY, KernelLaunch(33, 128))
    assert over.waves == 2 and over.last_wave_fill == pytest.approx(1 / 32)
    assert waves(TOY, KernelLaunch(2, 128)).idle_sms_first_wave == 2


def test_littles_law_estimate():
    assert warps_to_hide_latency(200, 8, 4) == 26
    assert warps_to_hide_latency(0, 4, 1) == 1


# --- cycle simulation -----------------------------------------------------------

def test_single_warp_runtime_is_pure_latency():
    sm = TOY.sm
    prog = memory_bound_program(3, 2)
    (_, cycles, _), = latency_hiding_curve(sm, prog, [1], mem_jitter=0.0)
    assert cycles == 3 * (sm.mem_latency + 2 * sm.alu_latency)


def test_more_warps_hide_latency():
    curve = latency_hiding_curve(TOY.sm, memory_bound_program(20, 8), [1, 8, 32, 64])
    utils = [u for _, _, u in curve]
    assert utils == sorted(utils)
    assert utils[0] < 0.05 and utils[-1] > 0.9
    # 32x the work in far less than 32x the time
    assert curve[2][1] < 1.2 * curve[0][1]


def test_issue_never_exceeds_one_per_scheduler_per_cycle():
    r = simulate(TOY, KernelLaunch(64, 128), memory_bound_program(4, 8))
    assert r.issued == 64 * 4 * (4 * 9)
    assert r.issued <= r.issue_slots


def test_blocks_spread_across_sms_and_respect_occupancy():
    k = KernelLaunch(12, 128)
    r = simulate(TOY, k, memory_bound_program(2, 4))
    assert set(r.block_sm.values()) == set(range(TOY.num_sms))
    assert len(r.block_end) == 12
    cap = occupancy(TOY, k).blocks_per_sm
    for t in range(r.cycles):
        for s in range(TOY.num_sms):
            live = [b for b, sm in r.block_sm.items() if sm == s and r.block_start[b] <= t < r.block_end[b]]
            assert len(live) <= cap


def test_too_few_blocks_idle_sms():
    r = simulate(TOY, KernelLaunch(2, 128), memory_bound_program(2, 4))
    assert r.sm_utilization == pytest.approx(0.5)


def test_extra_wave_costs_time():
    prog = memory_bound_program(4, 8)
    t32 = simulate(TOY, KernelLaunch(32, 128), prog).cycles
    t33 = simulate(TOY, KernelLaunch(33, 128), prog).cycles
    assert t33 > 1.5 * t32


def test_policies_and_jitter_are_deterministic():
    prog = memory_bound_program(5, 4)
    a = simulate(TOY, KernelLaunch(8, 128), prog, policy="gto", mem_jitter=0.2, seed=3)
    b = simulate(TOY, KernelLaunch(8, 128), prog, policy="gto", mem_jitter=0.2, seed=3)
    assert a.cycles == b.cycles
    with pytest.raises(ValueError):
        simulate(TOY, KernelLaunch(8, 128), prog, policy="fifo")
