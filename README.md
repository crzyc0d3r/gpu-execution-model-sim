# gpu-execution-model-sim

A small, dependency-free Python model of **how a GPU organizes work**: a kernel launch becomes a grid, the grid is split into thread blocks, blocks into 32-thread warps, blocks are placed on streaming multiprocessors (SMs), and warp schedulers pick which warp issues next. Every level of that hierarchy is something you can run, print, and measure.

## Why

A GPU does not run one big job. It keeps dividing the job until thousands of simple, identical operations can run side by side:

```
kernel launch → grid → thread blocks → warps (32 threads) → lanes
                       blocks are assigned to SMs → their warps are scheduled onto compute units
```

Most GPU performance advice follows from that structure, but it is hard to see on real hardware, where profilers report the *results* rather than the mechanism. This project rebuilds the mechanism at a scale where you can watch it:

| Question | What the model shows |
| --- | --- |
| Where does thread `i` actually run? | `blockIdx`, `threadIdx`, warp and lane for any global id; partial warps; the idle lanes in the tail block |
| Why does branching hurt? | A warp shares one instruction stream. If its lanes disagree at an `if`, both sides execute one after the other with lanes masked off. |
| Why do registers and shared memory matter? | They cap how many blocks, and so how many warps, can be resident on an SM (occupancy). |
| How does a GPU cope with slow memory? | It doesn't make memory faster. While one warp waits, the scheduler issues from another resident warp, and switching is free because every warp's state already lives on the SM. A cycle-level simulation shows utilization rising with resident warps, matching a Little's-law estimate. |
| Why does workload size matter? | Too few blocks leave SMs idle. One block past a full "wave" costs almost a whole extra wave. |

It is a teaching model, not a performance predictor. Caches, memory bandwidth, dual issue, tensor cores and register-allocation granularity are left out on purpose so the core mechanism stays visible.

## Architecture

```mermaid
flowchart LR
    subgraph launch["launch.py"]
        K[KernelLaunch<br/>grid × block] --> G[grid of blocks]
        G --> W[warps of 32 lanes<br/>coord / lane utilization]
    end
    HW["hardware.py<br/>SMSpec / GPUSpec<br/>(a100-like, toy)"] --> OCC
    K --> OCC["occupancy.py<br/>blocks per SM, limiter,<br/>waves, Little's law"]
    W --> SIMT["simt.py<br/>one warp, active mask:<br/>Alu / Branch / Loop<br/>→ issues, SIMT efficiency"]
    OCC --> SCHED["scheduler.py<br/>cycle sim: block dispatcher<br/>→ SMs → warp schedulers<br/>(lrr / gto, memory latency)"]
    HW --> SCHED
    SIMT --> CLI["cli.py<br/>5 walkthrough demos"]
    OCC --> CLI
    SCHED --> CLI
```

## Code map

```
gpu-execution-model-sim/
├── gpusim/
│   ├── hardware.py    SM and GPU limits: resident threads/warps/blocks, registers, shared memory,
│   │                  schedulers, ALU and memory latency. Presets: `a100-like` (compute-capability 8.0
│   │                  residency limits) and a small `toy` GPU for fast cycle simulations.
│   ├── launch.py      KernelLaunch (gridDim × blockDim, regs/thread, smem/block) and its decomposition:
│   │                  coord() maps a global thread id to block/thread/warp/lane; warps() lists every warp
│   │                  with launched vs. useful lanes; lane_utilization() measures tail-block waste.
│   ├── simt.py        Executes a kernel body (tree of Alu / Branch / Loop ops) for one warp with an active
│   │                  mask. Divergent branches run both sides serially; loops run until the slowest lane
│   │                  finishes. Reports issued instructions, useful lane-ops and SIMT efficiency.
│   ├── occupancy.py   Blocks per SM allowed by each resource (blocks, threads, warps, registers, shared
│   │                  memory) and which one binds; waves needed to drain a grid; Little's-law estimate of
│   │                  warps needed to hide memory latency.
│   ├── scheduler.py   Cycle-level simulation. A dispatcher places blocks on the least-loaded SM with a free
│   │                  slot; each warp scheduler issues ≤1 instruction/cycle from a ready warp (loose
│   │                  round-robin or greedy-then-oldest); loads stall a warp for `mem_latency` (optionally
│   │                  jittered). Reports cycles, issue utilization, SM utilization, block placement/timing.
│   └── __init__.py    Public API.
├── cli.py             Five demos, one per level of the hierarchy (see below).
├── tests/
│   └── test_gpusim.py 21 tests: index math, partial warps, divergence costs (incl. nested branches and
│                      loops), occupancy limiters, waves, single-warp latency, latency hiding, issue limits,
│                      per-SM residency never exceeding occupancy, determinism.
└── requirements.txt   Only pytest (for the tests); the package itself uses the standard library.
```

How the pieces fit: `launch.py` turns a launch into blocks and warps; `simt.py` prices what one warp does with its 32 lanes; `occupancy.py` decides how many of those warps can sit on an SM at once; `scheduler.py` takes that residency budget and simulates warps sharing an SM's issue slots while waiting on memory. `cli.py` strings them together.

## Run it

```bash
python -m venv .venv && source .venv/bin/activate   # optional
pip install -r requirements.txt                     # pytest only

python cli.py            # all five demos (takes well under a second)
python cli.py latency    # or one of: hierarchy, divergence, occupancy, latency, waves
python -m pytest -q
```

Requires Python 3.10+.

## What the demos print

**1. Hierarchy.** `vector_add` over 10,000 elements with `blockDim=256` becomes 40 blocks × 8 warps = 320 warps. The last block's warps have `[16, 0, 0, 0, 0, 0, 0, 0]` useful lanes, so 97.66% of launched lanes do work. `i = 9999` lands on block 39, thread 15, warp 0, lane 15. A 33-thread block still costs two warps.

**2. Divergence.** An `if/else` with 8 instructions per side:

| Branch condition | Issues per warp | SIMT efficiency |
| --- | --- | --- |
| `i % 2 == 0` (lanes disagree) | 19 | 58% |
| `(i / 32) % 2 == 0` (whole warp agrees) | 11 | 100% |

Same arithmetic, 1.73× more warp-instructions for the divergent layout across a 4096-thread launch. A loop whose trip count varies 1..32 across lanes runs 32 iterations for the whole warp (52% efficiency).

**3. Occupancy** (A100-like SM: 64 warps, 32 blocks, 64K registers, 164 KB shared memory):

| Launch | Blocks/SM | Warps/SM | Occupancy | Limiter |
| --- | --- | --- | --- | --- |
| 256 threads, 32 regs | 8 | 64 | 100% | threads = warps = registers |
| 256 threads, 64 regs | 4 | 32 | 50% | registers |
| 256 threads, 128 regs | 2 | 16 | 25% | registers |
| 256 threads, 48 KB smem | 3 | 24 | 38% | shared memory |
| 32 threads, 16 regs | 32 | 32 | 50% | blocks |

**4. Latency hiding** (one toy SM, 2 schedulers, 200-cycle loads, 8 dependent ALU ops per load). Little's law says about 26 warps per scheduler (52 per SM) keep the issue slots full:

| Resident warps | Cycles | Issue utilization | Same, fixed latency |
| --- | --- | --- | --- |
| 1 | 9,371 | 2% | 2% |
| 8 | 9,426 | 15% | 16% |
| 32 | 9,693 | 59% | 44% |
| 64 | 11,988 | 96% | 63% |

32 warps finish in about the time one warp takes: each warp still waits the full latency, but the waits overlap. The right column shows a simulation artifact worth knowing about: with perfectly fixed latency, identical warps under round-robin stay in lockstep and all stall at the same moment. A little latency jitter (as real DRAM has) breaks that up. Rows above 32 warps exceed the toy SM's residency limit and are shown only to complete the curve.

**5. Waves.** On the 4-SM toy GPU (8 block slots per SM, 32 in total):

| Blocks | Waves | Last-wave fill | SM utilization | Cycles |
| --- | --- | --- | --- | --- |
| 2 | 1 | 6% | 50% | 929 |
| 32 | 1 | 100% | 100% | 1,315 |
| 33 | 2 | 3% | 69% | 2,241 |
| 64 | 2 | 100% | 100% | 2,569 |

Two blocks leave half the SMs with nothing to do. 33 blocks take 70% longer than 32 because the 33rd block runs an almost empty second wave.

## Using the API

```python
from gpusim import A100_LIKE, KernelLaunch, Alu, Branch, occupancy, run_warp, simulate, memory_bound_program, TOY

k = KernelLaunch(grid_blocks=432, block_threads=256, regs_per_thread=96)
print(occupancy(A100_LIKE, k))           # blocks/warps per SM and the limiting resource

body = [Alu("load"), Branch(lambda i: i < 8, then=[Alu()] * 20), Alu("store")]
print(run_warp(body, range(32)).simt_efficiency)

r = simulate(TOY, KernelLaunch(48, 128), memory_bound_program(loads=10, alu_per_load=6),
             policy="gto", mem_jitter=0.2)
print(r.cycles, r.issue_utilization, r.sm_utilization)
```

## Further reading

- NVIDIA, [CUDA C++ Programming Guide](https://docs.nvidia.com/cuda/cuda-c-programming-guide/): the programming model (grids, blocks, warps, SIMT) and the per-compute-capability limits used for the `a100-like` preset.
- NVIDIA, [CUDA C++ Best Practices Guide](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/): occupancy, divergence and latency hiding.
