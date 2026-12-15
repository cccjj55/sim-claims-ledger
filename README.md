# 仿真与求解器性能核验 · Benchmark evidence

**评审一项加速结果，先看基线、误差和计时范围。** 一次 GPU 共轭梯度求解中，迭代器报告的残差为 `9.70e-11`，代回原矩阵却得到 `2.26e-10`。同样以 `1e-10` 验收，前者通过、后者失败。[原始失败记录](https://github.com/cccjj55/fem-diffusion-cuda/blob/main/docs/strict_800.csv)说明了为什么历史求解段加速比不能直接代表同等精度下的端到端收益。

我为每条记录保存工作负载、硬件、来源和证据类别，用 Python 从 YAML 生成下图。CI 检查重复编号、缺失链接、本地测量的产物字段和图表是否同步。来源标签说明证据来自哪里，脚本不对第三方数字背书。

![按证据来源汇总的仿真与求解器数据](docs/claims_overview.svg)

[10 条结构化记录](data/claims.yaml) · [标签规则](docs/evidence-rules.md) · [检查程序](scripts/check_claims.py) · [绘图脚本](scripts/render_svg.py)

```bash
python -m pip install pyyaml
python scripts/check_claims.py
python -m unittest discover -s tests
python scripts/render_svg.py
```

## How to read a row

| label | meaning |
| --- | --- |
| `UPSTREAM` | quoted from the project's paper or README; no independent replication recorded here |
| `3P` | reproduced by a third party, with their hardware and version recorded |
| `MEASURED` | measured by a maintainer of this repo, with the artifact committed |

A row without a hardware field is not a row. A "faster" without a baseline is not a claim.

---

## 1. Parallel simulation: what the sources say

| engine | task | claim (as published) | hardware in the source | source | label |
| --- | --- | --- | --- | --- | --- |
| Isaac Gym | ANYmal locomotion (PPO) | flat terrain trained **under 4 min**, uneven terrain **~20 min** | single workstation GPU (source does not pin the model) | Rudin et al., CoRL 2021, [arXiv:2109.11978](https://arxiv.org/abs/2109.11978) | `UPSTREAM` |
| Isaac Gym | general RL training | **2–3 orders of magnitude** faster than CPU-sim + GPU-network setups | single GPU | Makoviychuk et al., [arXiv:2108.10470](https://arxiv.org/abs/2108.10470) | `UPSTREAM` |
| MuJoCo Playground (MJX) | quadrupeds, humanoids, hands, arms | "train policies **in minutes** on a single GPU", zero-shot sim-to-real | single GPU (model not pinned in the abstract) | Zakka et al., [arXiv:2502.08844](https://arxiv.org/abs/2502.08844) | `UPSTREAM` |
| MuJoCo / MJX (cart-pole) | throughput microbenchmark | MuJoCo CPU **212k** env-steps/s; MJX on CPU **522k** at 64 envs; MJX scales with env count, the Python loop does not | WSL2, CPU only (historical chart) | [sim-dt-pareto](https://github.com/cccjj55/sim-dt-pareto) | `MEASURED` |
| EnvPool (C++ threadpool) | MuJoCo `Ant-v3` | **~3M** raw simulation steps/sec (~20× over Python subprocess baseline) | NVIDIA DGX-A100 (256 CPU cores) | [sail-sg/envpool](https://github.com/sail-sg/envpool#readme) ([arXiv:2206.10558](https://arxiv.org/abs/2206.10558)) | `UPSTREAM` |
| MuJoCo 4.0.1 (Python vs MP vs `mujoco.rollout` vs C++ OpenMP) | 1-body & 12-body chains (48 tasks × 4k steps) | `1body`: py serial 968k/s, threads w=12 51k/s (0.05×), `proc_reuse` 5.43M/s, C++ OpenMP **10.75M/s (11.11×)**; `12body`: 104k → **566k–587k/s** | Intel i7-14650HX (WSL2, 6 physical cores / 12 threads), gcc 16.2.0 | [mujoco-omp-rollout v1.1.0](https://github.com/cccjj55/mujoco-omp-rollout) | `MEASURED` |

Two recent reruns are also recorded in the YAML. [MuJoCo cart–pole](https://github.com/cccjj55/sim-dt-pareto/blob/main/results/accuracy.csv) compares 201 aligned sample times. [The CUDA coverage probe](https://github.com/cccjj55/cuda-omp-roofline/blob/main/docs/probe96.csv) captures a false pass when a preceding kernel left correct values in the output buffer.

Two observations from the published results:

1. **"Minutes" claims are about a specific task on a specific GPU.** None of the abstracts pin the GPU model,
   which is exactly why the numbers are hard to reuse.
2. **The bottleneck is not always the physics.** In my own cart-pole run, the CPU baseline was flat from 8 to 64
   environments (209k → 212k env-steps/s) while MJX grew 1.5×–2.5× — the Python loop, not the integrator,
   was the limit. A GPU claim measured against a Python loop says little about the GPU.

---

## 2. Engines, and what each is actually good at

| engine | model | best at | watch out |
| --- | --- | --- | --- |
| [MuJoCo](https://github.com/google-deepmind/mujoco) / [MJX](https://github.com/google-deepmind/mujoco/tree/main/mjx) | CPU / JAX-on-GPU | contact-rich manipulation, fast single-env iteration, MJX for batched training | MJX recompiles per shape change; not a drop-in for large scenes |
| [Isaac Sim](https://github.com/isaac-sim/IsaacSim) / [Isaac Lab](https://github.com/isaac-sim/IsaacLab) | PhysX 5 on GPU | photoreal sensors, thousands of envs, legged RL at scale | install weight, GPU memory, version churn |
| [Gazebo](https://github.com/gazebosim/gz-sim) (Harmonic/Ionic) | ODE/DART/Bullet | ROS integration, sensor plugins, reproducible CI worlds | throughput per env is low; not built for 10k envs |
| [Brax](https://github.com/google/brax) | JAX | differentiable / batched RL research | model authoring is MJCF/URDF-adjacent, ecosystem smaller |
| [Genesis](https://github.com/Genesis-Embodied-AI/Genesis) | custom | very fast claims, broad feature list | young project; treat performance claims as unverified until versioned |
| [PyBullet](https://github.com/bulletphysics/bullet3) | CPU | quick scripts, education, legacy benchmark suites | no long-term roadmap |
| [Drake](https://github.com/RobotLocomotion/drake) | CPU | contact mechanics, optimization-based control, verification | not a throughput play |

---

## 3. Quadruped locomotion and navigation simulation

Starting points that are actually runnable, in the order I would read them.

**Training a gait**

| resource | what it gives you | note |
| --- | --- | --- |
| [legged_gym](https://github.com/leggedrobotics/legged_gym) | Isaac Gym training code for ANYmal, terrain curriculum | the paper behind the "4 minutes" claim; code matches |
| [IsaacLab](https://github.com/isaac-sim/IsaacLab) | successor stack, many legged tasks, manager-based configs | heavier, actively maintained |
| [MuJoCo Playground](https://github.com/google-deepmind/mujoco_playground) | MJX training for quadrupeds (Go1/Go2-class), `pip install playground` | smallest path from zero to a walking policy |
| [unitree_rl_gym](https://github.com/unitreerobotics/unitree_rl_gym) | Unitree Go2/A1/H1 environments, sim2sim scripts | pairs with `unitree_mujoco` for policy transfer checks |
| [walk-these-ways](https://github.com/Improbable-AI/walk-these-ways) | rapid locomotion adaptation, teacher-student | good reading for privileged training |

**Navigating terrain**

| resource | what it gives you |
| --- | --- |
| [elevation_mapping_cupy](https://github.com/leggedrobotics/elevation_mapping_cupy) | GPU elevation maps from depth, used in legged navigation stacks |
| [Nav2](https://github.com/ros-navigation/navigation2) | costmaps, planners, recovery behaviours — works for quadrupeds once a proper footprint and terrain layer exist |
| [grid_map](https://github.com/ANYbotics/grid_map) | 2.5D terrain representation, the usual glue between perception and planning |

**Reading, not running**

- Rudin et al. 2021 ([arXiv:2109.11978](https://arxiv.org/abs/2109.11978)) — the massively-parallel recipe and its curriculum.
- Lee et al., "Learning quadrupedal locomotion over challenging terrain" (Science Robotics 2020) — teacher-student, terrain perception.
- Hwangbo et al. 2019 (Science Robotics) — the sim-to-real pipeline that made legged RL credible: actuator model, latency, domain randomisation.
- Kumar et al., "RMA: Rapid Motor Adaptation" (RSS 2021) — adaptation without online system identification.

---

## 4. How to read a speedup (six questions)

Before you put a number in a slide, answer these. If any answer is "don't know", the number is decoration.

1. **Baseline what?** A speedup exists only against a named alternative. "10× faster" without a baseline is a mood.
2. **On which hardware?** The same code moves 3× between a laptop 4070 and an A100. GPU model, count, memory.
3. **Which version?** Physics engines change contact solvers between minor releases. Commit hash or version tag.
4. **What task and scene size?** 4k envs of cart-pole and 4k envs of a 20-DoF quadruped on rough terrain are not the same measurement.
5. **Which metric?** env-steps/s, wall-clock-to-reward, samples-to-threshold, and real-time factor are four different numbers. A paper that reports one and you quote another is a mismatch, not a result.
6. **How noisy?** One run is an anecdote. Best-of-three without spread is still an anecdote.

A useful habit: whenever you read "X is N× faster", write down what question 1 through 5 would need to be true.
Most of the time you cannot fill them in, and that tells you how much weight the claim can carry.

## 5. Quadruped simulation suites at a glance

Descriptive, not ranked. "Sim2real" means the suite ships an actuator model, latency model or domain randomisation
that the authors used on hardware.

| suite | engine | tasks | sim2real support | notes |
| --- | --- | --- | --- | --- |
| [legged_gym](https://github.com/leggedrobotics/legged_gym) | Isaac Gym | ANYmal / Cassie / A1 locomotion, terrain curriculum | actuator network + terrain curriculum from the paper | smallest readable codebase for the 4-minute result |
| [IsaacLab](https://github.com/isaac-sim/IsaacLab) | Isaac Sim (PhysX 5) | legged, manipulators, sensors, many envs | yes, plus sensor simulation | heavier install, actively maintained |
| [MuJoCo Playground](https://github.com/google-deepmind/mujoco_playground) | MJX | quadruped, humanoid, hands, arms | actuator + latency modelling in the task configs | `pip install playground`, lowest setup cost |
| [unitree_rl_gym](https://github.com/unitreerobotics/unitree_rl_gym) | Isaac Gym | Go2 / A1 / H1 | ships sim2sim scripts (Isaac to MuJoCo) | the sim2sim path is the useful part |
| [walk-these-ways](https://github.com/Improbable-AI/walk-these-ways) | Isaac Gym | rapid locomotion adaptation, teacher-student | privileged training + adaptation module | good reading for privileged learning |

Pick by what you need to prove, not by stars: to prove *throughput*, MuJoCo Playground gets you to a running
number in one evening; to prove *sim2real discipline*, legged_gym or walk-these-ways show the whole pipeline.

## 6. Motion control: where the milliseconds actually go

Real-time loops are the part of this field where claims age fastest and matter most.

- A 1 kHz loop has a 1 ms budget. A single missed deadline is a torque spike, not a slow frame.
- Typical end-to-end budget, in the order it is usually spent: sensor read → fieldbus transfer → controller compute →
  command write. On EtherCAT the frame itself is tens of microseconds; on a 115200 serial link a 20-byte frame is
  already ~1.7 ms, which blows the budget before any control code runs.
- `SCHED_FIFO` removes CFS scheduling noise but not interrupt or SMI jitter; `PREEMPT_RT` removes most of the rest.
  Measure `P99` and `max`, not the mean — the mean is always fine.

Measured jitter numbers from this account live in [servo-frame-probe](https://github.com/cccjj55/servo-frame-probe)

## Wanted rows (`good first issue`)

If you already have a reproducible log (`yaml` / `csv` / `json` + exact command + GPU/CPU model), PRs and issues are very welcome for these open gaps:

| category | engine / solver | what is missing (`3P` or `MEASURED`) | issue template |
| --- | --- | --- | --- |
| Physics rollout | **MuJoCo MJX (CUDA)** | `sim-dt-pareto` cart-pole & humanoid `--device cuda` env-steps/s on Ada / Blackwell / Hopper GPUs | [submit a number](https://github.com/cccjj55/sim-claims-ledger/issues/new?template=submit-a-number.yml) |
| Physics rollout | **Isaac Lab / PhysX 5** | Same cart-pole / Ant task with explicit `dt`, `substeps`, and reset cost separated | [submit a number](https://github.com/cccjj55/sim-claims-ledger/issues/new?template=submit-a-number.yml) |
| Physics rollout | **Genesis** | Multi-GPU & contact-rich manipulation FPS with exact scene / solver iterations | [submit a number](https://github.com/cccjj55/sim-claims-ledger/issues/new?template=submit-a-number.yml) |
| Sparse CAE | **FEM / Halo solvers** | `fem-diffusion-cuda --graded --precond` (`nx=400/800`) and `jacobi-halo-mpi` (`isend` vs `sendrecv`) across multi-node or AMD EPYC hosts | [submit a number](https://github.com/cccjj55/sim-claims-ledger/issues/new?template=submit-a-number.yml) |
and are labelled there as synthetic until a board is attached.

---

## 7. What this repo refuses to do

- Quote a speedup without the baseline it was measured against.
- Quote a throughput without the hardware.
- Present an upstream claim as a reproduction.
- Rank engines by one number. A simulator that trains a policy in four minutes and cannot reproduce a contact
  sequence is not "faster" in any useful sense.

---

## Contributing

If you have a number with a source, a hardware line and a version, open an issue using the *submit a number*
template. The bar is in [docs/evidence-rules.md](docs/evidence-rules.md). Contradicting rows are welcome —
a `3P` row that disagrees with an `UPSTREAM` row is the most valuable thing this repo can hold.

## License

MIT for the text and tables. Quoted numbers remain the property of their sources; each row links to one.
