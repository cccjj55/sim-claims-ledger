# Simulation benchmark ledger

A collection of ten performance records for robotics simulators and numerical solvers. Each entry links a workload and hardware configuration to its source, with separate labels for published results, third-party reproductions and local measurements.

![Simulation and solver records grouped by evidence source](docs/claims_overview.svg)

[Benchmark data](data/claims.yaml) · [Evidence rules](docs/evidence-rules.md) · [Record validator](scripts/check_claims.py) · [Chart generator](scripts/render_svg.py)

## Verification example

In a [CUDA conjugate gradient run](https://github.com/cccjj55/fem-diffusion-cuda/blob/main/docs/strict_800.csv), the solver reported a relative residual of `9.70e-11`. Recomputing it from the original matrix gave `2.26e-10`, above the `1e-10` tolerance. The historical speedup covers the solve phase alone. An end-to-end comparison at equal accuracy requires a run that passes the independent check.

## Reproduce the ledger

```bash
python -m pip install pyyaml
python scripts/check_claims.py
python -m unittest discover -s tests
python scripts/render_svg.py
```

CI checks for duplicate IDs, missing source links, absent artifacts on local measurements and differences between the data and chart. The checks validate the records. Independent replication is tracked separately.

## Evidence labels

| label | meaning |
| --- | --- |
| `UPSTREAM` | Reported in the original paper or README. No independent replication is recorded here. |
| `3P` | Reproduced by a third party with documented hardware and software versions. |
| `MEASURED` | Measured by a project maintainer with a committed result file. |

Record the hardware and baseline alongside any speedup. Mark unknown hardware details explicitly.

## Parallel simulation results

| engine | task | claim (as published) | hardware in the source | source | label |
| --- | --- | --- | --- | --- | --- |
| Isaac Gym | ANYmal locomotion (PPO) | flat terrain trained **under 4 min**, uneven terrain **~20 min** | single workstation GPU (source does not pin the model) | Rudin et al., CoRL 2021, [arXiv:2109.11978](https://arxiv.org/abs/2109.11978) | `UPSTREAM` |
| Isaac Gym | general RL training | **2–3 orders of magnitude** faster than CPU-sim + GPU-network setups | single GPU | Makoviychuk et al., [arXiv:2108.10470](https://arxiv.org/abs/2108.10470) | `UPSTREAM` |
| MuJoCo Playground (MJX) | quadrupeds, humanoids, hands, arms | "train policies **in minutes** on a single GPU", zero-shot sim-to-real | single GPU (model not pinned in the abstract) | Zakka et al., [arXiv:2502.08844](https://arxiv.org/abs/2502.08844) | `UPSTREAM` |
| MuJoCo / MJX (cart-pole) | throughput microbenchmark | MuJoCo CPU **212k** env-steps/s / MJX on CPU **522k** at 64 envs / MJX scales with env count, the Python loop does not | WSL2, CPU only (historical chart) | [sim-dt-pareto](https://github.com/cccjj55/sim-dt-pareto) | `MEASURED` |
| EnvPool (C++ threadpool) | MuJoCo `Ant-v3` | **~3M** raw simulation steps/sec (~20× over Python subprocess baseline) | NVIDIA DGX-A100 (256 CPU cores) | [sail-sg/envpool](https://github.com/sail-sg/envpool#readme) ([arXiv:2206.10558](https://arxiv.org/abs/2206.10558)) | `UPSTREAM` |
| MuJoCo 4.0.1 (Python vs MP vs `mujoco.rollout` vs C++ OpenMP) | 1-body & 12-body chains (48 tasks × 4k steps) | `1body`: py serial 968k/s, threads w=12 51k/s (0.05×), `proc_reuse` 5.43M/s, C++ OpenMP **10.75M/s (11.11×)**, `12body`: 104k → **566k–587k/s** | Intel i7-14650HX (WSL2, 6 physical cores / 12 threads), gcc 16.2.0 | [mujoco-omp-rollout v1.1.0](https://github.com/cccjj55/mujoco-omp-rollout) | `MEASURED` |

Two recent reruns are also recorded in the YAML. [MuJoCo cart–pole](https://github.com/cccjj55/sim-dt-pareto/blob/main/results/accuracy.csv) compares 201 aligned sample times. [The CUDA coverage probe](https://github.com/cccjj55/cuda-omp-roofline/blob/main/docs/probe96.csv) captures a false pass when a preceding kernel left correct values in the output buffer.

The cited training times depend on the task and accelerator. Several abstracts omit the exact GPU model. In the cart-pole CPU runs, increasing the batch from 8 to 64 environments changed the Python loop from 209k to 212k steps/s, while MJX throughput increased by 1.5× to 2.5×. The execution model matters when choosing a baseline.

## Simulation engines

| engine | model | best at | watch out |
| --- | --- | --- | --- |
| [MuJoCo](https://github.com/google-deepmind/mujoco) / [MJX](https://github.com/google-deepmind/mujoco/tree/main/mjx) | CPU / JAX-on-GPU | contact-rich manipulation, fast single-env iteration, MJX for batched training | MJX recompiles per shape change / not a drop-in for large scenes |
| [Isaac Sim](https://github.com/isaac-sim/IsaacSim) / [Isaac Lab](https://github.com/isaac-sim/IsaacLab) | PhysX 5 on GPU | photoreal sensors, thousands of envs, legged RL at scale | install weight, GPU memory, version churn |
| [Gazebo](https://github.com/gazebosim/gz-sim) (Harmonic/Ionic) | ODE/DART/Bullet | ROS integration, sensor plugins, reproducible CI worlds | throughput per env is low / not built for 10k envs |
| [Brax](https://github.com/google/brax) | JAX | differentiable / batched RL research | model authoring is MJCF/URDF-adjacent, ecosystem smaller |
| [Genesis](https://github.com/Genesis-Embodied-AI/Genesis) | custom | very fast claims, broad feature list | young project / treat performance claims as unverified until versioned |
| [PyBullet](https://github.com/bulletphysics/bullet3) | CPU | quick scripts, education, legacy benchmark suites | no long-term roadmap |
| [Drake](https://github.com/RobotLocomotion/drake) | CPU | contact mechanics, optimization-based control, verification | not a throughput play |

---

## Quadruped locomotion and navigation

**Training a gait**

| Resource | Implementation | Notes |
| --- | --- | --- |
| [legged_gym](https://github.com/leggedrobotics/legged_gym) | Isaac Gym training code for ANYmal, terrain curriculum | the paper behind the "4 minutes" claim / code matches |
| [IsaacLab](https://github.com/isaac-sim/IsaacLab) | successor stack, many legged tasks, manager-based configs | heavier, actively maintained |
| [MuJoCo Playground](https://github.com/google-deepmind/mujoco_playground) | MJX training for quadrupeds (Go1/Go2-class), `pip install playground` | smallest path from zero to a walking policy |
| [unitree_rl_gym](https://github.com/unitreerobotics/unitree_rl_gym) | Unitree Go2/A1/H1 environments, sim2sim scripts | pairs with `unitree_mujoco` for policy transfer checks |
| [walk-these-ways](https://github.com/Improbable-AI/walk-these-ways) | rapid locomotion adaptation, teacher-student | good reading for privileged training |

**Navigating terrain**

| Resource | Application |
| --- | --- |
| [elevation_mapping_cupy](https://github.com/leggedrobotics/elevation_mapping_cupy) | GPU elevation maps from depth, used in legged navigation stacks |
| [Nav2](https://github.com/ros-navigation/navigation2) | costmaps, planners, recovery behaviours — works for quadrupeds once a proper footprint and terrain layer exist |
| [grid_map](https://github.com/ANYbotics/grid_map) | 2.5D terrain representation, the usual glue between perception and planning |

**Research papers**

- Rudin et al. 2021 ([arXiv:2109.11978](https://arxiv.org/abs/2109.11978)) — the massively-parallel recipe and its curriculum.
- Lee et al., "Learning quadrupedal locomotion over challenging terrain" (Science Robotics 2020) — teacher-student, terrain perception.
- Hwangbo et al. 2019 (Science Robotics) — the sim-to-real pipeline that made legged RL credible: actuator model, latency, domain randomisation.
- Kumar et al., "RMA: Rapid Motor Adaptation" (RSS 2021) — adaptation without online system identification.

---

## Benchmark metadata

| Field | Record |
| --- | --- |
| Baseline | Implementation and configuration used as the denominator |
| Hardware | Processor or GPU model, device count and memory |
| Version | Package release or commit hash |
| Workload | Task, environment count, degrees of freedom, scene complexity and reset policy |
| Metric | Units, timing boundaries, accuracy target and stopping criterion |
| Variation | Sample count, warmup policy, median and spread |

## Quadruped simulation suites

The sim-to-real column lists the actuator, latency or domain randomization techniques documented for each suite.

| suite | engine | tasks | sim2real support | notes |
| --- | --- | --- | --- | --- |
| [legged_gym](https://github.com/leggedrobotics/legged_gym) | Isaac Gym | ANYmal / Cassie / A1 locomotion, terrain curriculum | actuator network + terrain curriculum from the paper | smallest readable codebase for the 4-minute result |
| [IsaacLab](https://github.com/isaac-sim/IsaacLab) | Isaac Sim (PhysX 5) | legged, manipulators, sensors, many envs | yes, plus sensor simulation | heavier install, actively maintained |
| [MuJoCo Playground](https://github.com/google-deepmind/mujoco_playground) | MJX | quadruped, humanoid, hands, arms | actuator + latency modelling in the task configs | `pip install playground`, lowest setup cost |
| [unitree_rl_gym](https://github.com/unitreerobotics/unitree_rl_gym) | Isaac Gym | Go2 / A1 / H1 | ships sim2sim scripts (Isaac to MuJoCo) | the sim2sim path is the useful part |
| [walk-these-ways](https://github.com/Improbable-AI/walk-these-ways) | Isaac Gym | rapid locomotion adaptation, teacher-student | privileged training + adaptation module | good reading for privileged learning |

## Control loop timing

At 1 kHz, a control cycle has 1 ms for sensor acquisition, data transfer, computation and command output. With 8N1 framing at 115,200 baud, 20 bytes take about 1.74 ms on the wire. Record tail latency and missed deadlines alongside the mean. Include the scheduling policy and kernel configuration when comparing jitter.

[Servo Frame Probe](https://github.com/cccjj55/servo-frame-probe) demonstrates the analysis using synthetic logs. The example does not measure a physical controller.

## Open measurements

The following workloads need independent runs with a reproducible log, command and hardware model.

| Category | Engine or solver | Requested experiment (`3P` or `MEASURED`) | Issue template |
| --- | --- | --- | --- |
| Physics rollout | **MuJoCo MJX (CUDA)** | `sim-dt-pareto` cart-pole & humanoid `--device cuda` env-steps/s on Ada / Blackwell / Hopper GPUs | [submit a number](https://github.com/cccjj55/sim-claims-ledger/issues/new?template=submit-a-number.yml) |
| Physics rollout | **Isaac Lab / PhysX 5** | Same cart-pole / Ant task with explicit `dt`, `substeps`, and reset cost separated | [submit a number](https://github.com/cccjj55/sim-claims-ledger/issues/new?template=submit-a-number.yml) |
| Physics rollout | **Genesis** | Multi-GPU & contact-rich manipulation FPS with exact scene / solver iterations | [submit a number](https://github.com/cccjj55/sim-claims-ledger/issues/new?template=submit-a-number.yml) |
| Sparse CAE | **FEM / Halo solvers** | `fem-diffusion-cuda --graded --precond` (`nx=400/800`) and `jacobi-halo-mpi` (`isend` vs `sendrecv`) across multi-node or AMD EPYC hosts | [submit a number](https://github.com/cccjj55/sim-claims-ledger/issues/new?template=submit-a-number.yml) |

## Contributing

Use the [submission form](https://github.com/cccjj55/sim-claims-ledger/issues/new?template=submit-a-number.yml) and follow the [evidence rules](docs/evidence-rules.md). Include the source, version, workload, hardware, baseline and measurement artifacts. A reproduction that disagrees with a published result is useful when both configurations are documented.

## License

The [MIT license](LICENSE) covers the text and tables. Each quoted measurement links to its original source.
