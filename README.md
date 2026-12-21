# Scentience Olfaction for NVIDIA Isaac Sim and Isaac Lab

[![Paper](https://img.shields.io/badge/arXiv-2602.19577-b31b1b)](https://arxiv.org/abs/2602.19577)
[![Isaac Sim target](https://img.shields.io/badge/Isaac%20Sim%20target-6.3.0-76B900)](https://github.com/isaac-sim/IsaacSim/releases/tag/v6.3.0)
[![Isaac Lab source](https://img.shields.io/badge/Isaac%20Lab%20source-3.1.0-76B900)](https://github.com/isaac-sim/IsaacLab/releases/tag/v3.1.0)

![Scentience robot olfaction demonstration](media/scentience_robot.gif)

Chemical transport, instrument response, and navigation tools for robotic
olfaction. Build scent-based tasks for robotics with Scentience sensors, 
and popular third party sensors such as Sensirion, Sensortech SGX, PalmSens,
Si-Ware, Hamamatsu, and more.
To make this repository as accessible as possible, it contains a NumPy core 
that runs on a laptop; optional Torch and Warp backends support
conventional Isaac Sim and Isaac Lab workflows.

Developed by Kordel France and Scentience, Inc. The Scentience models build on
the research listed in [CITATION.cff](CITATION.cff).

## Standalone Python quick start

Run from the Scentience checkout with Python 3.10 or newer. The CPU checks
below used Python 3.12.13 on macOS arm64.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python examples/01_minimal.py
```

The example prints one final reading. A passing plume can leave the probe in
clean air by then. Sample throughout the run to see both the changing ethanol
concentration and the slower virtual sensor response.

```python
from scentience_olfaction import OlfactionWorld

world = OlfactionWorld.simple(seed=0)
probe = (5.0, 0.0, 1.0)
ppm, red = [], []
for _ in range(200):
    world.step(0.05)
    ppm.append(world.truth(probe)["ethanol"])
    red.append(world.read(probe)["chem_left_red"])  # one device update per read
print("Peak and final ethanol (ppm)", max(ppm), ppm[-1])
print("Left RED resistance ratio range", min(red), max(red))
```

NumPy is the only required dependency. Optional extras are `viz`, `envs`,
`gpu`, `torch`, `train`, `bridge`, and `dev`. See [setup](SETUP.md) for installation,
validation, and common problems.

## Isaac Lab 3 adapter

The adapter runs on **Isaac Lab 3.1.0 with Isaac Sim 6.3.0** and on **Isaac Lab
3.0.0 with Isaac Sim 6.2.0**, in both cases with Isaac Sim PhysX. On December
21, 2026, both pairs passed the live checks on a DGX Spark: the install check,
the cuboid, Go2, H1 and Crazyflie mounts with a standard Imu, manager-based and
direct environments, a short RSL-RL training run, the native Sim IMU converter
and the Kit extension. Lab 3.1 deprecates running on Isaac Sim's PhysX and
announces its removal for Lab 3.2. This adapter still requires it.

See the [compatibility record](docs/ISAAC_COMPATIBILITY.md) for the measurements,
test environments and setup. After installing this checkout in Lab's active
Python 3.12 environment, run from the Lab checkout, replacing `/repo` with the
absolute Scentience path.

```bash
isaaclab -p /repo/scripts/validate_install.py --headless
isaaclab -p /repo/scripts/verify_in_isaac.py --headless --robot cuboid --out /repo/runs/cuboid
```

Lab 3.1 removed the `./isaaclab.sh` wrapper; the `isaaclab` command works in
both releases. Inspect both probes in `runs/cuboid.npz` and the channel ranges
in `runs/cuboid.json`. Every environment's built-in mount must see gas at a
probe. For a `--body-path` mount, zero concentration at both probes counts as
binding only. These fixtures hold the robot's root in place. They cannot
establish locomotion or flight control, physical sensor calibration or
sim-to-real performance.

## Capabilities

| Area | Included | Scope |
|---|---|---|
| Transport | Filaments, multiple species/sources, temporal releases, molar source rates, turbulence, background concentrations, loss diagnostics | NumPy reference; Warp implements a checked subset. See [transport](docs/TRANSPORT.md). |
| Scentience | Stereo MiCS-6814 RED/NH₃/OX channels, CO₂, two EC channels; response lag, environment coupling, noise, drift, ADC readout | Shared tunable calibration with [NumPy/Torch fidelity notes](docs/SCENTIENCE_MODELS.md). |
| Sensirion | SCD30, SCD40, SCD41; model-specific sampling, diffusion lag, accuracy envelope and quantization | Optional [manufacturer profiles](docs/SENSOR_PROFILES.md); firmware is not emulated. |
| PalmSens | EmStat Pico current readout, 2/3 electrodes, one/two independent cells | Fixed-bias cell calibration required; no EIS or voltammetry solver. |
| Robot integration | Rigid-link mounting, full 3D offsets, stereo sampling, environment origins and selected resets | [Isaac Lab adapter](docs/ISAAC_INTEGRATION.md); independent of robot articulation/control. |
| Odometry | Olfactory inertial odometry reference plus frame-aware IMU adapters | Timestamp, gravity and frame conventions are explicit. |
| Learning | Gymnasium environment, history wrapper, PPO/SAC/TD3 commands, sensor-only baselines | [Training guide](docs/TRAINING.md); Isaac runner registration for existing robot tasks. |
| Evaluation | Plume slices, sensor traces, path length, success/SPL, declaration metrics, seeded logs and config fingerprints | [Research workflow](docs/RESEARCH_WORKFLOW.md). |

## Configure sensors and scenes

```python
from scentience_olfaction.config import load_world

world = load_world("configs/scd41.json")
world.step(0.1)
reading = world.read((2.0, 0.0, 1.0))
```

Change `device_profile` to `scd30`, `scd40`, or `scd41`. Use
[emstat_dual.json](configs/emstat_dual.json) for independently calibrated EC
cells; remove a channel for a single sensor and choose `electrode_count` per
cell. Its example sensitivities are explicitly illustrative.

For Scentience, `device_config` accepts the shared `DeviceConfig` fields,
including six individual MOX calibrations and CO₂/EC settings. Unknown JSON
keys fail with an error. Python dataclasses support custom airflow and geometry
without forcing a file format on advanced users. See
[configuration](docs/CONFIGURATION.md).

## Scentience SDK integration

The optional [Scentience Python SDK](https://pypi.org/project/scentience/) connects
hardware readings to the NumPy workflow. Install `pip install -e ".[bridge]"`
and run `python examples/07_scentience_sdk.py --ovl` for an offline example.

```python
from scentience_olfaction import OlfactionWorld
from scentience_olfaction.bridge import readings_to_numpy

world = OlfactionWorld.simple(seed=0)
world.step(0.05)
frame = world.read_ble((2.0, 0.0, 1.0))
array = readings_to_numpy(frame)  # [1, 14], explicit SDK compound order
```

The same array converter accepts `ScentienceDevice.sample_ble()` and exported
JSON logs. Optional OVL conversion delegates to the SDK's own mapping. See
[SDK integration](docs/SDK_INTEGRATION.md) for calibration limits, hardware
examples, and the Rust, Conan/C++ and NPM SDK links.

## Run a research workflow

```bash
python -m pip install -e ".[viz,train]"
python scripts/plot_plume.py --out runs/plume
python scripts/plot_verification.py --outdir runs/response
python scripts/benchmark.py --config configs/navigation.json --episodes 5 --record --out runs/benchmark
python scripts/train_sb3.py --config configs/navigation.json --algorithm ppo --out runs/ppo
python scripts/train_sb3.py --evaluate runs/ppo --seed 100 --episodes 10
```

Training saves its environment configuration, observation normalization,
checkpoint, seed, and software versions. Evaluate on held-out seeds and
conditions. The benchmark compares random, cast-and-surge, and stereo
cast-and-surge policies using device observations.

![Simulated plume and instrument response](media/plume_response.png)

The figure is generated by `plot_plume.py`; its configuration and versions are
stored in [the run record](media/plume_response.json).

Examples also cover [walls and wind](examples/02_walls_and_wind.py),
[olfactory inertial odometry](examples/03_olfactory_inertial_odometry.py),
[stereo sensing](examples/05_stereo_olfaction.py), and
[manufacturer sensors](examples/06_configurable_sensors.py).

## Scientific validation

The [validation record](docs/VALIDATION.md) lists earlier local test, packaging,
training and visualization results, along with the remaining hardware checks.

```bash
python -m pip install -e ".[dev]"
python -m ruff check .
python -m pytest -m "not isaac and not slow"
```

Run `python -m pytest -m slow` for the longer statistical checks. Tests cover
conservation/loss, source schedules, stochastic replay, sensor dynamics,
backend parity, partial resets, and learning interfaces. The plume statistics
gate is a regression check for a specified benchmark, not a general validation
of turbulent flows. Sensor bandwidth and event retention depend on calibration,
plume parameters, sampling, and detection thresholds.

For integration design and a proposed NVIDIA showcase/contribution scope, see
[ecosystem assessment](docs/ECOSYSTEM.md). No NVIDIA endorsement is implied.

## License and contributions

The existing [LICENSE](LICENSE), [sensor research model terms](scentience_olfaction/sensors/LICENSE_MODEL),
[NOTICE](NOTICE), and [ACKNOWLEDGEMENTS](ACKNOWLEDGEMENTS) govern this repository.
The sensor terms restrict use to research. This repository is **not licensed
uniformly under Apache-2.0**. Its selected optional software dependencies use
permissive licenses; Isaac runtime components and assets retain their own terms.
See [dependency and provenance notes](docs/LICENSES_AND_PROVENANCE.md).

Contributions should include calibration provenance, a focused functional test,
and the runtime versions used for validation. See [CONTRIBUTING.md](CONTRIBUTING.md).
