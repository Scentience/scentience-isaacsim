# Scentience Machine Olfaction for Robotics (MORobo)

[![Software DOI 10.5281/zenodo.25509092](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.25509092-087E87)](https://doi.org/10.5281/zenodo.25509092)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-306998)](SETUP.md#standalone-python)
[![Isaac Sim target](https://img.shields.io/badge/Isaac%20Sim%20target-6.3.0-76B900)](https://github.com/isaac-sim/IsaacSim/releases/tag/v6.3.0)
[![Isaac Lab source](https://img.shields.io/badge/Isaac%20Lab%20source-3.1.0-76B900)](https://github.com/isaac-sim/IsaacLab/releases/tag/v3.1.0)
[![Paper in Sensors](https://img.shields.io/badge/Sensors-Chasing%20Ghosts-984238)](https://doi.org/10.3390/s26092849)


![Scentience robot olfaction demonstration](media/scentience_robot.gif)

Chemical transport, instrument response, and navigation tools for robotic
olfaction. Build scent-based tasks for robotics with Scentience sensors, 
and popular third party sensors such as Sensirion, Sensortech SGX, PalmSens,
Si-Ware, Hamamatsu, and more.
Use MORobo to support conventional Isaac Sim & Isaac Lab workflows on top of
the Nvidia ecosystem,
or run everything on a laptop with a convenient CPU-only option.

Developed by Kordel Kade France and [Scentience, Inc.](https://scentience.ai)

[Cite MORobo](#citation) · [Related research](#built-on-the-shoulders-of-giants)


## Run on Isaac Lab

When the motion of the robot itself is of interest, attach the gas sensors
and an inertial measurement unit to a link of your desired robot. The adapter uses
**Isaac Sim PhysX** and Python 3.12.

[Install and verify](docs/ISAAC_COMPATIBILITY.md#live-checks) · [Mount a sensor](docs/ISAAC_INTEGRATION.md#attach-to-a-robot) · [Train a policy](docs/TRAINING.md)

Build your simulations on top of either **Isaac Lab 3.1.0 with Isaac Sim 6.3.0**
or on **Isaac Lab 3.0.0 with Isaac Sim 6.2.0**.
Import your own robot or leverage Isaac Sim native robot platforms such as the cuboid,
Go2, H1, Crazyflie and more. Base reinforcement learning and odometry
algorithms are built in.

To run:

```bash
isaaclab -p /repo/scripts/validate_install.py --headless
isaaclab -p /repo/scripts/verify_in_isaac.py --headless --robot cuboid --out /repo/runs/cuboid
```

*Note from prior release*
Lab 3.1 removed the `./isaaclab.sh` wrapper. The `isaaclab` command works in
both releases.


## Run on CPU

![A robot searches among obstacles. Three synchronized maps show the simulated gas plume, inferred wind and concentration, and estimated source probability.](media/robot_navigation.gif)

*CPU simulation of a search for a gas source. The visualization, wind model,
and source probability map draw on [Jin et al. (2026)](https://arxiv.org/abs/2611.25067).*

For the first experiment **Python 3.10+ and NumPy** suffice.
NumPy is the only required dependency.
It requires neither a GPU nor an installation of Isaac Sim. On macOS or Linux, begin
in the repository root. See [setup](SETUP.md) for Windows.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python examples/01_minimal.py
```

The [example](examples/01_minimal.py) places a probe 5 m downwind of an
ethanol source. In the reference run the concentration at ten seconds was zero. It
would be a little rash to conclude from this that the plume had missed
the probe. Let us make the same observation at intervals of 50 ms.

```python
from scentience_olfaction import OlfactionWorld

world = OlfactionWorld.simple(seed=0)
probe = (5.0, 0.0, 1.0)
ppm, red = [], []
for _ in range(200):
    world.step(0.05)
    ppm.append(world.truth(probe)["ethanol"])
    red.append(world.read(probe)["chem_left_red"])

print("Peak and final ethanol (ppm)", max(ppm), ppm[-1])
print("Left sensor resistance ratio range", min(red), max(red))
```

The [example run](docs/ISAAC_COMPATIBILITY.md#exposure-and-response-on-cpu)
shows a positive concentration in **74 of the 200 samples** and a peak of
**11.37 ppm**. This is the concentration in the air, given by `truth()`.
The resistance ratio reported by `read()` depends also on the previous
exposure of the instrument.

We may now let the sensor probe move. The following experiment compares two
[cast-and-surge strategies](examples/04_gym_baseline.py) on the same five
seeds. The simulator can measure the distance to the source at every step,
but the robot must decide how to proceed from its observations.

```bash
python -m pip install -e ".[envs]"
python examples/04_gym_baseline.py
```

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


## Design an experiment

| Research question | Start here |
| --- | --- |
| How do wind and obstacles change exposure? | [Walls and wind](examples/02_walls_and_wind.py) · [Filament transport](docs/TRANSPORT.md) |
| Can two sensors resolve which side the plume is on? | [Stereo sensing](examples/05_stereo_olfaction.py) · [Scentience models](docs/SCENTIENCE_MODELS.md) |
| How does the instrument affect the signal? | [Sensirion and PalmSens profiles](docs/SENSOR_PROFILES.md) · [Configure a world](docs/CONFIGURATION.md) |
| Which search strategy finds the source? | [Seeded benchmark](scripts/benchmark.py) · [Evaluation protocol](docs/RESEARCH_WORKFLOW.md) |
| Can odor encounters help estimate motion? | [Olfactory inertial odometry](examples/03_olfactory_inertial_odometry.py) · [IMU integration](docs/ISAAC_INTEGRATION.md#native-isaac-sim-6-imu-and-oio) |
| How can I compare simulations with device data? | [Offline example](examples/07_scentience_sdk.py) · [Scentience SDK](docs/SDK_INTEGRATION.md) |


## Built on the shoulders of giants

The Scentience MORobo foundation builds on top of other notable research projects:

**Olfactory navigation**: MORobo draws on two studies of how a robot can use odor and motion to find its way to a source.

- K. K. France, O. Daescu, L. Khan, and R. Peddi (2026). [Chasing Ghosts: A Simulation-to-Real Olfactory Navigation Stack with Optional Vision Augmentation](https://doi.org/10.3390/s26092849). *Sensors*, **26**(9), 2849.
- K. K. France and O. Daescu (2025). [Olfactory Inertial Odometry: Methodology for Effective Robot Navigation by Scent](https://doi.org/10.1109/UR65550.2025.11078037). *Proceedings of the 22nd International Conference on Ubiquitous Robots (UR)*, College Station, TX, USA, pp. 51–58.

**Wind estimation and source localization**: The wind models, source probability maps, and CPU-based visualizations draw on the work of Jin and colleagues.

- W. Jin, T. Wiedemann, H. Fan, A. Lilienthal, and A. Martinoli (2026). [Mapping the Wind to Find the Source: Online Physics-Informed Gas Source Localization with Mobile Robots](https://arxiv.org/abs/2611.25067). *arXiv* preprint, 2611.25067.

**Gas dispersion**: MORobo implements the filament model of Farrell and colleagues. We used GADEN to check the behavior of the simulation.

- J. A. Farrell, J. Murlis, X. Long, W. Li, and R. T. Cardé (2002). [Filament-Based Atmospheric Dispersion Model to Achieve Short Time-Scale Structure of Odor Plumes](https://doi.org/10.1023/A:1016283702837). *Environmental Fluid Mechanics*, **2**, 143–169.
- J. Monroy, V. Hernandez-Bennetts, H. Fan, A. Lilienthal, and J. González-Jiménez (2017). [GADEN: A 3D Gas Dispersion Simulator for Mobile Robot Olfaction in Realistic Environments](https://doi.org/10.3390/s17071479). *Sensors*, **17**(7), 1479.

____

## Citation

If you use MORobo, please cite the version used in your experiment.
For the methods you use, please also cite the [original studies](#built-on-the-shoulders-of-giants).

Kordel Kade France and Scentience, Inc. (2026).
*Scentience Machine Olfaction for Robotics (MORobo) Toolkit* (version 2.5.1) [Computer software].
Zenodo. [https://doi.org/10.5281/zenodo.25509092](https://doi.org/10.5281/zenodo.25509092)

[Machine-readable citation](CITATION.cff) · [Additional method citations](NOTICE)


## License and contributions

The [software license](LICENSE) and [sensor model agreement](scentience_olfaction/sensors/LICENSE_MODEL)
have distinct terms. The sensor model and its derivatives are limited to
non-commercial research.

[Setup](SETUP.md) · [Validation](docs/VALIDATION.md) · [Provenance](docs/LICENSES_AND_PROVENANCE.md) · [Notice](NOTICE) · [Acknowledgements](ACKNOWLEDGEMENTS) · [Contributing](CONTRIBUTING.md)
