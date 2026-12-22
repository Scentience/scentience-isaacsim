# MORobo installation and validation

The choice of installation depends on the experiment. If we prescribe the
motion of a probe, we can study its exposure and response on a laptop. If
we wish the motion of a particular robot link to determine the position of
the probe, we must also provide for the dynamics of that robot.

The distribution is `scentience-olfaction`. The two Python imports are
`scentience_olfaction` for the core and `scentience_isaaclab` for the adapter.

## Standalone Python

Begin in the repository root with Python 3.10 or later on Linux, macOS or
Windows. NumPy suffices for the [first experiment](README.md#run-on-cpu).
The installation below includes Matplotlib for the figures and Gymnasium
for the search experiments.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[viz,envs]"
python examples/01_minimal.py
```

On Windows activate the environment with `.venv\Scripts\Activate.ps1`.
The remaining extras are independent choices.

| Extra | Purpose |
| --- | --- |
| `gpu`, `torch` | Warp transport and a batched sensor model, respectively |
| `train`, `yaml` | Stable-Baselines3 training and the optional species file parser |
| `test`, `dev` | CPU checks without Torch or Warp, or the complete development environment |
| `bridge` | Exchange of readings with the [Scentience SDK](docs/SDK_INTEGRATION.md) |

For an offline trial of the bridge, install with
`python -m pip install -e ".[bridge]"` and run
`python examples/07_scentience_sdk.py --ovl`. This uses
`scentience>=2.2.2,<3` and requires no radio, API key or model download.

## Isaac Sim and Isaac Lab

In this case begin with the [Isaac installation](docs/ISAAC_COMPATIBILITY.md#live-checks).
The pairs tested were Lab 3.1.0 with Sim 6.3.0 and Lab 3.0.0 with Sim 6.2.0.
Install MORobo in Lab’s Python 3.12 environment, retaining the versions of
Torch, Warp, NumPy, CUDA and Kit selected by Lab.

The [integration guide](docs/ISAAC_INTEGRATION.md) describes the scene.
To use the optional Kit extension, add `isaac_extension` to the Extension
Manager search paths after installing the core. The extension is
`scentience.isaac.olfaction`. It can also load in Lab’s Kit applications
since it has no dependency on `isaacsim.core.api`.

## Verify changes

```bash
python -m pip install -e ".[dev]"
python -m ruff check .
python -m pytest -m "not isaac and not slow"
python -m pytest -m slow
python -m build
```

The long plume-statistics tests are CPU workloads and may take several minutes.
Warp can execute parity tests on CPU when a CUDA GPU is unavailable. Actual
Isaac rendering and robotics simulation still require a supported Isaac host.

## Troubleshooting

| Symptom | Check |
|---|---|
| Missing `gymnasium`, `matplotlib`, or `stable_baselines3` | Install the matching `envs`, `viz`, or `train` extra using the same Python interpreter. |
| `omni`/Kit import errors | Start the Isaac application before importing simulator modules; a plain Python process cannot replace Kit. |
| `./isaaclab.sh: No such file or directory` | Lab 3.1 removed the wrapper. Activate Lab's environment and use `isaaclab -p script.py`, which also works in Lab 3.0. |
| `OlfactorySensor currently supports Isaac Lab PhysX only` | Select Isaac Sim PhysX in the simulation config, `physics=PhysxCfg()`. Lab's own tasks default to Newton presets. |
| `call nose.set_env_origins(scene.env_origins) before batched sampling` | A bare `InteractiveScene` with several environments needs this call before its first capture. A manager-based or direct environment's scene binds itself. |
| No odor at a probe | Warm up transport, verify downwind position and sensor height, and inspect `world.truth()` plus `plot_plume.py`. |
| CO₂ changes slowly or repeats | SCD30 has 20 s diffusion time constant; SCD4x has 60 s. Output is sample-and-hold, independently of your control rate. |
| CO₂ has a doubled ambient offset | A plume with `background_ppm.carbon_dioxide` requires absolute concentration mode; world/Isaac defaults select it automatically. |
| Policy sees weak stereo cues | Compare baseline spacing, wind speed, sampling period and sensor lag; a hardware-size baseline may yield sub-tick arrival differences. |
| Warp rejects an option | Use `transport_backend="numpy"` for the documented full reference model; unsupported physics is rejected instead of ignored. |
| Cache directory is not writable | Set `MPLCONFIGDIR` and `WARP_CACHE_PATH` to writable directories before running. |
| A run directory already exists | Choose a new `--out` directory; experiment commands avoid replacing previous results. |
