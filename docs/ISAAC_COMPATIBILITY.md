# Isaac compatibility and validation evidence

We can assign a probe its position in advance, or we can require the
simulator to obtain it from the pose of a link. In the former case even a
perfect result would tell us very little about the mounting of the probe.
The Windows and Mac checks below used prescribed positions. The December 21
experiments on a DGX Spark used live Kit scenes with the robot roots fixed.

The mounting and reset checks passed on both Isaac Sim PhysX installations.
Each Lab release specifies its corresponding Sim version.

- [Isaac Lab 3.1.0](https://github.com/isaac-sim/IsaacLab/releases/tag/v3.1.0) with [Isaac Sim 6.3.0](https://github.com/isaac-sim/IsaacSim/releases/tag/v6.3.0)
- [Isaac Lab 3.0.0](https://github.com/isaac-sim/IsaacLab/releases/tag/v3.0.0) with [Isaac Sim 6.2.0](https://github.com/isaac-sim/IsaacSim/releases/tag/v6.2.0)

[Repeat the live checks](#live-checks) · [Inspect the CPU measurements](#exposure-and-response-on-cpu) · [Limits](#limits-and-earlier-evidence)

## December 21, 2026 · DGX Spark live checks

| Component | Observed environment |
|---|---|
| Scentience | This working tree without git metadata. Editable 0.1.0, installed with `--no-deps` in each Lab environment. |
| Computer | DGX Spark, DGX OS 7.5.0 on Ubuntu 24.04.4, kernel 6.17.0-1018-nvidia, aarch64, 20 cores, 121.7 GiB unified memory. Another GPU service held about 95 GiB, which left 11 to 18 GiB. |
| GPU | NVIDIA GB10, driver 580.142, CUDA 13.0. The [Lab 3.1.0 guide](https://isaac-sim.github.io/IsaacLab/v3.1.0/source/isaaclab/installation.html) lists driver 580.159 for Linux aarch64. |
| Lab 3.1.0 stack | Official [v3.1.0](https://github.com/isaac-sim/IsaacLab/tree/ea68a5be7af4e4bc6d8f9d8d24f51c2a189af278) through `uv sync --locked --python 3.12 --extra isaacsim`: Sim 6.3.0.0, Kit 110.4.2, core 52.2.1, `isaaclab_isaacsim` 15.2.1, assets 3.0.3, Torch 2.11.0+cu130, Warp 1.20.1, CPython 3.12.13. |
| Lab 3.0.0 stack | Official v3.0.0 at `e3f7d9ff1f5d7f8280de3ece9000b7117f66bcf4` through the same command: Sim 6.2.0.0, Kit 110.4.0, core 28.0.0, `isaaclab_physx` 8.0.0, assets 2.0.1, Torch 2.11.0+cu130, Warp 1.17.0, CPython 3.12.13. |

Every check ran headless on both stacks, one Kit process at a time, and gave
the same numbers on each. Peaks are simulated ethanol at the left and right
probe unless a row names another gas.

| Check | Result on both stacks |
|---|---|
| `validate_install.py` and `check_isaaclab_binding.py` | Passed: versions, config round trip, CUDA visible to Torch and Warp. |
| Cuboid, Go2 `base`, H1 `torso_link`, Crazyflie `body` | Passed with a standard Imu on the same mount: three environments, 360 steps, peaks 74.64 and 75.32 ppm. Scene-index and Warp-mask resets cleared only environment 0. The cuboid also passed with 1024 environments. |
| `--body-path` mounts | Passed: a child frame of the cuboid read the same peaks, and the H1 ankle, away from the plume, reported binding only. |
| Other backends on the cuboid | Passed with `--device cpu`, with Warp transport and the NumPy device, and with NumPy transport and either device (79.25 and 84.64 ppm). The SCD41 profile ran for 12 s on a carbon dioxide plume (91.70 and 94.62 ppm, or 511.70 and 514.62 ppm over a 420 ppm background) and its `co2_ppm` output rose from 420 to at most 435 ppm. |
| Manager-based and direct environments | Passed with nine time-out resets in three environments, both with the nose sharing the scene's origins and with an explicit `set_env_origins`. Observations were `(3, 97)` with history and `(3, 20)`. The manager-based environment also passed with a 30 ms capture period and with Lab's lazy sensor updates. |
| Terrain curriculum | Passed: the curriculum moved environments to other tiles at every reset and the nose kept reading 49 to 89 ppm. With an explicitly copied origin, a moved environment read zero. |
| Mount pose | Passed: on a falling, tumbling cuboid the nose's pose matched Lab's frame composition within 1e-6 m at every step. On a Go2 calf it followed a root-pose and joint write before the next physics step, after a sensor update and after a reset. |
| Native Sim IMU | Passed: `read_sim_imu_frame` converted frames of a falling and a held body with `read_gravity` on and off. |
| Kit extension | Passed: it loaded in Lab's app and in the Isaac Sim application, Kit's test mode ran both tests, and the Scentience SDK still imported afterwards. The extension registry was disabled. |
| Expected failures | Passed: a Newton configuration stopped with `OlfactorySensor currently supports Isaac Lab PhysX only`, and one-change variants of the smoke script stopped at its no-gas, fixed-base and unbound-origins checks. |
| Training | Passed: `isaaclab train` ran ten RSL-RL PPO iterations on 16 cartpoles carrying a nose and an Imu, with 101 policy inputs, and `isaaclab play` loaded the checkpoint and ran until a timeout, also with one environment. The same worked in a project made by `isaaclab --new`. |

Logs, JSON and NPZ files are under the git-ignored
`runs/validation-20261221/final/`, with one folder per stack and the scratch
environment, terrain and cartpole tasks in `scripts/`. Those tasks are test
fixtures, not part of this repository. The unit and source tests also passed:
see [the commands below](#reproduce-the-cpu-and-source-checks).

## December 14, 2026 · Windows CUDA and Lab source checks

| Component | Observed environment |
|---|---|
| Scentience | `feature/plume-model-updates`, `c97f2a14b1473842678b6b57451faac665bb4f3e` plus the local fixture and test changes below. Editable 0.1.0. |
| Computer | Surface Book 3, Windows 10 Pro 10.0.19045 x86-64, Core i7-1065G7, 31.6 GiB usable RAM, 14.8 GiB free at inspection. No DGX Spark attached. |
| GPU | GeForce GTX 1650 Max-Q, 4096 MiB, compute capability 7.5, driver 538.92. `nvidia-smi` reports CUDA 12.2 driver support. No `nvcc` on PATH. |
| Isolated Python | CPython 3.12.10, uv 0.13.15, NumPy 2.5.1, PyTorch 2.11.0+cu126, Warp 1.17.0 (toolkit 12.9), pytest 9.1.1, Ruff 0.17.7. Torch and Warp executed on `cuda:0`. |
| Lab | Official [v3.0.0](https://github.com/isaac-sim/IsaacLab/tree/e3f7d9ff1f5d7f8280de3ece9000b7117f66bcf4) at `e3f7d9ff1f5d7f8280de3ece9000b7117f66bcf4`. Editable core 28.0.0, PhysX 8.0.0 and assets 2.0.1. |
| Sim and physics | Sim 6.2.0.0 absent. A separate installation reported `6.0.1-rc.7+release.42383.32955d8d.gl`, Python 3.12.13 and no importable Lab. It was left intact. Lab selected Kit for `PhysxCfg`. No physics backend executed. |

The local Sim 6.0 compatibility checker previously flagged this non-RTX
GPU as unsupported. [Sim requirements](https://docs.isaacsim.omniverse.nvidia.com/latest/installation/requirements.html)
list Windows 11 and a 16 GB RTX GPU for Windows. [Lab's CUDA 13 environment](https://isaac-sim.github.io/IsaacLab/v3.0.0/source/isaaclab/installation.html)
requires a Windows driver of at least 580.88. The CUDA 12 wheels below were
used only for isolated diagnostics. No system driver or CUDA changes were made.

### Fixture results

| Fixture | Released Lab configuration | Live result |
|---|---|---|
| Cuboid | Passed, including the launcher's requirement for Kit | Both headless commands exited 1 at the missing-Sim check. No Kit, views, sensor or IMU captures, scene resets, shutdown check or live JSON/NPZ. |
| Go2 | Passed, rigid body `/go2_description/base` in the referenced base layer | Deferred until cuboid passes. |
| H1 | Passed, rigid body `/h1/torso_link` | Deferred until cuboid passes. |
| Crazyflie | Passed, rigid body `/crazyflie/body`, zero initial motor speeds | Deferred until cuboid passes. |

All three robot fixtures originally raised `AttributeError` before loading
assets. Their Lab 3.0 spawners use a list of articulation fragments. The
smoke then set [`spawn.fix_root_link`](https://github.com/isaac-sim/IsaacLab/blob/v3.0.0/source/isaaclab/isaaclab/sim/spawners/from_files/from_files_cfg.py)
on each copied robot configuration (the December 21 run replaced this for the
Crazyflie, whose root is not rigid). All three top-level NVIDIA USDs returned
HTTP 200. OpenUSD 26.11 found `PhysicsRigidBodyAPI` on the named prim in each
asset's layers. Full dependency resolution, stage composition and live body
views were untested on this host; the December 21 run covers them.

### Fixed probes on CUDA

The [one-second regression](../tests/test_isaaclab_source.py) used the same
seed, geometry, wind and sampling as the earlier Mac test. The table shows
maxima over three environments. The RED metric is the absolute difference
between each exposed reading and a separate same-seed zero-input reading.

| First second | CPU left | CPU right | CUDA left | CUDA right |
|---|---:|---:|---:|---:|
| Peak simulated ethanol (ppm) | 73.8640 | 66.9072 | 73.8641 | 66.9072 |
| Maximum absolute RED ratio change (dimensionless) | 0.2971 | 0.2984 | 0.2979 | 0.3007 |

An extended offline run stepped Warp 360 times at 120 Hz and evaluated
Torch every six ticks. Local probe coordinates in meters were
`(0.34, 0.02732, 1.07)` and `(0.34, -0.00732, 1.05)`, 4 cm apart.
The source was at `(0, 0, 1)` with mean wind `(1, 0, 0)` m/s. Only
rows marked `captured` count. The file pads unsampled ticks with zeros.

| Environment | Captures | Peak ethanol L / R (ppm) | Raw RED L range | Raw RED R range | Max absolute RED change L / R |
|---|---:|---:|---:|---:|---:|
| 0 | 59 | 65.6903 / 73.2280 | 0.6676–0.9988 | 0.6667–0.9988 | 0.2990 / 0.3038 |
| 1 | 60 | 75.1875 / 75.9885 | 0.2888–0.9988 | 0.2816–0.9973 | 0.6413 / 0.6534 |
| 2 | 60 | 73.8641 / 68.4447 | 0.2777–1.0003 | 0.2781–1.0033 | 0.6512 / 0.6529 |

All 11 channels were finite. Both probes first saw ethanol at tick 12 in
environment 0 and tick 18 in environments 1 and 2. RED diverged from the
control at ticks 24, 30 and 24 respectively. Environment 0's models reset
after tick 121 by index and tick 241 by converting a Warp mask to indices.
Its clocks and concentrations cleared, sampling resumed at ticks 127 and
247, and both probes responded again. The other rows matched a separate
unreset replay exactly through tick 360. These checks used nominal positions
and backend clocks. Lab validity flags, origins, repeated lazy reads and
scene-level index and mask resets were left to the live check, which ran on
December 21.

Separately, Lab 3.0's timestamp, outdated-flag and reset kernels ran on
CUDA. After consuming the initial flags at time zero, 360 ticks produced
59/60/60 due updates at 50 ms and 360 per row at zero period. Updating the
last-capture timestamps twice preserved the results. Both reset masks cleared only
row 0. These counts describe the standalone kernels, independent of Kit's
initialization order.

### Local evidence

Paths below are relative to the git-ignored `runs/validation-20261214/`.
The logs include commands and diagnostics. The focused counts overlap the
regression suite.

| Check | Result and files |
|---|---|
| Machine and installation | `system.log`, `local-isaac.log`, `previous-checker.log`, `asset-source.log`. A separate Lab 2.3.2 environment was also left intact. |
| Python environments | `venv-retry.log`, `install-direct.log`, `lab-packages.log`, `lab-contrib.log`, `ovstage.log`. The final `pip check` passed. `source-installed.log` records actual import paths. |
| Standalone NumPy | Passed with 11 channels, 74 positive samples, 11.3688 ppm peak and zero final ethanol. See `numpy-retry.log`. |
| GPU execution | Torch sum 523776 and a compiled Warp plume step with two live filaments on CUDA. See `cuda.log`. |
| Source and adapter | 5/5 static checks. 34 adapter contracts, including explicit test doubles, and six tests with real Lab source passed. See `source-installed.log`, `robot-before.log` and `source-final.log`. The latter reports a Warp deprecation warning for `warp.config.quiet`. |
| Full local suite | **374 passed, 0 failed, 0 skipped** in 277.85 s. Includes all 14 previously skipped CUDA transport cases, the CUDA probe regression, and the slow tests. Three Gymnasium warnings concerned action normalization and unbounded observation limits. See `pytest-final.log` and `results-final.xml`. Ruff and `git diff --check` passed. |
| Fixed-probe data | `fixed_probe_cuda.json`, `fixed_probe_cuda.npz`, `probe-histories.png`. `fixed-probe.log` and `inspect-cuda.log` record creation and independent inspection, including all channel ranges. |
| Clock kernels and USD layers | `clock-kernels.log`, `clock_kernels.npz`, `robot-headers.log`, `usd-check/mounts.log` with layer hashes. |
| Blocked live attempts | `launch-install.log`, `launch-cuboid.log` and `launcher-final.log` use `isaaclab.bat -p` in the release checkout. Both parsers passed `--help`. Both launch attempts exited 1, including the retry with explicit `--device cuda:0` for the cuboid. No `runs/cuboid.*` was generated. |
| Upstream checks | `upstream/` holds the separate checkout and logs. The two-entry draft applied and reversed on Isaac Lab `main` at `fb8f365dae881a2bbc3c8e147f983f169f395385`. All 24 applicable hooks passed, the two new links returned HTTP 200, and the clean Sphinx build succeeded. See `commands.txt`, `hooks-all.log`, `lychee-upstream.log` and `sphinx-clean.log` there. The docs environment's newer Warp warned about missing CUDA 13 support. |

### Reproduce the Windows diagnostics

Use PowerShell from the Scentience checkout with 64-bit Python 3.12, Git
and a fresh directory. These commands install the tested source packages
and CUDA 12.6 Torch wheel in a dedicated environment. Keep them separate
from [the full Sim installation](#live-checks).

```powershell
$base = (New-Item -ItemType Directory runs/diagnostic).FullName
$lab = Join-Path $base lab3
git -c core.longpaths=true clone --depth 1 --branch v3.0.0 https://github.com/isaac-sim/IsaacLab.git $lab
py -3.12 -m venv "$base\venv"
$py = "$base\venv\Scripts\python.exe"
& $py -m pip install uv==0.13.15
$uv = "$base\venv\Scripts\uv.exe"
& $uv pip install --python $py -e '.[test]' 'numpy==2.5.1' 'warp-lang==1.17.0' `
  'torch @ https://download.pytorch.org/whl/cu126/torch-2.11.0%2Bcu126-cp312-cp312-win_amd64.whl' `
  'gymnasium==1.3.0' 'pytest==9.1.1' 'stable-baselines3==2.9.0' 'scentience==2.2.2' `
  'lazy-loader==0.5' 'toml==0.10.2' 'prettytable==3.18.0' 'pyyaml==6.0.3' `
  'psutil==5.9.8' 'tqdm==4.70.0' 'trimesh==4.11.1' 'rich==14.3.4' 'ovstage==0.2.1.385922'
& $uv pip install --python $py --no-deps -e "$lab\source\isaaclab" `
  -e "$lab\source\isaaclab_physx" -e "$lab\source\isaaclab_ov" -e "$lab\source\isaaclab_newton" `
  -e "$lab\source\isaaclab_assets" -e "$lab\source\isaaclab_contrib"
$env:WARP_CACHE_PATH = "$base\warp-cache"
$env:MPLCONFIGDIR = "$base\mpl"
$env:MPLBACKEND = "Agg"
& $py -m pip check
& $py scripts/check_isaaclab_contract.py "$lab\source\isaaclab\isaaclab" "$lab\source\isaaclab_physx\isaaclab_physx"
& $py -m pytest -q -rs -s tests/test_isaaclab_source.py
& $py -m pytest -q -ra
& $py -m ruff check .
git diff --check
```

For the extended trace on the validation machine, use the retained scripts
from `runs/validation-20261214/` with the same interpreter. The one-second
test above is in the repository and runs without these local artifacts.

```powershell
$evidence = (Resolve-Path runs/validation-20261214).Path
& $py "$evidence\fixed_probe.py" --device cuda:0 --out "$base\replay"
& $py "$evidence\inspect_probe.py" "$base\replay"
```

## December 13, 2026 · Mac CPU checks

| Item | Evidence |
|---|---|
| Scentience | `feature/plume-model-updates`, base `c67e7888cc09daa97789697739d3eb71bb410438` plus the local adapter, validation and test changes. Editable `scentience-olfaction` 0.1.0. |
| Lab | Official `v3.0.0` source at `e3f7d9ff1f5d7f8280de3ece9000b7117f66bcf4`. The checkout's [VERSION](https://github.com/isaac-sim/IsaacLab/blob/v3.0.0/VERSION) is 3.0.0. Its [core package](https://github.com/isaac-sim/IsaacLab/blob/v3.0.0/source/isaaclab/pyproject.toml) uses the independent version 28.0.0. |
| Sim | The [Lab release manifest](https://github.com/isaac-sim/IsaacLab/blob/v3.0.0/pyproject.toml) pins `isaacsim[all,extscache]==6.2.0.0`. Sim and Kit were **absent**. No runtime version was measured. |
| Host | macOS 26.5.2 (25F84), Darwin 25.5.0 arm64, Apple M5 10-core GPU. Torch reported no CUDA and Warp reported zero CUDA devices. This Mac is outside the [Isaac Sim requirements](https://docs.isaacsim.omniverse.nvidia.com/latest/installation/requirements.html). |
| CPU environment | CPython 3.12.13, uv 0.11.21, NumPy 2.5.1, Torch 2.11.0 CPU, Warp 1.17.0 CPU, pytest 9.1.1. The standalone install used NumPy 2.5.5. |
| Backends | The launcher configuration selected `PhysxCfg` and required Kit. Only CPU transport and device calculations ran. No PhysX, Newton, OvPhysX or CUDA simulation ran. |

Local artifacts are under `runs/validation-20261213/` (git-ignored).
`files.sha256` identifies the working-tree files reviewed. Paths in this table
are relative to that directory. The focused test counts overlap the full suite.

| Check | Result | Artifact |
|---|---|---|
| Host and dependencies | CPU only | `host.log`, `packages.txt` |
| README in a clean NumPy-only environment | Passed, including 11 device channels | `standalone-install.log`, `standalone-example.log`, `standalone-readme.log` |
| Static source inspection | 5/5 passed, including launcher and clone-path helpers | `source.log` |
| CPU adapter contracts | 34 passed. SensorBase and PhysX views are explicit doubles in some tests. Includes index/mask reset isolation, clocks and zero-exposure classification. | `adapter.log` |
| Tagged Lab source and fixed probes | 2 passed using actual Lab configuration classes and launcher validation, without Kit or simulated views | `tagged-source.log` |
| Full non-Isaac suite including slow tests, with Lab source available | 356 passed, 14 CUDA skips. Three Gymnasium warnings about action normalization and unbounded observation bounds. | `non-isaac-with-source.log` |
| Same suite without Lab source | 354 passed, 14 CUDA skips and one skipped source test module | `non-isaac.log` |
| Ruff | Passed | `ruff.log` |
| Lab wrapper and both script parsers | Both `--help` invocations passed. The wrapper is deprecated in this tag. | `wrapper-install-help.log`, `wrapper-cuboid-help.log` |
| Headless install check | **Blocked**, exit 1 at Kit launch. Isaac Sim was unavailable on the Python path. | `install-attempt.log` |
| Live cuboid | **Not run**. No live observations, reset results, JSON or NPZ exist for this attempt. | None |

### Exposure and response on CPU

The [fixed-probe regression](../tests/test_isaaclab_source.py) used the cuboid
configuration, seed 0 and three independent CPU environments. It computed
nominal probe positions directly from the fixture offsets, without a physics
view. At 1 m/s mean wind the probes are 0.34 m downwind of the source.
Warp advanced 120 steps at 1/120 s. Torch sampled at 20 Hz for one second.

| Quantity, maximum over the three environments | Left | Right |
|---|---:|---:|
| Simulated ethanol concentration (ppm) | 73.8640 | 66.9072 |
| Absolute change in virtual RED resistance ratio relative to a same-seed, zero-input device (dimensionless) | 0.2971 | 0.2984 |

Both probes received ethanol and both RED channels changed in each environment.
Outputs were finite. Clearing plume 0 left the sampled concentrations in
plumes 1 and 2 unchanged. Live mount coordinates, IMU validity and scene
reset isolation were not verified on this host; the December 21 run covers them.

The standalone example samples a different point 5 m downwind after 10 s.
Its final ethanol reading was zero. Sampling all 200 steps found 74 positive
samples and a peak of 11.3688 ppm. The README loop's left RED ratio ranged
from 0.6916 to 1.0008. The last sample alone misses the intermittent plume.

## Reproduce the CPU and source checks

From this Scentience working tree, use a fresh validation directory and
[uv](https://docs.astral.sh/uv/). The commands combine the dependency installs
used here. Keep these CPU packages separate from a real Lab installation.

```bash
repo="$PWD"
base="$repo/runs/validation-20261213"
lab="$base/IsaacLab-3.0.0"
mkdir -p "$base"
git clone --depth 1 --branch v3.0.0 https://github.com/isaac-sim/IsaacLab.git "$lab"
git -C "$lab" rev-parse HEAD
export UV_PYTHON_INSTALL_DIR="$base/python"
uv venv --no-project --managed-python --python 3.12.13 "$base/cpu-arm64"
source "$base/cpu-arm64/bin/activate"
uv pip install --python "$VIRTUAL_ENV/bin/python" -e '.[test]' \
  'torch==2.11.0' 'warp-lang==1.17.0' 'numpy==2.5.1' 'gymnasium==1.3.0' \
  'pytest==9.1.1' 'stable-baselines3==2.9.0' 'scentience==2.2.2' \
  'lazy-loader==0.5' 'toml==0.10.2' 'prettytable==3.18.0' 'pyyaml==6.0.3' \
  'psutil==5.9.8' 'tqdm==4.70.0' 'trimesh==4.11.1' 'rich==14.3.4'
export WARP_CACHE_PATH="$base/warp-cache" MPLCONFIGDIR="$base/mpl" MPLBACKEND=Agg
python -m ruff check .
python scripts/check_isaaclab_contract.py "$lab/source"
python -m pytest -q tests/test_isaac_contract.py
python -m pytest -q -rs -m 'not isaac'
export PYTHONPATH="$lab/source/isaaclab:$lab/source/isaaclab_physx:$lab/source/isaaclab_newton:$lab/source/isaaclab_ov:$lab/source/isaaclab_assets"
python -m pytest -q -s tests/test_isaaclab_source.py
python -m pytest -q -rs -m 'not isaac'
```

For Lab 3.1.0, clone `v3.1.0`, install `'warp-lang==1.20.1'` and
`'ovstorage==0.3.0'`, and replace `isaaclab_physx` in `PYTHONPATH` with
`isaaclab_isaacsim:$lab/source/isaaclab_visualizers`. On December 21 the DGX
Spark ran these checks with CUDA: 388 tests passed with either release's
source, and 382 passed with the source module skipped without it. Logs are in
`runs/validation-20261221/final/tests/`.

The static checker also accepts source wheels. The inspected SensorBase SHA256
was `e47fd2f4fb870ac6286b8a9c1a6db5d397ad988c46562ce8eabd9575f955fe8d` for
v3.0.0 and `ce3e4e69508985d179f4afb1f415f86069cea225c0477ad0c48fb3d42ef8b844`
for v3.1.0. The additional source tests import Lab and use `validate_launch`
without starting Kit. They check that `--headless` disables visualizers while
the physics configuration still requires Isaac Sim. The adapter takes its
view from `SimulationContext.physics_sim_view`, requires a PhysX tensor view
there, and converts `env_[^/]+` with Lab's `path_expr_to_glob`, as the [PhysX Imu](https://github.com/isaac-sim/IsaacLab/blob/v3.1.0/source/isaaclab_isaacsim/isaaclab_isaacsim/sensors/imu/imu.py) does.

On the Mac the system Python 3.12 was Intel-only, so the tests used native
arm64 Python. The v3.0.0 wrapper, which Lab 3.1 removed, exited early under
macOS `readlink -f` with an active virtual environment and no `_isaac_sim`
path. For the following diagnostics we kept the CPU interpreter first on
`PATH` and unset `VIRTUAL_ENV` in a subshell. The last command reproduced the
missing-Sim error. This workaround is specific to the offline check.

```bash
(
  cd "$lab" || exit 1
  unset VIRTUAL_ENV
  ./isaaclab.sh -p "$repo/scripts/validate_install.py" --headless --help
  ./isaaclab.sh -p "$repo/scripts/verify_in_isaac.py" --headless --robot cuboid --out "$repo/runs/cuboid" --help
  ./isaaclab.sh -p "$repo/scripts/validate_install.py" --headless
)
```

We also checked the release lockfile without downloading or installing
Isaac Sim. From the Lab checkout, this dry run selected Sim 6.2.0.0,
Torch 2.11.0+cu130 and Warp 1.17.0 for both target platforms. The generic
Linux target in this uv version defaults to manylinux 2.28 and failed on
the `omniverseclient` wheel. The 2.35 and 2.39 targets resolved successfully.
Logs are `ubuntu-resolution.log`, `x86_64-manylinux_2_35.log` and
`x86_64-manylinux_2_39.log`.

```bash
(
  cd "$lab" || exit 1
  unset VIRTUAL_ENV
  for platform in x86_64-manylinux_2_35 x86_64-manylinux_2_39; do
    uv sync --offline --dry-run --locked --extra isaacsim \
      --python "$base/cpu-arm64/bin/python" --python-platform "$platform"
  done
)
```

## Live checks

Use a supported Linux host and a fresh shell without a validation
`PYTHONPATH`. On **DGX Spark** use the native aarch64 environment on
DGX OS 7 with the GB10 Grace Blackwell GPU and CUDA 13 or newer.
[NVIDIA](https://docs.isaacsim.omniverse.nvidia.com/latest/installation/requirements.html)
lists driver 580.159.03 as tested. Follow the
[tagged Lab installation guide](https://isaac-sim.github.io/IsaacLab/v3.1.0/source/isaaclab/installation.html)
and install [uv](https://docs.astral.sh/uv/). On Spark, ensure the following
build prerequisites are present and preload OpenMP for the Python launcher.

```bash
sudo apt install python3.12-dev libgl1-mesa-dev libx11-dev libxcursor-dev \
    libxi-dev libxinerama-dev libxrandr-dev
export LD_PRELOAD=/lib/aarch64-linux-gnu/libgomp.so.1
```

The first Kit launch asks you to accept the NVIDIA Omniverse license. After
reading it, `export OMNI_KIT_ACCEPT_EULA=YES` lets the checks run unattended.

Start in the Scentience checkout with an unused `runs/cuboid` prefix and a new
Lab directory. Keep Lab's locked dependencies when installing Scentience, and
repeat that install line after any later `uv sync`, which removes it. Use the
same shell throughout. For Lab 3.0.0 with Sim 6.2.0, change only the tag in
the clone line.

```bash
set -eo pipefail
repo="$PWD"
mkdir -p "$repo/runs"
git clone --depth 1 --branch v3.1.0 https://github.com/isaac-sim/IsaacLab.git ../IsaacLab
cd ../IsaacLab
uv sync --locked --python 3.12 --extra isaacsim
source .venv/bin/activate
uv pip install --python "$VIRTUAL_ENV/bin/python" --no-deps -e "$repo"
{
  date -u
  uname -m
  git rev-parse HEAD
  git -C "$repo" rev-parse HEAD || true
  git -C "$repo" status --short || true
  cat /etc/os-release
  nvidia-smi
  python -c 'import sys, torch, warp as wp; print(sys.executable, sys.version, torch.__file__, torch.__version__, torch.version.cuda, wp.__file__, wp.__version__); wp.init(); assert torch.cuda.is_available() and wp.get_cuda_device_count()'
  python "$repo/scripts/check_isaaclab_contract.py" source
  isaaclab -p "$repo/scripts/validate_install.py" --headless
} 2>&1 | tee "$repo/runs/validate-install.log"
isaaclab -p "$repo/scripts/verify_in_isaac.py" --headless --robot cuboid \
  --device cuda:0 --out "$repo/runs/cuboid" 2>&1 | tee "$repo/runs/cuboid.log"
```

The smoke uses a kinematic cuboid, three environments and 360 physics steps
at 120 Hz. The nose and Imu share a translated, rotated mount. The check
requires finite observations, valid captures after warmup, gas at a probe, a
4 cm stereo baseline and repeatable lazy reads. After steps 121 and 241 it
resets environment 0 by scene index and then by sensor Warp mask,
respectively. The selected clocks and validity must clear and recover. Other
rows' nose and Imu observations, including timestamps, must stay unchanged.

Inspect the saved files before recording a result. The following runs from
the same Lab shell after a successful smoke.

```bash
python - "$repo/runs/cuboid" <<'PY'
import json, sys
from pathlib import Path
import numpy as np

prefix = Path(sys.argv[1])
meta = json.loads(prefix.with_suffix(".json").read_text())
print(meta["versions"], meta["physics"], meta["subset_reset_checks"])
with np.load(prefix.with_suffix(".npz"), allow_pickle=False) as data:
    assert all(np.isfinite(data[key]).all() for key in data.files)
    valid = data["valid"]
    assert valid[-1].all() and data["imu_valid"].all()
    for i in range(meta["num_envs"]):
        keep = valid[:, i]
        print("Environment", i)
        for key in ("ground_truth", "ground_truth_right"):
            print(key, "peak ppm", data[key][keep, i].max(axis=0))
        for name, values in zip(meta["channel_names"], data["channels"][keep, i].T):
            print(name, "raw min/max", values.min(), values.max())
    assert meta["subset_reset_checks"] == 2
    assert (np.diff(data["imu_time"][:, 1:], axis=0) > 0).all()
    assert (np.diff(data["capture_time"][:, 1:], axis=0) >= 0).all()
PY
```

A built-in mount fails when no gas reaches a probe in one of its environments.
For a `--body-path` mount, a **binding-only** result means both valid
concentration traces stayed at zero. Raw channel variation includes noise,
drift and baseline offsets. Investigate unexpected zero exposure by checking
world-to-local origins, probe transforms, source, wind and capture times.
Compare the device output with a matching zero-input control before claiming
a chemical response. Record the exact versions, commits, OS, GPU, driver,
backend, commands and logs alongside both artifacts for the tested fixture.

The alternate entry point `scripts/check_isaaclab_binding.py` runs the same
install check. After reviewing the cuboid result, run each fixed-root fixture
with NVIDIA assets and an unused output prefix. Use `--body-path` only for a
different rigid mount. The first run downloads each robot from NVIDIA's asset
server. These checks exclude control.

```bash
for robot in go2 h1 crazyflie; do
  isaaclab -p "$repo/scripts/verify_in_isaac.py" --headless --robot "$robot" \
    --device cuda:0 --out "$repo/runs/$robot" 2>&1 | tee "$repo/runs/$robot.log" \
    || echo "Inspect $repo/runs/$robot.log for the failure"
done
```

## Limits and earlier evidence

Lab 3.1 deprecates running on Isaac Sim's PhysX and announces its removal for
Lab 3.2. The sensor reads PhysX tensor views, so it needs a port before then.
The robot fixtures hold the root in place and the training run shows only that
the pieces work together. No result here establishes locomotion, flight,
calibration, training convergence or sim-to-real performance, and live GPU
throughput is unmeasured.

- An explicit `set_env_origins` copies its argument and does not follow a
  terrain curriculum. Leave the nose unbound in an environment.
- On Lab 3.1 a standard Imu with a nonzero `update_period` samples on the first
  step after a reset, where a nose read at the reset, as environments do, waits
  one period. Use `update_period=0` for the Imu, as the integration guide and the smoke script do.
- Lab 3.0 keeps single-precision sensor clocks. A nonzero `update_period` can
  capture one physics step late, or one read late in a lazy scene, from a few
  seconds into an episode: about 16 s at a 5 ms step with a 20 ms period. The
  device still integrates the true elapsed time. Lab 3.1 fixed this, and
  `update_period=0` avoids it.
- On Lab 3.1 a host without CUDA needs `--device cpu`.

The maintainer reported a prior Sim 6 / Lab 3 baseline without exact patch
versions or logs, and the September 9 source check used `v3.0.0-beta2`. See
[integration](ISAAC_INTEGRATION.md) and [training](TRAINING.md) for the
separate workflows.
