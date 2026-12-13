# Isaac compatibility and validation evidence

**Live validation pending as of December 13, 2026.** The current adapter
targets [Isaac Lab 3.0.0](https://github.com/isaac-sim/IsaacLab/releases/tag/v3.0.0)
and [Isaac Sim 6.2.0](https://github.com/isaac-sim/IsaacSim/releases/tag/v6.2.0)
with Isaac Sim PhysX. The CPU checks below exercised the released Lab
configuration code and the Scentience models. No scene ran in Kit.

## What ran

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
plumes 1 and 2 unchanged. **Live mount coordinates, IMU validity and scene
reset isolation remain unverified.**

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
python scripts/check_isaaclab_contract.py "$lab"
python -m pytest -q tests/test_isaac_contract.py
python -m pytest -q -rs -m 'not isaac'
export PYTHONPATH="$lab/source/isaaclab:$lab/source/isaaclab_physx:$lab/source/isaaclab_newton:$lab/source/isaaclab_ov"
python -m pytest -q -s tests/test_isaaclab_source.py
python -m pytest -q -rs -m 'not isaac'
```

The static checker also accepts source wheels. The inspected SensorBase SHA256
was `e47fd2f4fb870ac6286b8a9c1a6db5d397ad988c46562ce8eabd9575f955fe8d`.
The additional source tests import Lab and use `validate_launch` without
starting Kit. They check that `--headless` disables visualizers while the
physics configuration still requires Isaac Sim. The adapter accepts the
release's lazy PhysX manager reference and converts `env_[^/]+` with Lab's
`path_expr_to_glob`, as the [PhysX Imu](https://github.com/isaac-sim/IsaacLab/blob/v3.0.0/source/isaaclab_physx/isaaclab_physx/sensors/imu/imu.py) does.

On this Mac the system Python 3.12 was Intel-only, so the tests used native
arm64 Python. The v3.0.0 wrapper exited early under macOS `readlink -f` with
an active virtual environment and no `_isaac_sim` path. For the following
diagnostics we kept the CPU interpreter first on `PATH` and unset
`VIRTUAL_ENV` in a subshell. The last command reproduced the missing-Sim
error. This workaround is specific to the offline check.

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

## Live cuboid check (pending)

Use a supported NVIDIA Linux host (e.g. Ubuntu 24.04 x86_64) and a fresh shell without the CPU
`PYTHONPATH`. Start in the Scentience checkout. Use a new Lab directory
and an unused output prefix to keep any previous evidence. The release's
[installation instructions](https://github.com/isaac-sim/IsaacLab/blob/v3.0.0/docs/source/isaaclab/installation.rst)
describe the full `isaacsim` extra. Install Scentience into that same
interpreter without replacing Lab's dependencies.

```bash
set -eo pipefail
repo="$PWD"
mkdir -p "$repo/runs"
git clone --depth 1 --branch v3.0.0 https://github.com/isaac-sim/IsaacLab.git ../IsaacLab-3.0.0
cd ../IsaacLab-3.0.0
uv sync --locked --extra isaacsim
source .venv/bin/activate
uv pip install --python "$VIRTUAL_ENV/bin/python" --no-deps -e "$repo"
{
  date -u
  git rev-parse HEAD
  git -C "$repo" rev-parse HEAD
  git -C "$repo" status --short
  cat /etc/os-release
  nvidia-smi --query-gpu=name,driver_version --format=csv
  ./isaaclab.sh -p "$repo/scripts/validate_install.py" --headless
} 2>&1 | tee "$repo/runs/validate-install.log"
./isaaclab.sh -p "$repo/scripts/verify_in_isaac.py" --headless --robot cuboid \
  --out "$repo/runs/cuboid" 2>&1 | tee "$repo/runs/cuboid.log"
```

The smoke uses a kinematic cuboid, three environments and 360 physics steps
at 120 Hz. The nose and Imu share a translated, rotated mount. The check
requires finite observations, valid captures after warmup, a 4 cm stereo
baseline and repeatable lazy reads. After steps 121 and 241 it resets
environment 0 by scene index and then by sensor Warp mask, respectively.
The selected clocks and validity must clear and recover. Other rows' nose
and Imu observations, including timestamps, must stay unchanged.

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

A **binding-only** result means both valid concentration traces stayed at
zero. Raw channel variation includes noise, drift and baseline offsets.
Investigate unexpected zero exposure at either cuboid probe by checking
world-to-local origins, probe transforms, source, wind and capture times.
Compare the device output with a matching zero-input control before claiming
a chemical response. Record the exact versions, commits, OS, GPU, driver,
backend, commands and logs alongside both artifacts for the tested fixture.

The alternate entry point `scripts/check_isaaclab_binding.py` runs the same
install check. The separate `--robot go2`, `--robot h1` and `--robot crazyflie`
fixtures require NVIDIA assets and their own output prefixes. Use `--body-path`
only for a different rigid mount. These fixed-root checks exclude control.

## Limits and earlier evidence

The maintainer reported a prior Sim 6 / Lab 3 baseline without exact patch
versions or logs. The September 9 source check used `v3.0.0-beta2`. Neither
establishes a live result for this revision. No newer live result was found
in local runs, tracked evidence, public branches, releases, issues or Actions
artifacts. Go2, H1, Crazyflie and native Sim Imu remain pending. No result
here establishes locomotion, flight, calibration, training convergence or
sim-to-real performance. See [integration](ISAAC_INTEGRATION.md) and
[training](TRAINING.md) for the separate workflows.
