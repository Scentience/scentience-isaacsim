# What the tests establish

Agreement between two calculations gives us some evidence that we have
carried out our prescription correctly. If, however, we have used the same
erroneous coefficient in both, the agreement may be perfect. To detect
the error we must appeal to an
[independent observation](RESEARCH_WORKFLOW.md#comparison-with-a-physical-instrument).

## September 9, 2026 · Standalone tests

These checks used macOS arm64 and Python 3.11.6. The host had neither
Isaac nor a CUDA device. The [December experiments](ISAAC_COMPATIBILITY.md)
include the separate tests of the mounted instruments.

| Check | Observed result |
|---|---|
| Full non-Isaac suite, including slow statistical checks | 328 passed, 14 CUDA-dependent tests skipped; 83.95 seconds |
| Final focused checks after the collision endpoint correction | 131 passed: occupancy, research workflow, optional sensors and Isaac adapter contracts |
| Ruff and whitespace checks | Passed |
| Wheel and source distribution | Built successfully |
| Installed-wheel import | Core world and 11-channel reading worked outside the repository with optional imports blocked |
| Training commands | PPO, SAC and TD3 completed short CPU runs; SAC/TD3 ran beyond the learning-start threshold |
| Checkpoint evaluation | Saved PPO model and observation normalization reloaded and evaluated |
| Baseline benchmark | All three policies completed seeded episodes and wrote metrics/transition records |
| Sensor configuration examples | SCD41 and dual-cell EmStat configurations executed |
| Visual outputs | Plume/response figures inspected; Gym RGB rendering returned an image |
| Existing legal files | `LICENSE`, `LICENSE_MODEL`, `NOTICE` and `ACKNOWLEDGEMENTS` unchanged byte-for-byte |

Gymnasium issued three warnings concerning the action space in physical
units and the unbounded observations. The SB3 trainer normalizes both.
The short runs suffice to exercise a policy update and the saving and
reloading of a model. To judge the resulting policy we should have to
give it a separate set of trials.

The versions used were NumPy 2.4.6, Torch 2.12.0, Warp 1.17.0, Gymnasium
1.3.0, Stable-Baselines3 2.9.0, Matplotlib 3.11.1, pytest 9.0.3 and Ruff
0.15.13. For the minimum requirements see [setup](../SETUP.md).
CI also targets Python 3.10 and 3.12. The measurements above concern
Python 3.11.6 alone.

### Scentience SDK integration follow-up

The optional `bridge` extra installed successfully with Scentience 2.2.2 and
Bleak 3.0.2. The fast non-Isaac regression run passed **342 tests**, with
14 CUDA-dependent skips and five slow tests excluded. The 14 focused BLE/SDK
tests passed, including the actual SDK's public sampling/JSON/logging paths
with a fake GATT transport and its local OVL mapper. No live hardware or
hosted inference was used. The offline SDK example, lint and package builds
also passed. See [SDK integration](SDK_INTEGRATION.md).

## Reproduce

```bash
python -m pip install -e ".[dev]"
python -m ruff check .
python -m pytest -q -m "not isaac"
python -m build
```

Repeat the [plot and benchmark](RESEARCH_WORKFLOW.md) and the
[training run](TRAINING.md) in fresh directories. Test counts refer
to the suite on the dates indicated.

## Outstanding validation

The [December 21 trials](ISAAC_COMPATIBILITY.md) on Lab 3.1.0 and 3.0.0
held the root of each robot fixed. They leave locomotion, flight, policy
quality and live GPU throughput to be measured. The remaining empirical
comparisons concern controlled plume measurements, calibration on physical
instruments, navigation in held-out conditions and the drift of olfactory
inertial odometry.
