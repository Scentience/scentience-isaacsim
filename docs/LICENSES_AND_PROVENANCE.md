# Dependency and provenance notes

## Repository terms

See the [software license](../LICENSE), [sensor model agreement](../scentience_olfaction/sensors/LICENSE_MODEL),
[notice](../NOTICE) and [acknowledgements](../ACKNOWLEDGEMENTS).
The sensor model and its derivatives are limited to non-commercial research.
The [changelog](../CHANGELOG.md), [sensor equations](SCENTIENCE_MODELS.md)
and [instrument profiles](SENSOR_PROFILES.md) describe the modifications.

Scentience Sensor Research Model is licensed under the Scentience Sensor
Research Model License Agreement.

## Selected software dependencies

| Dependency | License | Use |
|---|---|---|
| [NumPy](https://github.com/numpy/numpy/blob/main/LICENSE.txt) | BSD-3-Clause | Only mandatory dependency |
| [Scentience Python SDK](https://pypi.org/project/scentience/2.2.2/) | Apache-2.0 | Optional `bridge` extra; SDK reading and OVL mapping interoperability |
| [Bleak](https://github.com/hbldh/bleak/blob/develop/LICENSE) | MIT | SDK Bluetooth dependency; no Bluetooth connection is required for simulation |
| [Warp](https://github.com/NVIDIA/warp/blob/main/LICENSE.md) | Apache-2.0 | Optional transport backend |
| [PyTorch](https://github.com/pytorch/pytorch/blob/main/LICENSE) | BSD-style | Optional tensor device model |
| [Gymnasium](https://github.com/Farama-Foundation/Gymnasium/blob/main/LICENSE) | MIT | Optional environment API |
| [Stable-Baselines3](https://github.com/DLR-RM/stable-baselines3/blob/master/LICENSE) | MIT | New optional PPO/SAC/TD3 training command |
| [Matplotlib](https://matplotlib.org/stable/project/license.html) | PSF-based permissive license | Optional static plots |
| [PyYAML](https://github.com/yaml/pyyaml/blob/main/LICENSE) | MIT | Optional species file parser |
| pytest, pytest-cov, Ruff, build, SciPy | MIT, BSD or Apache/MIT | Development and tests |

The optional `bridge` extra uses the Scentience Python SDK. Its Apache-2.0
terms apply to that package. The SHA-256 digest of the 2.2.2 wheel examined
was `713b9f1020cf93ef4346381140a39cfe55aacfabebb93e9fcc52f1a5a1581692`.
The integration requires neither model weights nor hosted services.

The table covers selected direct dependencies. NVIDIA distributes the
Isaac runtime and robot assets separately under its own terms. MORobo
includes no robot meshes, firmware, proprietary SDKs or GADEN code.

## Equations, calibration and evidence

The [transport equations](CHEMICAL_MODEL.md) follow Farrell et al.
The [statistical comparison](RESEARCH_WORKFLOW.md#statistical-interpretation)
uses the results of Celani et al.

A response time measured on one instrument becomes an assumption the
moment we use it for a second, unexamined instrument. The evidence
registry distinguishes measured, digitized, synthesized, datasheet and
assumed values. Use `claim_check()` for the registered coefficients on
which a result depends. Keep the calibration data, their identifiers
and the conditions of their use with the record of the experiment.
