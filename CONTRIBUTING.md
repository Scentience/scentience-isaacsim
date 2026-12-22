# Contributing

A small example in which the old and the proposed calculation give different
answers is of particular value. Give the two answers and the reason for
preferring one of them. In the case of a physical coefficient we shall also
want to know how, and under what conditions, it was obtained.

## Review expectations

1. Keep the NumPy reference calculation independent of Isaac, Torch, GPU
   support and training libraries. Check the corresponding Warp calculation
   where it exists. Reject unsupported options explicitly.
2. Test the property at issue, for example conservation of mass, response
   time, a coordinate transformation or the reproducibility of a trial.
3. Give the source of each calibration. State the assumptions involved in
   transferring it from one instrument to another.
4. Identify the observations available to the robot. Keep separate the
   quantities used only for scoring, training a critic or labeling a record.
5. Explain the scientific grounds for any change in a statistical threshold.
6. For Isaac changes, record the versions and extent of live testing in
   [the compatibility notes](docs/ISAAC_COMPATIBILITY.md).

## Local checks

```bash
python -m pip install -e ".[dev]"
python -m ruff check .
python -m pytest -m "not isaac and not slow"
python -m pytest -m slow
python -m build
```

Update the changelog and the affected examples. Identify changes in the
observations, calibration data, required assets and supported backends.
See [branches and releases](BRANCHING.md) for the checks before tagging.

Follow the [repository and sensor terms](docs/LICENSES_AND_PROVENANCE.md).
Add only permissively licensed dependencies with attribution. Do not vendor
copyleft simulators, manufacturer firmware or proprietary SDKs. Changes to
license files require explicit authorization.
