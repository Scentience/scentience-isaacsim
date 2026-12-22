# Extension changes

## 2.5.1 (unreleased)

- Dropped the `isaacsim.core.api` dependency, which Isaac Lab's apps cannot resolve.
- Tests are no longer imported at startup; Kit's default test configuration finds and runs them.
- Renamed the Python module to `scentience_isaac.olfaction`. As `scentience.isaac.olfaction`
  it hid the Scentience SDK's `scentience` package once the extension was enabled.

## 0.1.0

- Exposes the Scentience olfaction package to Kit extension workflows.
- Checks the core installation on startup and reports its version.
- Links to configuration, integration and scientific model documentation.
