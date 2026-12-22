# Configuration

In repeating an experiment we are apt to specify rather carefully the
strength of the source and the velocity of the wind. A less conspicuous
circumstance may be just as important. Did we observe the instrument once
in each interval, or twice? In the standalone simulator each call to
`world.read` advances the instrument. A second call to obtain the same
reading for a log will therefore change the experiment.

The Python dataclasses and the JSON files use SI units except where ppm,
nA, degrees Celsius or percent relative humidity are indicated. Coordinates
are in meters in a right-handed world with Z up. On the sensor, X points
forward and Y to the left. Convert imported geometry to meters.

The standalone argument `orientation_wxyz` puts the scalar first. Isaac
Lab 3 uses **xyzw**. Reorder the quaternion when transferring a mount.

## World and transport

`load_world(path)` accepts `plume`, `device_profile`, `sensor_profile`,
`device_config`, `stereo_baseline_m`, and `seed`. Plume fields match
`FilamentPlumeConfig`. Emitters carry a `type` of `point`, `line` or `box` and
the corresponding emitter dataclass fields. Unknown keys are errors.

```python
from scentience_olfaction import FilamentPlume, FilamentPlumeConfig, OlfactionWorld

plume = FilamentPlume(FilamentPlumeConfig(
    molar_rate_mol_s=1e-6,       # mol/s; independent of numerical filament size
    release_rate_hz=40,
    wind_mean=(1.0, 0.0, 0.0),
    max_step_s=0.02,
), seed=7)
world = OlfactionWorld(plume, sensor_profile="packaged_slow")
```

Suppose we double the number of filaments emitted per second. If we retain
the original `ppm_center_initial` and `sigma0`, we have also doubled the
nominal emission rate in moles per second. To study the effect of subdivision
alone, specify `molar_rate_mol_s` as above. See [transport](TRANSPORT.md)
for the resulting packet sizes and integration limits.

Supply airflow and occupancy objects to the Python constructors.
`load_world` does not serialize them. Use `GridAirflow` for an externally
computed wind field.

Concentrations are ppm by volume. Without `background_ppm`, the CO₂ value
is the excess above ambient. With `background_ppm={"carbon_dioxide": 420}`
the value includes the background. The world and Isaac defaults then select
absolute input and reject a conflicting excess mode. Other backgrounds
are likewise additive.

## Device calibration

```python
from dataclasses import replace
from scentience_olfaction.sensors.device_np import DeviceConfig
from scentience_olfaction.sensors.mox import MOX_RED, MOX_NH3, MOX_OX

# Demonstration override, not a measured calibration.
red = replace(MOX_RED, tau_rise_s=2.0, dead_volume_delay_s=0.1)
calibration = DeviceConfig(mox_channels=(red, MOX_NH3, MOX_OX) * 2)
world = OlfactionWorld(plume, device_config=calibration, stereo_baseline_m=0.04)
```

A good fit to the rise of a curve tells us very little, by itself, about the
concentration scale. Keep the calibration and its uncertainty for each
instrument. In particular, `fast_modulated` borrows time constants from a
particular experimental arrangement. The [sensor notes](SCENTIENCE_MODELS.md)
describe the assumptions involved in this transfer.

[scd41.json](../configs/scd41.json) specifies a CO₂ background. The profile
can be changed to SCD30 or SCD40. [emstat_dual.json](../configs/emstat_dual.json)
specifies two independent circuits with illustrative coefficients. See
[instrument profiles](SENSOR_PROFILES.md) for wiring, ranges and calibration.

## Timing and reproducibility

Call `world.step(dt)` once for the advance of the plume. Read each named
device once per observation and retain the result. If the read period is
omitted, the last nonzero world step supplies it. Plotting, `world.truth()`
and `world.sensor_diagnostics()` leave the state alone.

Give each independent instrument its own name. Its random stream is then
independent of the order of first observation. Use `heading` for planar
stereo or `orientation_wxyz` for a three-dimensional mount, never both.
`world.reset(seed=N)` replays transport and instrument streams. A bare
`reset()` begins another episode. The CPU and GPU generators differ, so
compare their statistical properties.

`load_navigation(path)` reads `PlumeNavConfig`, including the optional
`wind_speed_range` and `source_strength_range` for each episode. Partial
JSON objects ordinarily overlay the defaults. An explicit `plume` starts
afresh with `FilamentPlumeConfig` defaults and the fields supplied.
`config_dict(cfg)` exports the dataclass settings. `world.configuration()`
gives the resolved plume and device settings.
