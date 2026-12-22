# MORobo changelog

## 2.5.1 (unreleased)

### Simulation and measurement

- The NumPy model now accepts molar source rates, timed releases and species
  backgrounds. It bounds the integration step and accounts separately for
  material emitted, lost and rejected when the filament pool is full.
- A filament sliding into a concave corner could end its step in a solid
  voxel. The corrected sweep retains the last verified free cell. Tests
  cover successive contacts and motion along the wall.
- NumPy and Torch now share a calibration for six metal oxide channels,
  CO₂ and two electrochemical cells. The models account for response
  polarity, transport delay, varying step lengths and independent resets.
- Added Sensirion SCD30, SCD40 and SCD41 profiles and a fixed-bias PalmSens
  EmStat Pico readout for one or two independently calibrated cells.
  See the [sensor models](docs/SCENTIENCE_MODELS.md) and
  [instrument profiles](docs/SENSOR_PROFILES.md).
- The optional [SDK bridge](docs/SDK_INTEGRATION.md) converts readings to
  compound arrays and delegates the OVL mapping to the Python SDK. It
  accounts for the oxidizing channel’s polarity, calibration and selected
  side. `unit_packet` exposes both packages with `_A` and `_B` suffixes.
  `ble_frame` retains the SDK’s single-side layout.

### Robotics and experiments

- The [Isaac Lab adapter](docs/ISAAC_INTEGRATION.md) supports Lab 3.1.0 with
  Sim 6.3.0 and Lab 3.0.0 with Sim 6.2.0. It follows scene origins, updates
  the pose after articulation writes and handles capture times and resets
  for each environment. The Kit extension now coexists with the Python SDK.
- Corrected the H1 and Crazyflie fixtures. The [December 21 checks](docs/ISAAC_COMPATIBILITY.md)
  record the live results for both versions on a DGX Spark.
- Added chemical and inertial observations and explicit registration for
  completed robot tasks. Removed the incomplete robot-free Isaac task.
  The standalone Gymnasium environment supports history, PPO, SAC and TD3.
- Added JSON configurations, matched-seed comparisons, recorded trajectories
  and plots of concentration and response. The [experimental procedure](docs/RESEARCH_WORKFLOW.md)
  distinguishes arrival from declaration and explains the interpretation of
  the cumulative distribution of exposure times.

### Distribution and citation

The [software citation](CITATION.cff) identifies this release by
[DOI](https://doi.org/10.5281/zenodo.25509092). The distribution includes
examples, configurations, documentation and license notices. The package
metadata now identifies the existing [Scentience terms](docs/LICENSES_AND_PROVENANCE.md).
The separate Python SDK 2.2.2 carries its own Apache-2.0 license.

Scentience Sensor Research Model is licensed under the Scentience Sensor
Research Model License Agreement.

## August 21–23, 2026

- The Isaac Lab 2.3.2 checks exercised the sensor lifecycle with a prescribed
  trajectory in place of live physics. These checks exposed errors in Warp
  imports, sensor configuration and observation registration.
- Added stereo sampling, the `chem_left_*` and `chem_right_*` channel names,
  and comparisons of response time and probe separation.
- Added `DivergenceSignal`, `SourceDeclaration` and `StereoCastAndSurge`,
  following [France et al.](https://arxiv.org/abs/2602.19577). The stereo
  procedure uses the difference in arrival times. The stopping criterion
  incorporates a sampling interval, a plateau test and a check against the
  observed maximum.
- Extended the tests, source distribution, contribution and reporting guides.

## 0.1.0 (August 15, 2026)

The initial release included filament transport, several species and sources,
obstacles, fluctuating wind and a statistical test of plume intermittency.
The NumPy model served as the reference. Warp covered a single species and
point source in unobstructed flow.

The instrument models included metal oxide, electrochemical, CO₂ and
photoionization sensors. The release also included olfactory inertial
odometry, a Gymnasium search environment, baseline policies and an episode
recorder. The first Isaac adapter and Kit extension awaited live testing.
