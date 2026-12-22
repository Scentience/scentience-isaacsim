# An experiment in olfactory navigation

Suppose that, in the course of a search, the robot has turned about and
left the plume. Was its procedure a bad one? Before passing judgment on
the procedure we should like to know whether the gas reached the instrument,
whether the instrument responded, and what the robot did upon receiving
this information. In a simulation we have the considerable advantage of
being able to examine these three matters separately.

## Visual inspection

Run `python scripts/plot_plume.py --out runs/plume` with the `viz` extra
installed. In `plume.png` the upper figure gives a horizontal section of the
plume at one instant. The two curves below it give the history at a single
point, marked on the section. It is quite possible for the point to lie in
clear air in the figure and for the instrument still to show the effects of
a considerable exposure.

The color scale gives concentration in ppm on a logarithmic scale.
`run.json` records the parameters, software versions, seed and configuration
hash. Add `--config configs/scd41.json` for a CO₂ experiment.
`visualization.concentration_slice` returns the numerical array without
requiring Matplotlib.

`plot_verification.py` compares two rates of response and two positions
of the probe. The separation of the probes is exaggerated for the purpose
of the illustration. For a video use `PlumeNavEnv` with
`render_mode="rgb_array"`. Omit rendering when timing the calculation.

## Benchmarks and metrics

Let us give the random, cast-and-surge and stereo cast-and-surge procedures
the same initial conditions. With the `envs` extra installed, the following
comparison uses seeds 100 through 119 for each procedure.

```bash
python scripts/benchmark.py --config configs/navigation.json --episodes 20 --seed 100 --record --out runs/eval
```

The [environment](../scentience_olfaction/envs/plume_nav.py) ends the trial
when the robot enters a circle about the source. Its radius defaults to
one meter. A procedure which never declares that it has found the source
may consequently have a high success rate and no false declarations.
We should learn very little about its ability to recognize the source
from either figure.

Read `episodes.csv` together with `summary.json`. For each procedure report
the number of trials, the proportion of successes and its Wilson 95%
interval. Give the number of declarations and the number of false
declarations separately. The episode record supplies the following
additional information.

| Quantity | Interpretation |
| --- | --- |
| `dist`, `elapsed_s`, `path_length_m` | Final distance to the nearest source in meters, elapsed seconds and distance traveled in meters. |
| `spl` | Zero on failure. On success, the shortest distance to the circle divided by the greater of that distance and the path length, with a numerical floor on the denominator. This planar comparison uses straight-line distance. |
| `sensor_contact_fraction` | Fraction of steps on which the largest of six metal oxide channel deflections exceeds 0.01. A different instrument might give a different fraction in precisely the same air. |

With `--record`, `EpisodeRecorder` saves the numerical data in compressed
NPZ files and the column names in JSON. It copies samples as they arrive,
rejects changes of shape or field and assigns a fresh filename on restart.
Keep `obs`, `action`, `next_obs`, `terminated` and `truncated` together.
`run_metadata` records software versions and a SHA-256 hash of the
configuration. Add the Git revision, calibration data identifier and asset
versions to `extra_meta` to identify the experiment fully.

## Statistical interpretation

How long was the first interval of clear air? If the record begins in
the midst of such an interval, we cannot say. The duration calculation
therefore omits the first and last intervals, even in a short record.
Report the sampling period and detection threshold. Repeat the comparison
at different heights, winds and source geometries before drawing an
inference about another scene.

There is a second, quite elementary, difficulty in comparing exponents.
[Celani et al.](https://doi.org/10.1103/PhysRevX.4.041015) give a power
of −3/2 for a probability density in a scaling regime. Integrating that
power from a given duration to infinity gives a power of −1/2 for the
probability of exceeding that duration. MORobo estimates the slope of
this complementary cumulative distribution. In a finite record,
particularly one with an exponential cutoff, we need not obtain either
exponent exactly.

## Comparison with a physical instrument

Two successive readings of one instrument generally have a great deal
in common. A random division of the readings between calibration and
evaluation may thus give us very good agreement on an experiment we
have, in effect, already seen. Set aside whole exposure sessions and
whole instruments for the comparison.

1. Record the mixture, concentration range, temperature, humidity, flow,
   heater settings, converter settings and sampling interval.
2. Determine the static sensitivity first. Then estimate rise, recovery
   and transport delay. Examine residuals and saturation. On the reserved
   traces compare root mean square error, correlation, lag and event counts.
3. Supply the per-unit coefficients through `DeviceConfig` or the appropriate
   [instrument profile](SENSOR_PROFILES.md). Record their units and calibration
   identifiers. A precise measurement of current still leaves the relation
   of current to concentration to be determined for the cell, bias and
   electrodes in question.
4. Vary the wind, source flux and mounting offsets independently of the
   calibration. The default unit variation samples R₀. Supply measured ranges
   for further variations in sensitivity or kinetics.
5. In [olfactory inertial odometry](../examples/03_olfactory_inertial_odometry.py),
   the occurrence of an odor bout alone cannot determine downwind drift.
   Check [capture times, frames and gravity](ISAAC_INTEGRATION.md#native-isaac-sim-6-imu-and-oio)
   before attributing a change in the drift to olfaction.

The [sensor models](SCENTIENCE_MODELS.md) distinguish measurements,
digitized curves and assumptions. The evidence registry checks the
coefficients entered in it. A calibration supplied subsequently requires
its own record.
