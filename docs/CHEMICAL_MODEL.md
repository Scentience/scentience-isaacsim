# Chemical transport model

How much of the motion of the air must we calculate in order to say what
a probe encounters? In the model of Farrell, Murlis, Long, Li and Cardé
(*Environmental Fluid Mechanics*, 2, 143–169, 2002), we follow a succession
of small quantities of gas. Each has a moving center and a distribution
about that center. The probe may therefore encounter appreciable gas
even though no center has passed precisely through it.

## Equations

Let a filament contain `N_i` moles. Its center is `x_i`, its age is `t`
and its width is `sigma_i`. Farrell’s second growth law and the ideal gas
law give the following contribution to the concentration in ppm by volume.

```text
sigma(t) = sqrt(sigma0² + gamma * t)
C_i(x) = 10⁶ N_i exp(-|x-x_i|² / (2 sigma_i²)) / (n_air (2 pi)^(3/2) sigma_i³)
n_air = pressure_atm / (R * temperature_k)
```

Integration over all space recovers the moles assigned to the filament.
It is worth observing that the program asks a somewhat different question
when sampling a point. It omits the tail beyond a prescribed radius and
can exclude a filament hidden by a wall. The integral of this sampled
field may consequently be smaller. See [the material balance](TRANSPORT.md#pool-and-mass-diagnostics).

Each filament also has a fluctuating velocity. For one component, a
stationary Ornstein–Uhlenbeck process gives the following update.

```text
a = exp(-dt / T_L)
u_next = a * u + sigma_u * sqrt(1-a²) * normal(0,1)
sigma_u = max(turbulence_intensity * |wind_mean|, sigma_u_floor)
```

The formula advances the velocity exactly in distribution. The displacement
during the interval still has to be approximated. MORobo uses explicit
advection in bounded steps. A common fluctuation in bearing produces
meander of the plume as a whole.

First-order decay multiplies the number of moles by `exp(-decay_rate * dt)`.
The coefficient `gamma` determines the growth of the filament. The molecular
diffusivity in the species registry enters no second growth term.

## What is deliberately not modelled

The calculation takes the mean airflow as given. It can use a field
obtained by computational fluid dynamics. A wall in the occupancy grid
can obstruct motion or visibility, but the presence of the wall alone
supplies neither a wake nor a reflected concentration field conserving
the mass removed by the mask. The optional buoyancy slip is an empirical
approximation, disabled by default. Thermal flow and chemical reactions
lie outside this model. The implementation uses no GADEN source.

## Scope and validation

One test is to suppress the common meander and ask what becomes of the
intervals of clear air at a fixed point. The [regression test](../tests/test_plume_gate.py)
compares intermittency, variation in the duration of these intervals and the
ratio of peak to mean concentration under specified conditions. Its bounds
are particular to that experiment. See [statistical interpretation](RESEARCH_WORKFLOW.md#statistical-interpretation)
for the distinction between a density and its cumulative tail, and
[transport](TRANSPORT.md) for the numerical limits of each implementation.
