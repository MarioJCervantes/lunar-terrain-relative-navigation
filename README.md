# Lunar terrain-relative navigation

[![tests](https://github.com/MarioJCervantes/lunar-terrain-relative-navigation/actions/workflows/tests.yml/badge.svg)](https://github.com/MarioJCervantes/lunar-terrain-relative-navigation/actions/workflows/tests.yml)

A navigation filter for a lunar lander's powered descent. An Extended Kalman Filter fuses an IMU, a laser altimeter and bearings to mapped craters, and the guidance flies on the filter's estimate. A 500-run Monte Carlo per sensor setup shows how much each sensor buys: the lander reaches its end-of-descent point within **about 12 m (3σ)** with crater navigation, against **about 1.25 km** without it.

It is the space version of the problem my drones solve indoors. The DX1 hexarotor knows where it is from ultra-wideband anchors surveyed in a hangar; a lander knows where it is from craters surveyed from orbit. Both feed a Kalman filter that replaces GPS.

<p align="center"><img src="docs/descent.gif" alt="Animated descent: camera footprint and matched craters, and horizontal uncertainty with and without crater navigation" width="840"></p>

**Simulation study.** The models are simplified on purpose (flat Moon, known attitude, synthetic crater catalog and terrain). The assumptions are listed below and the code is small enough to read in an afternoon.

## Results (500 runs per setup)

| Sensors | Landing error 3σ, downrange / crossrange | 3σ vertical | 99 % of landings within |
|---|---|---|---|
| IMU only | 1250 m / 1247 m | 554 m | 1194 m |
| IMU + laser altimeter | 1250 m / 1247 m | 76 m | 1194 m |
| IMU + altimeter + **crater TRN** | **12.2 m / 11.7 m** | **1.3 m** | **12.2 m** |

The altimeter fixes altitude but cannot see horizontal error. Crater bearings fix both, from the first image onwards.

![Landing dispersion](docs/landing_dispersion.png)

![Navigation error](docs/position_error.png)

During crater tracking the filter's 3σ (amber) and the spread of the 500 runs (dashed) agree. Below about 600 m the craters leave the camera's usable range, and the error grows slowly on the IMU and altimeter, as the filter predicts.

![Filter consistency](docs/nees.png)

**Consistency check.** The average normalized estimation error squared (NEES) over 500 runs should sit in the 95 % band around 9 for a 9-state filter that is neither optimistic nor pessimistic. The crater-aided filter does, apart from the first seconds after the initial fix and a slightly conservative stretch while craters are tracked. The altimeter-only filter is mildly optimistic, because the terrain-slope error it treats as noise is correlated in time (see the assumptions).

## Scenario

![Descent overview](docs/descent_overview.png)

Powered descent from 6 km altitude and 14 km uprange to 60 m above the landing site in 190 s. The initial state comes from orbit determination with 400 m (horizontal) and 150 m (vertical) uncertainty. A nadir camera matches craters from a 1500-crater catalog between 9 km and 600 m above them.

| Sensor | Model |
|---|---|
| IMU | 100 Hz, accelerometer white noise 3 mm/s² per sample, bias 50 µg (1σ) with random walk |
| Laser altimeter | 10 Hz, nadir, below 10 km, 1 m noise, 3 m DEM error |
| Crater camera | 1 Hz, ±20° field of view, up to 12 craters per image, 1 px centroid noise (f = 1000 px), 8 m catalog error, 0.1 mrad attitude knowledge |
| Thrust | 0.3 % execution error per axis, 4 m/s² limit |

## Method

**State and propagation.** Position, velocity and accelerometer bias in the landing-site frame:

```math
\mathbf{x} = \begin{bmatrix}\mathbf{r} & \mathbf{v} & \mathbf{b}\end{bmatrix}^\top \in \mathbb{R}^9,\qquad
\dot{\mathbf{r}} = \mathbf{v},\quad \dot{\mathbf{v}} = \tilde{\mathbf{f}} - \mathbf{b} + \mathbf{g} - \mathbf{w}_a,\quad \dot{\mathbf{b}} = \mathbf{w}_b
```

where $`\tilde{\mathbf{f}}`$ is the measured specific force and $`\mathbf{g} = (0, 0, -1.62)\ \mathrm{m/s^2}`$. The covariance is propagated at 100 Hz with the discrete transition matrix and process noise of this model.

**Laser altimeter.** It measures the height above the terrain directly below, $`z_a = r_z - h(r_x, r_y) + \nu_a`$, with $`h`$ the onboard elevation model. It updates altitude only. The horizontal uncertainty seen through the local slope is added to its variance instead of being used to update $`x`$ and $`y`$:

```math
R_a = \sigma_{alt}^2 + \sigma_{dem}^2 + \kappa\, \nabla h^\top \mathbf{P}_{xy}\, \nabla h, \qquad \kappa = \tau / \Delta t
```

With hundreds of metres of horizontal error, terrain correlation from a single altimeter is multimodal and an EKF that uses the slope diverges. The factor $`\kappa`$ accounts for consecutive readings sharing the same slope error ($`\tau = 60`$ s).

**Crater bearings.** A nadir camera sees crater $`i`$, catalogued at $`\mathbf{c}_i`$, at normalized image coordinates

```math
u_i = \frac{c_{i,x} - r_x}{d_i},\qquad v_i = \frac{c_{i,y} - r_y}{d_i},\qquad d_i = r_z - c_{i,z}
```

```math
\mathbf{H}_i = \begin{bmatrix} -1/d_i & 0 & -u_i/d_i & \mathbf{0}_{1\times6} \\ 0 & -1/d_i & -v_i/d_i & \mathbf{0}_{1\times6}\end{bmatrix}
```

All craters of one image are processed in a single update. The measurement covariance has three parts: centroid noise, the catalog error seen at range $`d_i`$, and the attitude error, which is common to every crater in the image and therefore fully correlated:

```math
\mathbf{R} = \mathrm{diag}\!\left(\sigma_{px}^2 + (1+n_i)\,\frac{(\lambda\,\sigma_{map})^2}{d_i^2}\right) + \sigma_{att}^2\,\mathbf{1}\mathbf{1}^\top \ \text{(per image axis)}
```

A crater's catalog error is the same every time it is seen, so repeated views are not independent. The filter prefers craters it has used least, scales the catalog term by the number of previous uses $`n_i`$, and inflates it by $`\lambda = 1.5`$, the value that brings the NEES into its band. Updates use the Joseph form.

**Guidance.** Zero-effort-miss / zero-effort-velocity guidance, evaluated at 10 Hz on the estimated state, so navigation error becomes landing error:

```math
\mathbf{a}_{cmd} = \frac{6\,\mathbf{ZEM}}{t_{go}^2} - \frac{2\,\mathbf{ZEV}}{t_{go}},\quad
\mathbf{ZEM} = \mathbf{r}_f - \left(\hat{\mathbf{r}} + \hat{\mathbf{v}}\,t_{go} + \tfrac12 \mathbf{g}\,t_{go}^2\right),\quad
\mathbf{ZEV} = \mathbf{v}_f - \left(\hat{\mathbf{v}} + \mathbf{g}\,t_{go}\right)
```

**Consistency.** $`\epsilon_k = \mathbf{e}_k^\top \mathbf{P}_k^{-1}\mathbf{e}_k`$ with $`\mathbf{e} = \mathbf{x} - \hat{\mathbf{x}}`$, averaged over the runs and compared with the $`\chi^2_{9N}/N`$ 95 % interval.

## Assumptions and limits

- Flat, non-rotating Moon in a local frame; no gravity anomalies. Fine for the last 15 km of a descent, not for the braking phase from orbit.
- Attitude is known from the star tracker and IMU; its residual error enters only the crater measurement covariance. A flight filter would estimate attitude and gyro biases as well (error-state EKF).
- Crater detection and matching are assumed correct; there are no false matches. A real system needs crater detection in images, catalog matching and outlier rejection.
- Terrain and crater catalog are synthetic. Values are of a plausible size for a lunar lander, not taken from a specific mission.
- The altimeter consider term and the catalog inflation are tuning choices, validated by the NEES test rather than derived.

## Run it

```bash
cmake -S . -B build && cmake --build build -j
./build/test_trn                    # 7 checks
./build/monte_carlo 500 results     # under a minute on a laptop
pip install numpy matplotlib pillow
python3 tools/plots.py results      # figures in docs/
python3 tools/animate.py results    # docs/descent.gif
```

C++17 and Eigen 3.3+. The filter, sensors and guidance are in one header, [`include/trn/lunar_trn.hpp`](include/trn/lunar_trn.hpp).

## Related work in my portfolio

| Repository | The same idea on Earth |
|---|---|
| [dx1-uwb-indoor-navigation](https://github.com/AirDX/dx1-uwb-indoor-navigation-FRA) | Surveyed UWB anchors instead of craters; position fed to ArduPilot's EKF3 |
| [airdx-autonomous-inspection](https://github.com/AirDX/airdx-autonomous-inspection) | LiDAR mapping and waypoint guidance around an aircraft |
| [gnc-portfolio](https://github.com/MarioJCervantes/gnc-portfolio) | Dilution of precision, trajectory scoring against Vicon, adaptive sliding mode control |

**Mario J. Cervantes**, guidance, navigation and control engineer. MIT License.
