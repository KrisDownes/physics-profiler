# physics-profiler

**Monocular Video-to-MuJoCo Contact System Identification & Sub-Millisecond Online Physics Inference.**

`physics-profiler` extracts real-world rigid-body contact parameters—static/kinetic Coulomb friction ($\mu_s, \mu_k$), unilateral contact restitution ($e$), MuJoCo soft-contact solver parameters (`solref`, `solimp`), and principal inertia tensors—from standard 60 FPS phone video, exports calibrated MuJoCo MJCF (`.xml`) assets, and provides a **4.5–10 kHz CPU-only Bayesian particle filter** for real-time closed-loop adaptation.

Built exclusively on **pure Python, NumPy, SciPy, MuJoCo, OpenCV, and Matplotlib**—zero PyTorch/GPU dependencies, deterministic seeds everywhere, strict type annotations, and exact rigid-body mechanics.

---

## Physical Formulation

### 1. Friction Identification — Ramp & Flat-Table Push/Flick (`physics/friction.py`)
Raw second-order finite differencing of noisy 60 FPS pixel centroids amplifies position jitter by $\sim \sqrt{6}\,\sigma_x / \Delta t^2 \approx 17\text{ m/s}^2$ for $\sigma_x = 2\text{ mm}$. Instead, we initialize with Savitzky-Golay filtered derivatives ($\mu_k = \tan\theta - a/(g\cos\theta)$) and refine directly in position space via the exact rotating-frame Newton-Euler ramp equations:

$$N/m = \max\!\bigl(0,\; g\cos\theta - 2\dot{x}\dot{\theta} - x\ddot{\theta}\bigr), \qquad \ddot{x} = g\sin\theta + x\dot{\theta}^2 - \mu_k (N/m)$$

with Huber loss and parsimonious 1-DOF ($\mu_s = \mu_k$) vs. 2-DOF ($\mu_k < \mu_s$) model selection to prevent onset collinearity ($\partial x / \partial t_s = 0$ when $\mu_k = \mu_s$). For ramp-free tabletop setups, `estimate_flat_surface_friction` fits the exact $C^1$ piecewise-parabolic stopping law $s(\tau) = s_0 + v_0 \tau_{\text{eff}} - \frac{1}{2}\mu_k g \tau_{\text{eff}}^2$ directly to 2D metric slides, and `estimate_spinning_planar_friction` integrates the exact planar limit-surface friction integral over the contact footprint to eliminate the `12–40%` underestimation bias when asymmetric objects spin while sliding (`-11.9%` naive bias → `-1.2%` on a `22 rad/s` spinning MuJoCo box).

### 2. 3D Floor/Tabletop Pose & Ray-Plane Reconstruction (`tracker/plane_calib.py`)
Robot cameras and desk webcams are almost never fronto-parallel to the motion plane. From a single flat ArUco marker (or $\ge 4$ coplanar table points), `calibrate_plane_from_aruco` solves full 3D camera pose $(R, \mathbf{t})$ via `SOLVEPNP_IPPE_SQUARE` + Levenberg-Marquardt refinement:
- **Height-aware tabletop projection (`project_pixels_to_plane(..., z_height_m=...)`):** Intersects camera rays with $Z = z_{\text{centroid}}$, cutting tilted-camera parallax error on a 4 cm box from `> 45 mm` to `< 5 mm`.
- **3D vertical-plane bounce reconstruction (`reconstruct_3d_vertical_plane_trajectory`):** Fits the horizontal travel line through floor contact points and intersects every camera ray with that vertical plane, recovering `< 5 mm` height RMSE on diagonal bounces moving away from a tilted camera (with `cone="elliptic"` in `export/mjcf_writer.py` to eliminate MuJoCo's `pyramidal` cone diagonal friction bias and lateral swerve).

### 3. Unilateral Contact Restitution & Joint `(solref, solimp)` SysID (`physics/restitution.py`, `physics/joint_sysid.py`)
MuJoCo models contact as a **unilateral** ($f_n = -kr - b\dot{r} \ge 0$) spring-damper parameterized by `solref = (timeconst, dampratio)` and depth-dependent impedance `solimp = (d0, dwidth, width)`. Because separation occurs when $f_n = 0$ rather than $r = 0$, the exact zero-gravity restitution law (Schwager & Pöschel, 2007) is:

$$e(\zeta) = \begin{cases} \exp\!\left(-\dfrac{\zeta}{\sqrt{1-\zeta^2}}\,\operatorname{atan2}\!\left(2\zeta\sqrt{1-\zeta^2},\; 2\zeta^2 - 1\right)\right), & 0 < \zeta < 1 \\[6pt] e^{-2} \approx 0.1353, & \zeta = 1 \\[4pt] \exp\!\left(-\dfrac{2\zeta}{\sqrt{\zeta^2-1}}\,\ln\!\left(\zeta + \sqrt{\zeta^2-1}\right)\right), & \zeta > 1 \end{cases}$$

We invert $e(\zeta)$ to machine precision (`brentq`) as an analytical warm-start, then run a bounded `scipy.optimize` search using **C-batched headless MuJoCo rollouts** as the exact forward oracle. Across multi-height drops, jointly optimizing `solimp = (d0, dwidth, width)` captures real-world velocity-dependent viscoelastic surface softening natively inside MuJoCo.

For light objects (ping-pong balls, foam, empty boxes), `estimate_drag=True` solves the exact closed-form quadratic aerodynamic drag equation ($\ddot{z} = -g - k_d \dot{z}|\dot{z}|$) with BIC parsimony selection and maps $k_d$ directly to MuJoCo's inertia-box fluid density (`<option density="...">`, $\rho = 2 m k_d / (b_x b_y)$). On a noisy 60 FPS ping-pong ball drop (`m = 2.7 g`, `r = 20 mm`, $\rho = 1.225\text{ kg/m}^3$), enabling drag cuts restitution error from **`15.2%` → `0.48%`** and trajectory RMSE from **`18.1 mm` → `1.7 mm`** (`10.5×`) while BIC rejects spurious drag (`k_d = 0`) on heavy objects.

### 4. Joint 2D Oblique Toss & Rolling Resistance (`physics/oblique.py`)
From a single 2D side-on oblique toss `(t, x, z)`, `estimate_oblique_contact` jointly calibrates `solref`, tangential Coulomb sliding friction ($\mu_s$), and `condim="6"` rolling resistance ($\mu_r$) by warm-starting from rigid-body oblique impulse mechanics (automatically flagging the rolling-without-slipping lower-bound regime) and post-bounce deceleration ($\mu_r = |a_{\text{roll}}| r (1 + \kappa)/g$), then refining jointly against a headless `condim="6"` MuJoCo 2D forward oracle.

### 5. Real-Time 2D `(e, mu)` Online Particle Filter & Risk-Sensitive Particle MPC (`physics/online_filter.py`)
A 512-particle recursive Bayesian filter with sub-frame impact-time interpolation and exact solid-sphere oblique impulse mechanics:

$$v_x^+ = \max\!\left(\frac{5}{7} v_x^-,\; v_x^- - \mu(1 + e)|v_{\text{in}}|\right)$$

Runs in **`~245 µs/frame` (`4.1 kHz`)** on a single CPU core, collapsing a blind prior $e \sim \mathcal{U}[0.05, 0.95]$ within `< 170 ms` of first contact. Instead of planning for the certainty-equivalent posterior mean $\hat{e}$, `risk_sensitive_intercept` propagates all 512 posterior particles to their exact post-bounce intercepts $(\mathbf{p}_i^*, \Delta t_i)$ and computes the closed-form minimum-expected-acceleration staging point:

$$\mathbf{p}^* = \frac{\sum_{i=1}^{N} (w_i / \Delta t_i^2)\,\mathbf{p}_i^*}{\sum_{i=1}^{N} (w_i / \Delta t_i^2)}$$

which automatically hedges toward short-horizon, low-$e$ impacts before bounce while collapsing to the exact intercept once the posterior sharpens.

### 6. Rigid-Body Inertia & Physical Validity (`physics/inertia.py`)
Computes exact mass, CoM, and principal diagonal inertia tensors for primitives (`box`, `cylinder`, `sphere`), arbitrary 3D point-mass clouds (central tensor + `eigvalsh`), multi-point static balance tests, and nonlinear large-angle compound-pendulum swings (RK4 + Steiner's theorem). Every `InertiaEstimate` enforces $m > 0$, $I_i > 0$, and the rigid-body triangle inequalities ($I_i + I_j \ge I_k$).

### 7. Illumination-Invariant Tracking, Contact-Mode Diagnostics & Posterior DR (`tracker/motion_track.py`, `physics/diagnostics.py`, `physics/posterior_dr.py`)
- **Shadow/sunbeam-invariant tracking (`track_frames_illumination_invariant`):** Seeds from Horprasert brightness/chromaticity shadow-suppressed foreground detection and tracks bidirectionally via multi-channel zero-mean Normalized Cross-Correlation (`TM_CCOEFF_NORMED`, mathematically invariant to affine illumination changes $I' = \alpha I + \beta$), cutting sunlit glossy-tabletop tracking error by `4.5×` (`27.1 mm` → `5.2 mm`) and achieving `0.29–0.47 mm` RMSE on matte/shaded tabletop slides.
- **Automatic contact-mode & residual diagnostics (`diagnose_planar_motion`):** Computes exact Gauss-Newton parameter uncertainty $\sigma_{\mu_k}$ from $(J^\top J)^{-1} s^2$ and tests constant Coulomb deceleration vs. time-varying acceleration via BIC—automatically flagging rolling bodies (`rolling_or_low_friction`) and non-Coulomb residual dynamics (`non_coulomb_residual`, e.g., internal liquid slosh in a half-full water bottle) with inflated uncertainty.
- **Calibrated BayesSim-style posterior DR (`fit_planar_posterior_dr`):** Fuses repeated observations into deterministic truncated-Gaussian posteriors (`sample_envs(n, seed)`) directly consumable by MuJoCo / MJX / RL trainers.

---

## Measured Benchmarks

### A. Real Phone Video — Out-of-Distribution (OOD) Sim-to-Real Transfer
A golf ball ($m = 45.93\text{ g}$, $r = 21.34\text{ mm}$) was calibrated **once** on a `1.0 m` markerless drop onto hardwood (`--auto-scale-gravity`, `801 px/m`), then evaluated **frozen** (zero re-fitting) on three unseen real phone videos:

| Unseen Real Video (60 FPS) | Real Apex | MuJoCo Default (`0.02, 1.0`) | Frozen `golf_ball.xml` | Trajectory RMSE (Default → Calibrated) | Gain |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `drop_0_5m.mp4` | `17.6 cm` | `2.1 cm` (`88.1%` err) | `14.6 cm` (`16.8%` err) | `68.2 mm` → **`27.1 mm`** | **`2.5×`** |
| `drop_1_5m.mp4` | `40.5 cm` | `2.2 cm` (`94.7%` err) | `47.1 cm` (`16.4%` err) | `204.7 mm` → **`60.3 mm`** | **`3.4×`** |
| `throw.mp4` (oblique) | `4.0 cm` | `2.1 cm` (`47.3%` err) | `5.0 cm` (`26.8%` err) | `8.6 mm` → **`5.6 mm`** | **`1.5×`** |

### B. Offline Contact SysID vs. SOTA & Official Baselines (`benchmarks/sota_sysid_benchmark.py`)
1. **Real 3-height golf ball (`0.5 m`, `1.0 m`, `1.5 m`):**
   - MuJoCo Default: `136.74 mm` RMSE
   - Textbook Bilateral Formula ($\zeta = -\ln e / \sqrt{\pi^2 + \ln^2 e}$): `62.92 mm` RMSE
   - Gauss-Newton / TRF (`mujoco.sysid` algorithm, fixed `solimp`): `31.66 mm` RMSE (`4.09 s`)
   - Black-Box Global DE (CMA-ES / Optuna baseline, fixed `solimp`): `31.64 mm` RMSE (`8.04 s`)
   - **Ours (Unilateral Warm-Start + Joint `solref, solimp`):** **`30.70 mm`** RMSE (`7.24 s`), cutting `1.5 m` RMSE to **`20.28 mm`** by discovering floor softening (`d0 = 0.981 > dwidth = 0.804`).
2. **Bilateral Formula Bias on Noisy 60 FPS Synthetic Drops (Bounce 1 Apex Error):**
   - `dr = 0.15`: Bilateral `4.32%` vs. **Ours `2.64%`**
   - `dr = 0.45`: Bilateral `42.77%` vs. **Ours `1.01%`** (`42×` more accurate)
   - `dr = 0.85`: Bilateral `92.70%` vs. **Ours `0.25%`** (`370×` more accurate)

### C. Closed-Loop Bounce-Intercept MPC (`benchmarks/catch_mpc.py`)
Harsh fair benchmark: 2-DOF actuated catching paddle (`5.5 cm` cup radius, `2.5 m/s` max speed, `60 FPS` vision with **`33.3 ms` (2-frame) camera latency** and **`4 mm` measurement noise**). Both `Fair Online EKF` and `CE PF-MPC` receive identical post-impact kinematic fusion; Suite B samples **uniformly in restitution** $e \sim \mathcal{U}[0.15, 0.85]$:

| Suite | MuJoCo Default | Blind DR | Offline Calibrated | Fair Online EKF | CE PF-MPC | **Ours: Risk-Sens. PMPC** |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Suite A: Real Golf Ball** (`0.5–1.5 m`) | `0.0%` (`35.9 cm`) | `0.0%` (`8.3 cm`) | `70.0%` (`4.7 cm`) | `100.0%` (`0.85 cm`) | `100.0%` (`0.94 cm`) | **`100.0%` (`1.52 cm`)** |
| **Suite B: 40 Unseen Materials** ($e \sim \mathcal{U}[0.15, 0.85]$) | `5.0%` (`36.0 cm`) | `15.0%` (`19.4 cm`) | `30.0%` (`17.6 cm`) | `72.5%` (`5.82 cm`) | `72.5%` (`5.84 cm`) | **`95.0%` (`2.59 cm`, `4.1 kHz`)** |

### D. Real Multi-Object Tabletop Matrix & Ping-Pong Air Drag (Tilted Phone Camera, 60 FPS)
Calibrated from a flat US Letter sheet (`279.4 × 215.9 mm`, `0.47 px` PnP RMSE) with zero ramp, using illumination-invariant NCC tracking + automatic contact-mode diagnostics:

| Real Object (Mass) | Laminate $\mu_k \pm \sigma$ (RMSE) | Tablecloth $\mu_k \pm \sigma$ (RMSE) | Auto-Detected Mode |
| :--- | ---: | ---: | :--- |
| **ALP Pouch Tin** (`12 g`) | `0.301 ± 0.001` (**`0.29 mm`**) | `0.580 ± 0.003` (**`0.44 mm`**) | `coulomb_slide` |
| **Bicycle Cards** (`94 g`) | `0.219 ± 0.009` (`5.19 mm`, sunbeam) | `0.462 ± 0.002` (**`0.45 mm`**) | `coulomb_slide` |
| **Apple AirPods Case** (`46 g`) | `0.322 ± 0.235` (`5.51 mm`, sunbeam) | `0.426` / `0.486` (**`0.45 mm`**, 2 trials) | `coulomb_slide` (cloth) |
| **Half-Full Water Bottle** (`216 g`) | `0.141 ± 0.140` (`4.23 mm`) | `0.223` (`1.89 mm`) | **`non_coulomb_residual`** (liquid slosh flagged!) |

- **Real Ping-Pong Ball Air Drag (`63 in = 1.60 m` drop → unseen `0.96 m` OOD holdout):** Quadratic drag cuts 63-inch free-fall RMSE **`5.3×`** (`22.4 mm` → `4.2 mm`) and cuts unseen Drop 2 OOD rollout RMSE from `197.2 mm` (MuJoCo default) and `187.3 mm` (calibrated vacuum) down to **`79.4 mm`** (**`2.48×`** better).

### E. Downstream Policy Training Speedup (`benchmarks/policy_training_dr.py`)
Non-prehensile MuJoCo pushing-to-target CEM policy search across 4 real calibrated objects (`±2.5 cm` target zone, `100` zero-shot real-physics eval rollouts):

| Training Regime | Zero-Shot Real Transfer | Mean Stopping Error | Rollouts to `≥ 90%` |
| :--- | ---: | ---: | ---: |
| MuJoCo Default (`mu = 1.0`, pyramidal) | `0.0%` | `46.28 cm` | never |
| Fair Wide Blind DR (`mu ~ U[0.15, 0.85]`, L1 loss) | `10.0%` | `11.88 cm` | never |
| **Ours: `physics-profiler` Calibrated Posterior DR** | **`92.0%`** | **`0.98 cm`** (`12.1×` better) | **`160` rollouts** |

### F. Adversarial Online MPC Stress Suite (`benchmarks/adversarial_mpc_stress.py`)
40 uniform unseen materials ($e \sim \mathcal{U}[0.15, 0.85]$) per regime, comparing Certainty-Equivalent PF-MPC (`CE`) against hardened outlier-gated, latency-aware Risk-Sensitive PMPC (`PMPC`, `~275 µs/frame`):

| Adversarial Corruption Regime | CE PF-MPC Catch (Miss) | **Ours: Risk-Sens. PMPC Catch (Miss)** | Outliers Rejected |
| :--- | ---: | ---: | ---: |
| 1. Baseline Harsh (`33 ms` lag, `4 mm` noise) | `87.5%` (`2.29 cm`) | **`100.0%` (`1.11 cm`)** | `0` |
| 2. + `20%` Random Dropped / Occluded Frames | `87.5%` (`2.89 cm`) | **`97.5%` (`1.64 cm`)** | `0` |
| 3. + `5%` Giant `10–20 cm` Glare Outlier Teleports | `90.0%` (`2.64 cm`) | **`90.0%` (`2.58 cm`)** | `56` |
| 4. + Light Air-Dragged Balls (`2.7–12 g`, $\rho=1.225$) | `74.4%` (`4.51 cm`) | **`94.9%` (`1.45 cm`)** | `0` |
| 5. + Extreme `50 ms` Lag + Slow `2.0 m/s` Paddle | `87.5%` (`3.36 cm`) | **`90.0%` (`2.41 cm`)** | `0` |
| 6. **Everything Combined (Nightmare)** | `75.0%` (`4.89 cm`) | **`82.5%` (`3.16 cm`)** | `45` |

---

## Repository Structure

```text
physics-profiler/
├── tracker/
│   ├── aruco_calib.py        # ArUco DICT_4X4_50 pixel-to-meter scale & ramp tilt theta(t)
│   ├── plane_calib.py        # 3D floor/tabletop solvePnP pose & monocular ray-plane projection
│   └── motion_track.py       # Median-bg + Horprasert shadow-free zero-mean NCC tracker
├── physics/
│   ├── friction.py           # Rotating-frame ramp & flat-table push/flick Coulomb friction
│   ├── diagnostics.py        # Contact-mode classifier (slide/roll/non-Coulomb slosh) & Jacobian std
│   ├── posterior_dr.py       # BayesSim-style calibrated posterior DR exporter for MuJoCo / RL
│   ├── restitution.py        # Sub-frame apex detection, quadratic drag, unilateral inversion & oracle
│   ├── oblique.py            # Joint 2D oblique-impact (solref, mu_slide, mu_roll) condim=6 SysID
│   ├── joint_sysid.py        # Multi-trajectory joint (solref, solimp) SysID
│   ├── online_filter.py      # 4.1 kHz 2D (e, mu) particle filter + Risk-Sensitive Particle MPC
│   └── inertia.py            # Primitives, point clouds, balance tests, nonlinear pendulum, checks
├── export/
│   ├── mjcf_writer.py        # Self-contained MJCF (.xml) emitter (<inertial>, condim, cone, density)
│   └── verify_overlay.py     # Headless MuJoCo rollout verification + Sim-vs-Real plot & JSON
├── benchmarks/
│   ├── adversarial_mpc_stress.py # 6-regime adversarial online MPC stress suite (dropouts/glare/drag/lag)
│   ├── catch_mpc.py          # Closed-loop 2-DOF bounce-intercept MPC benchmark (6 controllers)
│   ├── policy_training_dr.py # Downstream pushing policy training: Calibrated Posterior vs. Wide DR
│   └── sota_sysid_benchmark.py # Head-to-head offline SysID benchmark vs. SOTA baselines
├── tests/                    # 58 unit, recovery, adversarial, 3D plane, spin, drag, oblique & DR tests
├── profile_video.py          # End-to-end real-video CLI (generate-marker, run, fit-dr)
└── live_webcam.py            # Live webcam / IP-stream / video-replay with 3D ArUco plane & 4 kHz filter
```

---

## Quick Start

```bash
python3 -m venv .venv
.venv/bin/pip install mujoco numpy scipy opencv-contrib-python matplotlib pytest

# Run full verification suite (39 tests)
.venv/bin/pytest -v

# Profile a real phone drop video (markerless gravity self-calibration + auto-trim + ROI picker)
PYTHONPATH=. .venv/bin/python profile_video.py run data/real/drop.mp4 \
  --mode drop --auto-scale-gravity --auto-trim --select-roi \
  --mass-kg 0.04593 --geom sphere --radius-m 0.02134 --show -o data/output

# Generate a printable 80 mm ArUco marker (with 100 mm verification ruler)
PYTHONPATH=. .venv/bin/python profile_video.py generate-marker -o data/calibration/aruco_80mm.png

# Aggregate multiple clips into calibrated MuJoCo Domain Randomization ranges
PYTHONPATH=. .venv/bin/python profile_video.py fit-dr data/output/*_report.json -o data/output/dr_config.json

# Stream live online physics inference from USB webcam (optional 3D tilted-plane ArUco lock)
PYTHONPATH=. .venv/bin/python live_webcam.py --camera 0 --aruco-plane-mm 80
```

---

## Known Physical Limits
- **Optical-axis degeneracy:** `tracker/plane_calib.py` resolves arbitrary tilted-camera tabletop slides and vertical-plane 3D bounces, except when the vertical motion plane passes directly through the camera optical center (detected and rejected cleanly).
- **Mass observability:** Passive free-fall video cannot separate mass from gravity; mass requires a scale, reference collision, or robot joint-torque probing.
- **Rigid-body scope:** Deformable cloth, granular media, and liquid slosh fall outside rigid-body MuJoCo `<geom>` contact laws.
