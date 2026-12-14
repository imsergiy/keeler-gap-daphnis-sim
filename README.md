# Keeler Gap Simulation (Daphnis Edge Waves)

3D collisional, self-gravitating GPU N-body simulations of Saturn's Keeler Gap edges perturbed by Daphnis. The simulator answers three Cassini observational questions (`PIA08319` and `Daphnis_edge_wave_shadows` / `PIA11654`) and isolates how **self-gravity** and **particle size** govern each process:

1. **Semimajor-axis pullback:** Why the ring edge shifts farther from Daphnis over several orbits downstream.
2. **Bright wavy edges:** Why the disturbed edge band appears brighter than the adjacent A ring under both moderate and grazing sunlight.
3. **Vertical splashing and shadows:** Why the wavy edges rise ~0.5–1.5 km above the flat ring plane, cast equinox shadows, and damp downstream.

![Cassini Observations vs 3D Ray-Traced Simulations](figures/fig1_cassini_comparison.png)

---

## Physical Model & Numerical Method

Every simulation integrates 0.6M–3.1M 3D hard-sphere particles directly in Daphnis's rotating Hill frame (`x < 0` inner A-ring edge streaming downstream in `+y` with zero azimuthal-periodicity approximations):

- **Exact Symplectic Hill Integrator (`src/sim_types.hpp`):** Rein & Tremaine (2011) Symplectic Epicycle Integrator (SEI) integrates Coriolis and tidal terms analytically to machine precision (`|ΔX| = 2.5e-10 m` and `|ΔE/E| = 2.3e-14` over 100 orbits), ensuring zero secular drift in semimajor axis.
- **Exact 3D Daphnis Gravity (`src/main.hip`):** Full 3D point-mass force along Daphnis's circular, inclined (`i = 0.0036°`, `Z_d = 8.58 km`), or eccentric+inclined (`e = 3.31e-5`, `a0*e = 4.52 km`) Hill orbit — capturing the 11.5% nonlinear enhancement at `b = 4.3 r_H` over the linear Goldreich-Tremaine impulse approximation.
- **3D Hard-Sphere Collisions (`src/collisions.hpp`):** Uniform 2D spatial hash grid with quadratic time-of-impact detection (preventing fast-particle tunneling) and the Bridges et al. (1984) frosty-ice normal restitution law `ε_n(v_n) = min(1, (v_n / 0.0077 cm/s)^-0.234)`. Logs local collisional angular momentum flux and vertical kinetic energy exchange `dE_z/dt`.
- **3D Open-Boundary PPPM Self-Gravity (`src/pppm_gravity.hpp`):** Splits `1/r = erf(r/(√2 σ))/r + erfc(r/(√2 σ))/r`. Long-range forces use 2× zero-padded 3D `hipFFT` on `ρ - ρ_slab` with Hockney-Eastwood CIC deconvolution and 4th-order central differences, plus an exact precomputed semi-infinite A-ring slab force table (zero spurious forces at artificial box boundaries). Short-range forces use exact pairwise `1/r²` over cell-sorted `float4` buffers. Symplectic r-RESPA multi-time-stepping (`sg_stride = 4`, `dt_sg = T/125 << 1/Ω`) accelerates self-gravity ~7× without accuracy loss.
- **Equilibrated Live Inflow (`src/shearing_box.hpp`):** Pre-equilibrates a Wisdom-Tremaine shearing-periodic box with identical collisions and exact sheared-coordinate FFT gravity, then continuously feeds mature ring material (with self-gravity wakes at ~27°–30° pitch angle) across the upstream inlet.
- **3D Particle-Level Ray Tracing (`src/diagnostics.hpp`):** Traces rays through the actual 3D sphere population on the GPU (Lommel-Seeliger icy-regolith reflectance + binary shadow rays including Daphnis itself) to compute photometric optical depth `τ_phot`, sunlit fraction, moderate-Sun `I/F` (`B' = 15°`), and grazing equinox shadow maps (`B' = 2°–6°`).

---

## Verification Suite (`tests/test_physics.hip`)

All 6 GPU verification tests pass before production runs:

| Test | Verification Target | Measured Result |
|---|---|---|
| Test 1: SEI 100-orbit drift | Zero secular semimajor-axis & Jacobi drift | `|ΔX| = 2.55e-10 m`, `|ΔE/E| = 2.31e-14` |
| Test 2: Daphnis flyby | Linear GT (`b=200 km`) & nonlinear Jacobi (`b=21 km`) | Linear `0.10%` err; Jacobi `119.45 m` vs `119.45 m` (`0.00%` err) |
| Test 3: Hard-sphere collisions | Bridges law (`ε(1 cm/s)=0.320`) & momentum | `ε = 0.3202`, `5752` hits, `|Δp|/p = 3.2e-3` |
| Test 4: 3D Open PPPM vs `O(N²)` | Exact direct-sum gravity across 4,096 particles | Relative RMS force error **`0.68%`** |
| Test 4b: Semi-infinite slab | Exact `-2πGΣ(1/2 + arctan(d/z)/π)` & zero `a_y` | Vertical error **`0.69%`**, `|a_y/a_z| = 9.3e-4` |
| Test 5: Saturn A-ring shearing box | Spontaneous self-gravity wakes (`R=2m`, `ρ=320`, `τ=0.5`) | SG OFF: `c_z/c_r=0.68`, `τ_phot=0.554`; SG ON: `Q=1.63–2.04`, pitch `27–30°`, `τ_phot=0.414–0.440` |

![Shearing Box Self-Gravity Wakes Validation](figures/fig5_shearing_box_wakes.png)

---

## Simulation Matrix & Results (15 Production Runs, 57.2 min GPU Runtime)

Two complementary tiers were executed on an AMD Radeon 8060S (`gfx1151`, ROCm 7.1):
- **Tier A (Unscaled 1:1 Keeler Gap):** `b = 21 km` (5.25 orbits, `A1–A7`) and `b = 17.5 km` (10.3 orbits, `A8–A9`), matching Cassini km scales directly (`Σ = 350 kg/m²`, `τ = 0.50`).
- **Tier B (Self-Gravity-Wake-Resolved Meter Scale):** `b = 1.5 km ≈ 20 λ_cr` with exact dimensionless moonlet scaling (`A_r/b = 0.083`, `Z_d/b = 0.409`) and real porous ice particles (`R = 1.2–4.8 m`, `ρ_p = 330 kg/m³`, `r_h* = 0.80`, `λ_cr = 62–124 m`).

| Run | `b` (km) | SG | `Z_d` (m) | `R` (m) | `N` | End Pullback `Δa` (m) | `Δa/b` (%) | Crest `I/F` (`15°`) | Peak `I/F` (`15°`) | Peak `I/F` (Eq.) | Peak `z₉₉` (m) | `τ_damp` (orb) |
|---|---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `A1_base_incl_sg` | 21.0 | ON | 8577 | 25 | 2.45M | 757 | 3.60% | 1.37× | 1.47× | 15.8× | 479 | — |
| `A2_coplanar_sg` | 21.0 | ON | 0 | 25 | 2.45M | 810 | 3.86% | 1.36× | 1.45× | 10.7× | 366 | — |
| `A3_incl_nosg` | 21.0 | OFF | 8577 | 25 | 2.46M | 732 | 3.49% | 1.38× | 1.47× | 15.7× | 487 | — |
| `A4_coplanar_nosg` | 21.0 | OFF | 0 | 25 | 2.45M | 808 | 3.85% | 1.37× | 1.46× | 10.6× | 387 | — |
| `A5_largeR_sg` | 21.0 | ON | 8577 | 50 | 0.61M | 449 | 2.14% | 1.41× | 1.58× | 14.8× | 506 | — |
| `A6_poly_sg` | 21.0 | ON | 8577 | 15–60 (`q=3`) | 2.32M | 543 | 2.59% | 1.41× | 1.50× | 15.8× | 588 | — |
| `A7_ecc_incl_sg` | 21.0 | ON | 8577 (`e`) | 25 | 2.45M | 775 | 3.69% | 1.43× | 1.52× | 21.2× | 644 | — |
| `A8_long_10orb_sg` | 17.5 | ON | 8577 | 40 | 1.70M | **1184** | **6.77%** | 1.43× | 1.55× | 10.6× | **753** | **10.5** |
| `A9_long_10orb_copl_sg` | 17.5 | ON | 0 | 40 | 1.69M | **1412** | **8.07%** | 1.47× | 1.59× | 14.3× | **574** | **6.1** |
| `B1_wake_incl_sg` | 1.5 | ON | 613 | 2.2 | 1.61M | 21.9 | 1.46% | **1.55×** | **1.73×** | 8.5× | 42.2 | — |
| `B2_wake_incl_nosg` | 1.5 | OFF | 613 | 2.2 | 1.61M | 36.3 | 2.42% | 1.43× | 1.55× | 8.9× | 39.8 | — |
| `B3_wake_copl_sg` | 1.5 | ON | 0 | 2.2 | 1.61M | 20.3 | 1.35% | **1.57×** | **1.76×** | 6.6× | 37.7 | — |
| `B4_smallR_sg` | 1.5 | ON | 613 | 1.6 | 3.07M | 39.8 | 2.65% | 1.52× | 1.64× | 8.0× | 39.1 | — |
| `B5_largeR_sg` | 1.5 | ON | 613 | 3.2 | 0.76M | -6.0 | -0.40% | 1.58× | 1.79× | 8.5× | 40.2 | — |
| `B6_poly_sg` | 1.5 | ON | 613 | 1.2–4.8 (`q=3`) | 1.83M | -27.0 | -1.80% | **1.61×** | **1.73×** | 8.2× | **64.3** | — |

---

## Key Scientific Findings

### 1. Semimajor-Axis Pullback
![Question 1: Semimajor-Axis Pullback](figures/fig2_q1_pullback.png)
- **Why it happens:** Collisionless Jacobi conservation accounts for only `0.12 km` (`b = 21 km`) to `0.29 km` (`b = 17.5 km`) of semimajor-axis shift. Actual pullback reaches **`0.76–1.41 km` (5–7× larger)** in `A1`/`A8`/`A9` (and extrapolates to ~2 km at real meter particle sizes) through two coupled collisional effects: (a) **asymmetric edge collisions**, where inner-edge particles swinging inward into the ring collide with faster-orbiting background particles and lose angular momentum (`ΔX < 0`, away from Daphnis) while having no particles on the empty gap side to push them back; and (b) **shear reversal and angular momentum luminosity reversal** inside streamline-crossing crests (`∂v_y/∂x` changes sign, driving a deep `-0.48 kg/s²` negative flux spike at Orbit 2.8 in `A8` — negative diffusion).
- **Gravity & particle-size dependence:** Pullback is a tug-of-war between moonlet-driven negative diffusion and outward viscous spreading back into the gap. Larger particles weaken pullback dramatically (`A1` `R=25m`: `3.60%` vs `A5` `R=50m`: `2.14%`) because nonlocal collisional viscosity scales as `ν_coll ∝ Ω R² τ`. In wake-resolved Tier B, self-gravity adds gravitational wake viscosity `ν_grav ∝ G² Σ² / Ω³` (`B2` SG OFF `2.42%` → `B1` SG ON `1.46%` → `B5` `R=3.2m`, `Σ=704` `-0.40%`), confirming why Saturn's real Keeler Gap stays sharply confined only when `R_eff ~ 1–2 m` (`Σ ≈ 35 g/cm²`, `B4`: `+2.65%`).

### 2. Why the Wavy Edges Appear Brighter
![Question 2: Wavy Edge Brightening](figures/fig3_q2_brightness.png)
Three distinct physical mechanisms combine across viewing geometries:
1. **Self-gravity wake disruption (dominant gravity effect at moderate Sun, `PIA08319`):** In the unperturbed outer A ring (`B1`), self-gravity wakes clump particles into dense filaments separated by clear inter-wake gaps, darkening the background ring (`τ_phot_bg = 0.397` vs `0.527` with SG OFF, `-25%`). Daphnis's perturbation heats the edge (`Q >> 10`) and shreds those wakes into a uniform cloud, boosting crest-to-background moderate-Sun reflectance from `1.43×` (`B2`, SG OFF) to **`1.55–1.61×`** (`B1`/`B6`, SG ON; 95th-percentile peaks **`1.73–1.79×`**).
2. **Streamline density compression:** Converging streamlines pile mass into the wave crests, roughly doubling peak dynamical optical depth (`τ_dyn ~ 0.50 → 0.97–1.07`).
3. **3D vertical inflation, de-shadowing, and grazing wall illumination (dominant at equinox, `Daphnis_edge_wave_shadows`):** Puffing the ring vertically increases the directly sunlit particle fraction by `+16% to +23%` at `B' = 15°`. Near equinox (`B' = 2°`), vertically splashed crests intercept grazing sunlight nearly face-on while the flat background ring receives `∝ sin B'`, producing **`10–21×`** peak brightness contrast immediately sunward of each shadow.

### 3. Vertical Splashing, Shadow Extent, and Damping Rate
![Question 3: Vertical Splashing and Damping](figures/fig4_q3_vertical_splashing.png)
- **Why vertical splashing reaches 0.5–1.5 km:** Both mechanisms act in concert and are quantitatively separated by our inclined vs. coplanar pairs (`A1/A2`, `A8/A9`, `B1/B3`). Even with **zero Daphnis inclination** (`A9`, `Z_d = 0`), streamline-crossing collisions at Orbits 1.5 and 2.7 inject massive positive vertical power (`dE_z/dt ≈ +97 W/bin`), launching particles from a 45 m disk to **`z_99 = 574 m`**. Adding Daphnis's real inclination (`i = 0.0036°`, `Z_d = 8.58 km`) raises immediate Crest 1 vertical waves and boosts peaks to **`753 m`** (`A8`, `b = 17.5 km`) and **`644 m`** (`A7`, eccentric `b = 21 km`).
- **Why it damps at the observed rate:** Once streamline compression relaxes after Crest 3, `dE_z/dt` turns strongly negative (`-25 W/bin`) as inelastic Bridges collisions (`ε_n ≈ 0.15–0.25` at `0.1–0.3 m/s`) remove vertical energy twice per orbit at midplane crossings. Pure collisional splashing (`A9`) damps exponentially with **`τ_damp = 6.1 orbits`**, whereas inclined waves (`A8`) damp more slowly (**`τ_damp = 10.5 orbits`**) because coherent in-phase vertical motion reduces relative neighbor impact speeds `Δv_z` compared to incoherent splashing.
- **Gravity & particle-size dependence:** Disk vertical self-gravity (`-2πGΣ`) strengthens midplane restoring force and boosts collision rates, slightly lowering peak heights (`A1` `479 m` vs `A3` `487 m`; `A2` `366 m` vs `A4` `387 m`). Polydisperse size distributions (`q = 3`, 64:1 mass ratio) dramatically increase shadow heights via collisional energy equipartition: small particles acquire **`1.13×`** (`A6`) to **`1.29×`** (`B6`) higher RMS scale heights than large particles, boosting `z_99` by **`+23%`** (`A6`: `588 m` vs `A1`: `479 m`) and **`+52%`** (`B6`: `64.3 m` vs `B1`: `42.2 m`) while small particles dominate optical depth and shadow opacity.

---

## Building and Running

Requires ROCm / HIP (`hipcc` and `libhipfft-dev`) and Python 3.10+ (`numpy`, `scipy`, `matplotlib`, `pillow`).

```bash
# Build simulator and physics test suite (adjust GPU_ARCH for your AMD GPU)
make all GPU_ARCH=gfx1151

# Run all 6 GPU physics verification tests (~10s)
make test

# Run the complete 15-run Tier A + Tier B suite (~57 min on Radeon 8060S)
./scripts/run_suite.sh ./build/keeler_sim results

# Analyze outputs and regenerate all figures
python3 scripts/analyze.py --results results --figures figures
```

### Repository Structure
- `src/sim_types.hpp` — Physical constants, `SimConfig`, SoA arrays, Bridges (1984) restitution, Rein & Tremaine (2011) SEI Hill integrator.
- `src/spatial_grid.hpp` — Pure-HIP 2D uniform spatial hash grid with two-level prefix scan.
- `src/collisions.hpp` — 3D hard-sphere collision solver with quadratic TOI detection, exact pairwise impulses, and flux/`dE_z` diagnostics.
- `src/pppm_gravity.hpp` — 3D open-boundary PPPM self-gravity (`hipFFT` + Hockney-Eastwood CIC deconvolution + analytic semi-infinite slab + sorted `float4` short-range PP).
- `src/shearing_box.hpp` — Wisdom-Tremaine shearing-periodic pre-equilibration box with exact sheared-coordinate FFT gravity.
- `src/diagnostics.hpp` — Eulerian 2D field accumulators and GPU 3D particle-level Lommel-Seeliger ray tracer.
- `src/main.hip` — CLI driver, live equilibrated inlet feeder, symplectic r-RESPA loop, and profile/JSON output.
- `tests/test_physics.hip` — 6 automated GPU physics unit tests.
- `scripts/run_suite.sh` & `scripts/analyze.py` — Reproducible experiment runner and plotting/analysis pipeline.
- `results/` & `figures/` — Summary JSONs, downstream CSV profiles, `metrics_table.json`, and publication PNG figures.
