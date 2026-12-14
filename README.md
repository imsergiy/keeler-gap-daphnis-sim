# Keeler Gap Simulation (Daphnis Edge Waves)

3D collisional, self-gravitating GPU N-body simulations of Saturn's Keeler Gap edges perturbed by Daphnis. The simulator answers three Cassini observational questions (`PIA08319` and `Daphnis_edge_wave_shadows` / `PIA11654`) and isolates how **self-gravity** and **particle size** govern each process:

1. **Semimajor-axis pullback:** Why the ring edge shifts farther from Daphnis over several orbits downstream.
2. **Bright wavy edges:** Why the disturbed edge band appears brighter than the adjacent A ring under both moderate and grazing sunlight.
3. **Vertical splashing and shadows:** Why the wavy edges rise ~0.5–1.5 km above the flat ring plane, cast equinox shadows, and damp downstream.

![Cassini Observations vs 3D Ray-Traced Simulations](figures/fig1_cassini_comparison.png)

---

## Physical Model & Numerical Method

Every simulation integrates 0.77M–2.84M 3D hard-sphere particles directly in Daphnis's rotating Hill frame (`x < 0` inner A-ring edge streaming downstream in `+y` with zero azimuthal-periodicity approximations):

- **Exact Symplectic Hill Integrator (`src/sim_types.hpp`):** Rein & Tremaine (2011) Symplectic Epicycle Integrator (SEI) integrates Coriolis and tidal terms analytically to machine precision (`|ΔX| = 2.55e-10 m`, `|ΔE/E| = 2.31e-14` over 100 orbits), guaranteeing zero secular drift in semimajor axis.
- **Exact 3D Daphnis Gravity & Infinite-Approach Upstream Inflow (`src/upstream_inflow.hpp`, `src/main.hip`):** Full 3D point-mass force along Daphnis's circular or inclined (`i = 0.0036°`, `Z_d = 8.58 km`) Hill orbit. To avoid artificial truncation of Daphnis's upstream gravity at `y_min = -4b`, `UpstreamInflowTable` pre-integrates exact collisionless orbits from `-45b` to `-4b` across impact parameter `b` and moonlet orbital phase, entering particles with true infinite-approach Jacobi energy (`0.00%` flyby shift error).
- **3D Hard-Sphere Collisions (`src/collisions.hpp`):** Pure-HIP 2D uniform spatial hash grid with quadratic time-of-impact look-ahead detection and the Bridges et al. (1984) frosty-ice restitution law `ε_n(v_n) = min(1, (v_n / 0.0077 cm/s)^-0.234)`. Pairwise impulses conserve linear momentum to machine precision (`|Δp|/p = 3.82e-17`) and log local collisional angular momentum flux and vertical kinetic energy exchange `dE_z/dt`.
- **3D Open-Boundary PPPM Self-Gravity (`src/pppm_gravity.hpp`):** Splits `1/r = erf(r/(√2 σ))/r + erfc(r/(√2 σ))/r`. Long-range forces use 2× zero-padded 3D `hipFFT` on `ρ - ρ_slab` with Hockney-Eastwood CIC deconvolution and 4th-order central differences, plus an exact analytic semi-infinite A-ring slab force table matched to `[y_min, y_max]`. Short-range forces use exact pairwise `1/r²` over cell-sorted `float4` buffers. Symplectic r-RESPA multi-time-stepping (`sg_stride = 4`, `dt_sg = T/112–T/150 << 1/Ω`) accelerates self-gravity ~7× without accuracy loss.
- **Equilibrated Shearing-Box Inflow (`src/shearing_box.hpp`):** Pre-equilibrates a Wisdom-Tremaine shearing-periodic box with identical collisions and exact sheared-coordinate FFT gravity to set initial velocity dispersions and vertical thickness, then feeds steady-state ring material across the upstream inlet while self-gravity wakes dynamically develop inside the streaming domain.
- **3D Particle-Level GPU Ray Tracing (`src/diagnostics.hpp`):** Traces `32 spp` rays directly through the 3D sphere population on the GPU (Lommel-Seeliger icy-regolith reflectance + binary shadow rays including Daphnis itself) to measure photometric optical depth `τ_phot`, sunlit fraction, moderate-Sun reflectance (`B' = 15°`), and grazing equinox shadow maps (`B' = 2°` and `B' = 6°`).

---

## Verification Suite (`tests/test_physics.hip`)

All 7 GPU physics verification tests pass on AMD Radeon 8060S (`gfx1151`, ROCm 7.1):

| Test | Verification Target | Measured Result |
|---|---|---|
| Test 1: SEI 100-orbit drift | Zero secular semimajor-axis & Jacobi drift | `|ΔX| = 2.55e-10 m`, `|ΔE/E| = 2.31e-14` |
| Test 2a: Daphnis flyby | Linear GT (`b=200 km`) & nonlinear Jacobi (`b=17.5 km`) | Linear `0.02%` err; Jacobi `360.47 m` vs `360.47 m` (`0.00%` err) |
| Test 2b: Upstream inflow table | `-45b -> -4b` inflow matches full symmetric flyby | `360.47 m` vs `360.47 m` (`0.00%` err; unperturbed inlet gave `654.9 m`) |
| Test 3: Polydisperse collisions | Bridges law (`ε(1 cm/s)=0.320`) & exact momentum | `ε = 0.3202`, `13,297` hits, `|Δp|/p = 3.82e-17` |
| Test 4a: 3D Open PPPM vs `O(N²)` | Exact direct-sum gravity across 4,096 particles | Relative RMS force error **`0.68%`** |
| Test 4b: Off-center slab completion | Analytic semi-infinite slab at `y = +650 m` | Vertical error **`0.16%`**, `|a_y/a_z| = 6.46e-5` |
| Test 5: Saturn A-ring shearing box | Spontaneous self-gravity wakes (`R=2m`, `ρ=320`, `τ=0.5`) | SG OFF: `c_z/c_r=0.68`, `τ_phot=0.561`; SG ON: `Q=1.71`, pitch `25.1°`, `τ_phot=0.434` |

![Shearing Box Self-Gravity Wakes Validation](figures/fig5_shearing_box_wakes.png)

---

## Production Simulation Matrix (10 Runs + 2 Validation Boxes, 53.7 min GPU Integration / 56.4 min Total)

Two complementary tiers were executed on an AMD Radeon 8060S (`gfx1151`):
- **Tier A (Unscaled 1:1 Keeler Gap):** `A1–A5` at `b = 17.5 km` (35 km Keeler Gap width, 10.2 orbits downstream, flushed 11.0 integer orbits) and `A6` at `b = 21.0 km` (42 km width, 5.25 orbits), matching Cassini km scales directly (`Σ = 350 kg/m²`, `τ = 0.50`).
- **Tier B (Self-Gravity-Wake-Resolved Meter Scale):** `B1–B4` at `b = 1.5 km ≈ 14–23 λ_cr` with exact dimensionless moonlet scaling (`A_r/b = 0.083`, `Z_d/b = 0.409`) and real porous ice particles (`R = 1.3–5.2 m`, `ρ_p = 330 kg/m³`, `r_h* = 0.80`, `λ_cr = 66–109 m`).

All pullback values are averaged over an exact `2.00`-orbit integer wave-cycle window `[max_orb - 2.15, max_orb - 0.15]` directly against `-b_edge` (zero upstream potential-well subtraction and zero wave-phase bias); all brightness ratios use density-defined crest masks (`τ_dyn >= 0.65`) on `32 spp` images (zero Monte Carlo selection bias):

| Run | `b` (km) | SG | `Z_d` (m) | `R` (m) | `N` | Edge Pullback `τ=0.25` (m / `%b`) | Fringe `p98` (m) | Crest `I/F` (`15°`) | Wake `τ_p/τ_d` (bg) | Peak `I/F` (Eq.) | Peak `z₉₉` (m) | `τ_damp` (orb) |
|---|---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `A1_incl_sg_10orb` | 17.5 | ON | 8577 | 35.0 | 2.28M | **1165** (`6.7%`) | +630 | **1.22×** | 1.01 | **22.2×** | **865** | **8.8** |
| `A2_copl_sg_10orb` | 17.5 | ON | 0 | 35.0 | 2.27M | **1376** (`7.9%`) | +834 | **1.38×** | 0.94 | **11.8×** | **633** | **5.6** |
| `A3_incl_nosg_10orb` | 17.5 | OFF | 8577 | 35.0 | 2.27M | **1095** (`6.3%`) | +593 | **1.22×** | 1.01 | **19.8×** | **877** | **8.3** |
| `A4_largeR_sg_10orb` | 17.5 | ON | 8577 | 60.0 | 0.77M | **672** (`3.8%`) | +57 | **1.27×** | 1.03 | **15.0×** | **904** | **9.0** |
| `A5_poly_sg_10orb` | 17.5 | ON | 8577 | 20–80 (`q=3`) | 2.38M | **964** (`5.5%`) | +64 | **1.26×** | 1.01 | **17.5×** | **1077** | **9.0** |
| `A6_b21_incl_sg` | 21.0 | ON | 8577 | 25.0 | 2.59M | **512** (`2.4%`) | +189 | **1.14×** | 1.04 | **13.6×** | **558** | — |
| `B1_wake_incl_sg` | 1.5 | ON | 613 | 2.2 | 1.70M | **35.0** (`2.3%`) | -36.9 | **1.21×** | **0.78** | **6.4×** | 40.6 | — |
| `B2_wake_incl_nosg` | 1.5 | OFF | 613 | 2.2 | 1.71M | **26.0** (`1.7%`) | -9.1 | **1.20×** | 1.01 | **7.1×** | 47.3 | — |
| `B3_wake_smallR_sg` | 1.5 | ON | 613 | 1.7 | 2.84M | **55.7** (`3.7%`) | -7.3 | **1.18×** | **0.80** | **6.1×** | 40.5 | — |
| `B4_wake_poly_sg` | 1.5 | ON | 613 | 1.3–5.2 (`q=3`) | 1.65M | **20.6** (`1.4%`) | -95.7 | **1.24×** | **0.75** | **5.6×** | **69.8** | — |

---

## Key Scientific Findings

### 1. Semimajor-Axis Pullback
![Question 1: Semimajor-Axis Pullback](figures/fig2_q1_pullback.png)
- **Why it happens:** Exact collisionless Jacobi conservation accounts for only `0.36 km` (`2.06% of b`) at `b = 17.5 km` and `0.12 km` (`0.57% of b`) at `b = 21.0 km`. The dense ring edge (`τ = 0.25` contour) pulls back **`1.17–1.38 km` (`6.7–7.9% of b`)** in `A1`/`A2` (and **`0.51 km`, `2.4% of b`** in `A6` at `b = 21 km`) — **3.2×–4.3× beyond the collisionless limit** — driven by (a) **shear reversal and angular momentum luminosity reversal ("negative diffusion")** inside streamline-crossing crests (`A1` shows deep `-0.42` and `-0.61 kg/s²` radial flux reversals at Crests 2–3), and (b) **asymmetric edge collisions**, where inner-edge particles swinging inward hit faster-orbiting background material and lose angular momentum (`ΔX < 0`, away from Daphnis) with no gap-side particles to push them back.
- **Gravity & particle-size dependence:** Pullback is a competition between negative diffusion and outward viscous spreading into the gap. Increasing particle radius from `35 m` (`A1`) to `60 m` (`A4`) boosts nonlocal collisional viscosity `ν_coll ∝ Ω R² τ` by ~2.9×, cutting dense-edge pullback by 42% (`1165 m → 672 m`) and pushing the outer 2% fringe (`p98`) from `+630 m` down to `+57 m`. In wake-resolved Tier B (`b = 1.5 km`), self-gravity has a dual effect: cohesive gravity keeps the dense edge tighter (`B1` `35.0 m` vs `B2` `26.0 m`), while self-gravity wake viscosity (`ν_wake ∝ G² Σ² / Ω³`) scatters the outermost 2% fringe into the gap (`B2` `-9.1 m` → `B1` `-36.9 m` → `B4` `-95.7 m` as `Σ` rises from `374` to `619 kg/m²` and `λ_cr/b` grows from `4.4%` to `7.3%`). Real Saturn A-ring particles (`R ~ 1–2 m`, `λ_cr/b ~ 0.35%`) have far smaller `R/b` and `λ_cr/b` than Tier A's `R = 35 m`, allowing negative diffusion to push the Keeler edge back by several km over multiple orbits.

### 2. Why the Wavy Edges Appear Brighter
![Question 2: Wavy Edge Brightening](figures/fig3_q2_brightness.png)
Three distinct mechanisms act together across viewing geometries:
1. **Streamline density compression:** Converging streamlines pile ring mass into the wavy crests, raising dynamical optical depth from `τ_dyn ≈ 0.47–0.50` to `1.03–1.60` and boosting unbiased moderate-Sun (`B' = 15°`) crest reflectance `I/F` by **`1.14×–1.38×`** across all runs.
2. **Self-gravity wake darkening of the adjacent A ring (Tier B):** In wake-resolved runs (`B1, B3, B4`, `R = 1.3–5.2 m`), spontaneous trailing wakes (`pitch ≈ 28°`, `Q ≈ 1.7–2.4`) create transparent inter-wake lanes that cut the unperturbed background photometric optical depth `τ_phot_bg / τ_dyn_bg` from `1.01` (`B2`, SG OFF) to **`0.75–0.80`** (`-20% to -25%`). This dims the background ring (`I/F = 0.257` in `B4` and `0.271` in `B1` vs `0.281` in `B2`) and amplifies edge-to-background contrast (`1.24×` in `B4` vs `1.20×` in `B2`), even more strongly in occultation/high-phase transmission where areal covering factor drops by `14%`.
3. **3D vertical inflation, de-shadowing, and grazing wall illumination (dominant at equinox):** Vertical splashing lifts particles out of the flat midplane, increasing the sunlit fraction inside 10-orbit inclined Tier A crests (`A1, A3–A5`) by **`+5.2%` to `+11.1%`** even at `B' = 15°`. Near Saturn equinox (`B' = 2°`), vertically inflated crests intercept grazing sunlight nearly face-on while the flat background receives flux `∝ sin B'`, producing **`5.6×–22.2×`** peak brightening immediately sunward of each dark shadow.

### 3. Vertical Splashing, Shadow Extent, and Damping Rate
![Question 3: Vertical Splashing and Damping](figures/fig4_q3_vertical_splashing.png)
- **Why vertical splashing reaches 0.5–1.5 km:** Our inclined vs. coplanar pair (`A1` vs `A2`) cleanly separates both vertical sources. With **zero Daphnis inclination** (`A2`, `Z_d = 0`), streamline-crossing collisions at Crests 2 and 3 inject intense positive vertical power (`dE_z/dt = +120 to +133 W/bin`), launching flat-ring particles to **`z_99 = 633 m`** (`z_rms = 231 m`). Adding Daphnis's real inclination (`i = 0.0036°`, `Z_d = 8.58 km`) produces immediate Crest 1 vertical elevation (`539 m`) and amplifies the Crest 3 peak to **`z_99 = 865 m`** (`A1`, `R = 35 m`) and **`1,077 m`** (`A5`, polydisperse `R = 20–80 m`) — directly matching Cassini's `0.5–1.5 km` equinox shadow measurements.
- **Why it damps at the observed rate:** After Crest 3, streamline compression relaxes and `dE_z/dt` turns strongly negative (`-25 to -48 W/bin`) as inelastic Bridges collisions (`ε_n ≈ 0.15–0.25` at `0.1–0.3 m/s`) damp vertical kinetic energy twice per orbit at midplane crossings. Pure collisional splashing (`A2`) damps exponentially with **`τ_damp = 5.6 orbits`**, while inclined waves (`A1, A4, A5`) damp more slowly (**`τ_damp = 8.8–9.0 orbits`**) because coherent in-phase vertical motion reduces neighbor relative impact speeds `Δv_z` during midplane crossings.
- **Gravity & particle-size dependence:** Disk vertical self-gravity (`-2πGΣ`) strengthens the midplane restoring force, slightly lowering peak vertical height (`A1` `865 m` vs `A3` `877 m`; `B1` `40.6 m` vs `B2` `47.3 m`). Polydisperse particle size distributions (`q = 3`, 64:1 mass ratio) dramatically increase shadow heights through collisional energy equipartition: small particles acquire **`1.16×`** (`A5`) to **`1.33×`** (`B4`) larger vertical RMS scale heights than large particles, lifting `z_99` by **`+25%`** (`A5`: `1,077 m` vs `A1`: `865 m`) and **`+72%`** (`B4`: `69.8 m` vs `B1`: `40.6 m`) while small particles carry most of the shadow-casting optical depth.

---

## Building and Running

Requires ROCm / HIP (`hipcc` and `libhipfft-dev`) and Python 3.10+ (`numpy`, `matplotlib`, `pillow`).

```bash
# Build simulator and physics test suite (adjust GPU_ARCH for your AMD GPU)
make all GPU_ARCH=gfx1151

# Run all 7 GPU physics verification tests (~10s)
make test

# Run the complete 10-run Tier A + Tier B suite + 2 shearing-box validations (~56 min on Radeon 8060S)
./scripts/run_suite.sh ./build/keeler_sim results

# Analyze outputs and regenerate all unbiased figures
python3 scripts/analyze.py --results results --figures figures
```

### Repository Structure
- `src/sim_types.hpp` — Physical constants, `SimConfig`, SoA arrays, Bridges (1984) restitution, Rein & Tremaine (2011) SEI Hill integrator.
- `src/upstream_inflow.hpp` — Exact 2D `(b, φ)` collisionless upstream perturbation table integrated from `-45b` to `y_min = -4b`.
- `src/spatial_grid.hpp` — Pure-HIP 2D uniform spatial hash grid with two-level Blelloch prefix scan.
- `src/collisions.hpp` — 3D hard-sphere collision solver with quadratic TOI look-ahead, exact pairwise impulses, and flux/`dE_z` diagnostics.
- `src/pppm_gravity.hpp` — 3D open-boundary PPPM self-gravity (`hipFFT` + Hockney-Eastwood CIC deconvolution + analytic semi-infinite slab + sorted `float4` short-range PP).
- `src/shearing_box.hpp` — Wisdom-Tremaine shearing-periodic pre-equilibration box with exact sheared-coordinate FFT gravity.
- `src/diagnostics.hpp` — Streamlined 8-field Eulerian 2D accumulators and 32-spp GPU 3D particle-level Lommel-Seeliger ray tracer.
- `src/main.hip` — CLI driver, live equilibrated inlet feeder, symplectic r-RESPA loop, and profile/JSON output.
- `tests/test_physics.hip` — 7 automated GPU physics unit tests.
- `scripts/run_suite.sh` & `scripts/analyze.py` — Reproducible experiment runner and unbiased plotting/analysis pipeline.
- `results/` & `figures/` — Summary JSONs, downstream CSV profiles, `metrics_table.json`, and publication PNG figures.
