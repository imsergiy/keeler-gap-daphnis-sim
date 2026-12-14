#!/usr/bin/env bash
set -euo pipefail

BIN="${1:-./build/keeler_sim}"
OUT="${2:-results}"
mkdir -p "$OUT"

START_TS=$(date +%s)
elapsed() {
    echo $(( $(date +%s) - START_TS ))
}

echo "=== Keeler Gap Production Simulation Suite ==="
echo "Binary: $BIN | Output: $OUT | Started: $(date -u)"

# ----------------------------------------------------------------------------
# 0. High-resolution Shearing-Box Self-Gravity Wake Validation (600m x 600m)
# ----------------------------------------------------------------------------
"$BIN" --shearing-box 600 --name val_sbox_nosg --out "$OUT" --r-min 2.0 --r-max 2.0 --tau 0.50 --rho-p 330 --sg 0 --orbits 8 --steps 400
"$BIN" --shearing-box 600 --name val_sbox_sg   --out "$OUT" --r-min 2.0 --r-max 2.0 --tau 0.50 --rho-p 330 --sg 1 --orbits 10 --steps 400
echo "[Timer] After shearing-box validation: $(elapsed)s"

# ----------------------------------------------------------------------------
# 1. TIER A — Unscaled 1:1 Keeler Gap (b_edge=21 km, L_y=1080 km = 5.25 orbits)
#    Direct 1:1 km comparison to Cassini PIA08319 & equinox shadows (PIA11654/11664)
# ----------------------------------------------------------------------------
COMMON_A="--out $OUT --scale 1.0 --tau 0.50 --sigma 350 --orbits 6.0 --steps 500 --eq-orbits 4 --pm-nx 64 --pm-ny 4096 --pm-nz 16 --sun-eq 2.0 --ray-spp 8"

# A1: Baseline inclined Daphnis (i=0.0036 deg, Zd=8577m) + self-gravity ON
"$BIN" $COMMON_A --name A1_base_incl_sg   --r-min 25 --r-max 25 --sg 1 --z-daphnis 8576.9 --z-phase 2.356
echo "[Timer] After A1: $(elapsed)s"

# A2: Coplanar Daphnis (i=0 deg, Zd=0) + self-gravity ON -> isolates pure collisional vertical splashing
"$BIN" $COMMON_A --name A2_coplanar_sg    --r-min 25 --r-max 25 --sg 1 --z-daphnis 0.0
echo "[Timer] After A2: $(elapsed)s"

# A3: Inclined Daphnis + self-gravity OFF -> isolates macroscopic & vertical disk self-gravity
"$BIN" $COMMON_A --name A3_incl_nosg      --r-min 25 --r-max 25 --sg 0 --z-daphnis 8576.9 --z-phase 2.356
echo "[Timer] After A3: $(elapsed)s"

# A4: Coplanar Daphnis + self-gravity OFF -> pure hard-sphere collisional baseline
"$BIN" $COMMON_A --name A4_coplanar_nosg  --r-min 25 --r-max 25 --sg 0 --z-daphnis 0.0
echo "[Timer] After A4: $(elapsed)s"

# A5: 2x larger particle radius (R=50m, fixed tau=0.5, Sigma=350) -> particle size scaling
"$BIN" $COMMON_A --name A5_largeR_sg      --r-min 50 --r-max 50 --sg 1 --z-daphnis 8576.9 --z-phase 2.356
echo "[Timer] After A5: $(elapsed)s"

# A6: Power-law polydisperse size distribution dn/dR ~ R^-3 (R in [15, 60]m, 64:1 mass ratio)
"$BIN" $COMMON_A --name A6_poly_sg        --r-min 15 --r-max 60 --q-size 3.0 --sg 1 --z-daphnis 8576.9 --z-phase 2.356
echo "[Timer] After A6: $(elapsed)s"

# A7: Eccentric + inclined Daphnis (e=3.31e-5 => ae=4518m, i=0.0036 deg => Zd=8577m) -> extreme close-approach shadows
"$BIN" $COMMON_A --name A7_ecc_incl_sg    --r-min 25 --r-max 25 --sg 1 --z-daphnis 8576.9 --ae-daphnis 4518.3 --z-phase 2.356
echo "[Timer] After A7: $(elapsed)s"

# A8 & A9: 10.3-orbit long-downstream capstone runs at narrower Keeler Gap half-width (b=17.5 km, W=35 km)
# Captures multi-km pullback, ~1 km vertical splashing, and the complete exponential vertical damping tail
"$BIN" --out "$OUT" --b-edge 17500 --ring-width 10000 --gap-margin 4500 --y-min -40000 --y-max 1700000 --z-box 2800 \
       --r-min 40 --r-max 40 --tau 0.50 --sigma 350 --sg 1 --z-daphnis 8576.9 --z-phase 2.356 \
       --orbits 10.5 --steps 450 --eq-orbits 4 --pm-nx 64 --pm-ny 4096 --pm-nz 16 --sun-eq 2.0 --ray-spp 8 \
       --name A8_long_10orb_sg
echo "[Timer] After A8: $(elapsed)s"

"$BIN" --out "$OUT" --b-edge 17500 --ring-width 10000 --gap-margin 4500 --y-min -40000 --y-max 1700000 --z-box 2800 \
       --r-min 40 --r-max 40 --tau 0.50 --sigma 350 --sg 1 --z-daphnis 0.0 \
       --orbits 10.5 --steps 450 --eq-orbits 4 --pm-nx 64 --pm-ny 4096 --pm-nz 16 --sun-eq 2.0 --ray-spp 8 \
       --name A9_long_10orb_copl_sg
echo "[Timer] After A9: $(elapsed)s"

# ----------------------------------------------------------------------------
# 2. TIER B — Self-Gravity-Wake-Resolved Real-Meter-Scale Suite
#    Scale = 1.5/21 (b=1.5 km ~ 20 lambda_cr, R=1.2-4.8m, rho_p=330 kg/m^3, r_h*=0.80)
#    Resolves real Saturn A-ring self-gravity wakes & their disruption in the wavy edge!
# ----------------------------------------------------------------------------
COMMON_B="--out $OUT --scale 0.07142857 --tau 0.50 --rho-p 330 --orbits 6.0 --steps 600 --eq-orbits 8 --pm-nx 64 --pm-ny 4096 --pm-nz 16 --sun-eq 3.0 --ray-spp 8"

# B1: Baseline wake-resolved inclined + self-gravity ON (R=2.2m, Sigma=484 kg/m^2, lambda_cr=85m)
"$BIN" $COMMON_B --name B1_wake_incl_sg   --r-min 2.2 --r-max 2.2 --sg 1 --z-phase 2.356
echo "[Timer] After B1: $(elapsed)s"

# B2: Identical to B1 except self-gravity OFF -> smoking-gun test of wake-disruption brightening (Q2)
"$BIN" $COMMON_B --name B2_wake_incl_nosg --r-min 2.2 --r-max 2.2 --sg 0 --z-phase 2.356
echo "[Timer] After B2: $(elapsed)s"

# B3: Wake-resolved coplanar Daphnis + self-gravity ON -> pure collisional vertical splashing with wakes
"$BIN" $COMMON_B --name B3_wake_copl_sg   --r-min 2.2 --r-max 2.2 --sg 1 --z-daphnis 0.0
echo "[Timer] After B3: $(elapsed)s"

# B4: Smaller real particles (R=1.6m, Sigma=352 kg/m^2 = exact Saturn 35 g/cm^2, lambda_cr=62m!)
"$BIN" $COMMON_B --name B4_smallR_sg      --r-min 1.6 --r-max 1.6 --sg 1 --z-phase 2.356
echo "[Timer] After B4: $(elapsed)s"

# B5: Larger real particles (R=3.2m, 2x radius vs B4 at fixed rho_p=330)
"$BIN" $COMMON_B --name B5_largeR_sg      --r-min 3.2 --r-max 3.2 --sg 1 --z-phase 2.356
echo "[Timer] After B5: $(elapsed)s"

# B6: Real-meter polydisperse size distribution dn/dR ~ R^-3 (R in [1.2, 4.8]m, 64:1 mass ratio)
"$BIN" $COMMON_B --name B6_poly_sg        --r-min 1.2 --r-max 4.8 --q-size 3.0 --sg 1 --z-phase 2.356
echo "[Timer] After B6: $(elapsed)s"

echo "=== ALL 13 PRODUCTION RUNS + 2 VALIDATION RUNS COMPLETE in $(elapsed)s ==="
