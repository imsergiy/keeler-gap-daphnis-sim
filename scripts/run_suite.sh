#!/usr/bin/env bash
set -euo pipefail

BIN="${1:-./build/keeler_sim}"
OUT="${2:-results}"
mkdir -p "$OUT"

START_TS=$(date +%s)
elapsed() {
    echo $(( $(date +%s) - START_TS ))
}

echo "=== Keeler Gap Production Simulation Suite (10 Runs + 2 Validation Boxes) ==="
echo "Binary: $BIN | Output: $OUT | Started: $(date -u)"

# ----------------------------------------------------------------------------
# 0. High-resolution Shearing-Box Self-Gravity Wake Validation (600m x 600m)
# ----------------------------------------------------------------------------
"$BIN" --shearing-box 600 --name val_sbox_nosg --out "$OUT" --r-min 2.0 --r-max 2.0 --tau 0.50 --rho-p 330 --sg 0 --orbits 8 --steps 400
"$BIN" --shearing-box 600 --name val_sbox_sg   --out "$OUT" --r-min 2.0 --r-max 2.0 --tau 0.50 --rho-p 330 --sg 1 --orbits 10 --steps 400
echo "[Timer] After shearing-box validation: $(elapsed)s"

# ----------------------------------------------------------------------------
# 1. TIER A — Unscaled 1:1 Keeler Gap (y_min = -4*b + exact -45b->y_min inflow table)
#    A1-A5: b=17.5 km (35 km Keeler Gap), 10.2 orbits downstream (flushed for 11.0 orbits)
#    A6:    b=21.0 km (42 km Keeler Gap), 5.25 orbits downstream (flushed for 6.0 orbits)
# ----------------------------------------------------------------------------
COMMON_A10="--out $OUT --b-edge 17500 --ring-width 10000 --gap-margin 4500 --y-min -70000 --y-max 1680000 --z-box 2800 --tau 0.50 --sigma 350 --orbits 11.0 --steps 450 --eq-orbits 4 --pm-nx 64 --pm-ny 4096 --pm-nz 16 --sun-eq 2.0 --ray-spp 32"

# A1: Baseline inclined Daphnis (i=0.0036 deg, Zd=8577m) + self-gravity ON (integer 11.0 orbits => Daphnis at +6.1 km)
"$BIN" $COMMON_A10 --name A1_incl_sg_10orb   --r-min 35 --r-max 35 --sg 1 --z-daphnis 8576.9 --z-phase 2.356
echo "[Timer] After A1: $(elapsed)s"

# A2: Coplanar Daphnis (Zd=0) + self-gravity ON -> isolates pure collisional vertical splashing & damping
"$BIN" $COMMON_A10 --name A2_copl_sg_10orb   --r-min 35 --r-max 35 --sg 1 --z-daphnis 0.0
echo "[Timer] After A2: $(elapsed)s"

# A3: Inclined Daphnis + self-gravity OFF -> isolates macroscopic & vertical disk self-gravity
"$BIN" $COMMON_A10 --name A3_incl_nosg_10orb --r-min 35 --r-max 35 --sg 0 --z-daphnis 8576.9 --z-phase 2.356
echo "[Timer] After A3: $(elapsed)s"

# A4: Larger particles (R=60m, fixed tau=0.5, Sigma=350) -> nonlocal viscosity & size scaling
"$BIN" $COMMON_A10 --name A4_largeR_sg_10orb --r-min 60 --r-max 60 --sg 1 --z-daphnis 8576.9 --z-phase 2.356
echo "[Timer] After A4: $(elapsed)s"

# A5: Polydisperse power-law dn/dR ~ R^-3 (R in [20, 80]m, 64:1 mass ratio) -> size segregation & equipartition
"$BIN" $COMMON_A10 --name A5_poly_sg_10orb   --r-min 20 --r-max 80 --q-size 3.0 --sg 1 --z-daphnis 8576.9 --z-phase 2.356
echo "[Timer] After A5: $(elapsed)s"

# A6: Wider 42 km Keeler Gap comparison (b=21.0 km, R=25m, 5.25 orbits downstream)
"$BIN" --out "$OUT" --scale 1.0 --y-min -84000 --y-max 1040000 --r-min 25 --r-max 25 --tau 0.50 --sigma 350 \
       --sg 1 --z-daphnis 8576.9 --z-phase 2.356 --orbits 6.0 --steps 500 --eq-orbits 4 \
       --pm-nx 64 --pm-ny 4096 --pm-nz 16 --sun-eq 2.0 --ray-spp 32 --name A6_b21_incl_sg
echo "[Timer] After A6: $(elapsed)s"

# ----------------------------------------------------------------------------
# 2. TIER B — Self-Gravity-Wake-Resolved Real-Meter-Scale Suite (ray_spp=32)
#    Scale = 1.5/21 (b=1.5 km ~ 20 lambda_cr, R=1.3-5.2m, rho_p=330 kg/m^3, r_h*=0.80)
# ----------------------------------------------------------------------------
COMMON_B="--out $OUT --scale 0.07142857 --y-min -6000 --y-max 74285.7 --tau 0.50 --rho-p 330 --orbits 6.0 --steps 600 --eq-orbits 8 --pm-nx 64 --pm-ny 4096 --pm-nz 16 --sun-eq 3.0 --ray-spp 32"

# B1: Baseline wake-resolved inclined + self-gravity ON (R=2.2m, Sigma=484 kg/m^2, lambda_cr=85m)
"$BIN" $COMMON_B --name B1_wake_incl_sg   --r-min 2.2 --r-max 2.2 --sg 1 --z-phase 2.356
echo "[Timer] After B1: $(elapsed)s"

# B2: Identical to B1 except self-gravity OFF -> unbiased wake-disruption brightening comparison (Q2)
"$BIN" $COMMON_B --name B2_wake_incl_nosg --r-min 2.2 --r-max 2.2 --sg 0 --z-phase 2.356
echo "[Timer] After B2: $(elapsed)s"

# B3: Smaller real particles (R=1.7m, Sigma=374 kg/m^2 ~ Saturn 35-40 g/cm^2, lambda_cr=66m)
"$BIN" $COMMON_B --name B3_wake_smallR_sg --r-min 1.7 --r-max 1.7 --sg 1 --z-phase 2.356
echo "[Timer] After B3: $(elapsed)s"

# B4: Real-meter polydisperse size distribution dn/dR ~ R^-3 (R in [1.3, 5.2]m, 64:1 mass ratio)
"$BIN" $COMMON_B --name B4_wake_poly_sg   --r-min 1.3 --r-max 5.2 --q-size 3.0 --sg 1 --z-phase 2.356
echo "[Timer] After B4: $(elapsed)s"

echo "=== ALL 10 PRODUCTION RUNS + 2 VALIDATION RUNS COMPLETE in $(elapsed)s ==="
