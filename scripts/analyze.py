#!/usr/bin/env python3
"""
Scientific analysis and publication-quality figure generation for the Keeler Gap / Daphnis simulations.
Quantifies Q1 (semimajor-axis pullback), Q2 (wavy-edge brightening), and Q3 (vertical splashing & damping),
isolating the effects of self-gravity and particle size across Tier A (1:1 scale) and Tier B (wake-resolved).
"""

import argparse
import csv
import json
import struct
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

OMEGA = 1.2241e-4
G_CONST = 6.67430e-11
T_ORBIT = 2.0 * np.pi / OMEGA

DIAG_FIELD_NAMES = [
    "count", "mass", "area",
    "vx", "vy", "vz",
    "vx2", "vy2", "vz2", "vxvy",
    "z", "z2", "zmax",
    "X_gc", "ecc",
    "small_cnt", "small_z2", "large_cnt", "large_z2",
    "coll_count", "coll_flux", "coll_dEz", "coll_dEtot",
]


def load_summary(path):
    with open(path) as f:
        return json.load(f)


def load_profile(path):
    cols = {}
    with open(path) as f:
        reader = csv.DictReader(f)
        for name in reader.fieldnames:
            cols[name] = []
        for row in reader:
            for name in reader.fieldnames:
                cols[name].append(float(row[name]))
    return {k: np.array(v, dtype=np.float64) for k, v in cols.items()}


def load_diag(path):
    with open(path, "rb") as f:
        nx, ny, n_fields, n_samples = struct.unpack("<4i", f.read(16))
        x0, x1, y0, y1, coll_dt = struct.unpack("<5d", f.read(40))
        data = np.frombuffer(f.read(), dtype=np.float64).reshape((n_fields, ny, nx))
    fields = {name: data[i] for i, name in enumerate(DIAG_FIELD_NAMES[:n_fields])}
    dx = (x1 - x0) / nx
    dy = (y1 - y0) / ny
    return {
        "nx": nx, "ny": ny, "n_samples": max(1, n_samples),
        "x0": x0, "x1": x1, "y0": y0, "y1": y1,
        "dx": dx, "dy": dy, "coll_dt": max(1e-12, coll_dt),
        "x": np.linspace(x0 + 0.5 * dx, x1 - 0.5 * dx, nx),
        "y": np.linspace(y0 + 0.5 * dy, y1 - 0.5 * dy, ny),
        "f": fields,
    }


def load_ray(path):
    with open(path, "rb") as f:
        nx, ny = struct.unpack("<2i", f.read(8))
        x0, x1, y0, y1 = struct.unpack("<4d", f.read(32))
        buf = np.frombuffer(f.read(), dtype=np.float32).reshape((4, ny, nx))
    return {
        "nx": nx, "ny": ny,
        "x0": x0, "x1": x1, "y0": y0, "y1": y1,
        "I_F": buf[0], "trans": buf[1], "lit": buf[2], "hit_z": buf[3],
    }


def load_sbox(path):
    with open(path, "rb") as f:
        (n,) = struct.unpack("<i", f.read(4))
        meta = struct.unpack("<8d", f.read(64))
        x = np.frombuffer(f.read(n * 8), dtype=np.float64)
        y = np.frombuffer(f.read(n * 8), dtype=np.float64)
        z = np.frombuffer(f.read(n * 8), dtype=np.float64)
        rad = np.frombuffer(f.read(n * 4), dtype=np.float32)
    return {
        "n": n, "Lx": meta[0], "Ly": meta[1],
        "cr": meta[2], "cz": meta[3], "H": meta[4],
        "Q": meta[5], "tau_phot": meta[6], "pitch_deg": meta[7],
        "x": x, "y": y, "z": z, "rad": rad,
    }


def extract_derived_metrics(run_dir: Path, name: str):
    s = load_summary(run_dir / f"{name}_summary.json")
    p = load_profile(run_dir / f"{name}_profile.csv")
    d = load_diag(run_dir / f"{name}_diag.bin")
    rmod = load_ray(run_dir / f"{name}_ray_mod.bin")
    req_lo = load_ray(run_dir / f"{name}_ray_eq_low.bin")
    req_md = load_ray(run_dir / f"{name}_ray_eq_med.bin")

    b_edge = s["b_edge_m"]
    ring_w = s["ring_width_m"]
    lam = s["lambda_m"]
    orb = p["orbits"]
    max_orb = float(np.max(orb))

    # --- Q1: Semimajor-axis pullback ---
    m_up = (orb >= -0.18) & (orb <= -0.02) & (p["n_edge"] > 20)
    pb_up_98 = float(np.mean(p["pullback_p98_m"][m_up])) if np.any(m_up) else 0.0
    pb_up_95 = float(np.mean(p["pullback_p95_m"][m_up])) if np.any(m_up) else 0.0

    def mean_pb(o_lo, o_hi, col="pullback_p98_m", ref=pb_up_98):
        m = (orb >= o_lo) & (orb <= o_hi) & (p["n_edge"] > 20)
        return float(np.mean(p[col][m]) - ref) if np.any(m) else np.nan

    pb_1 = mean_pb(0.8, 1.2)
    pb_3 = mean_pb(2.8, 3.2)
    pb_45_98 = mean_pb(3.8, min(5.0, max_orb - 0.1))
    pb_45_95 = mean_pb(3.8, min(5.0, max_orb - 0.1), "pullback_p95_m", pb_up_95)
    pb_end_98 = mean_pb(max_orb - 1.5, max_orb - 0.15)
    pb_end_95 = mean_pb(max_orb - 1.5, max_orb - 0.15, "pullback_p95_m", pb_up_95)

    # Also compute optical-depth ring-edge position x_half(y) where tau drops below 0.25 (half of background 0.5)
    cnt = np.maximum(1.0, d["f"]["count"])
    cell_area = d["dx"] * d["dy"]
    sigma_2d = d["f"]["mass"] / (d["n_samples"] * cell_area)
    tau_2d = d["f"]["area"] / (d["n_samples"] * cell_area)
    vx_m = d["f"]["vx"] / cnt
    vy_m = d["f"]["vy"] / cnt
    dvy_dx = np.gradient(vy_m, d["dx"], axis=1)
    shear_ratio = dvy_dx / (-1.5 * OMEGA)
    cov_vxvy = (d["f"]["vxvy"] / cnt) - vx_m * vy_m
    flux_kin = sigma_2d * cov_vxvy
    flux_coll = d["f"]["coll_flux"] / (cell_area * d["coll_dt"])
    flux_tot = flux_kin + flux_coll

    # Half-optical-depth edge pullback (average over final 1.5 orbits)
    y_orb_d = d["y"] / lam
    x_half_edge = np.full(d["ny"], -b_edge)
    for j in range(d["ny"]):
        idx_ring = np.where(tau_2d[j] > 0.25)[0]
        if len(idx_ring) > 0:
            x_half_edge[j] = d["x"][idx_ring[-1]]
    m_d_end = (y_orb_d >= max_orb - 1.5) & (y_orb_d <= max_orb - 0.15)
    pb_tau_edge_end = float(np.mean((-x_half_edge[m_d_end]) - b_edge)) if np.any(m_d_end) else np.nan

    ym_2d = y_orb_d[:, None]
    xm_2d = d["x"][None, :]
    edge_mask = (ym_2d >= 0.3) & (ym_2d <= min(4.8, max_orb - 0.2)) & (xm_2d >= -b_edge - 0.35 * ring_w) & (xm_2d <= -b_edge + 0.25 * b_edge) & (tau_2d > 0.08)
    frac_shear_rev = float(np.mean(shear_ratio[edge_mask] < 0.0)) if np.any(edge_mask) else 0.0
    frac_flux_rev = float(np.mean(flux_tot[edge_mask] < 0.0)) if np.any(edge_mask) else 0.0

    # --- Q2: Brightness enhancement & wake-disruption decomposition ---
    rx = np.linspace(rmod["x0"], rmod["x1"], rmod["nx"])
    ry_orb = np.linspace(rmod["y0"], rmod["y1"], rmod["ny"]) / lam
    y_sel = (ry_orb >= 0.5) & (ry_orb <= min(4.5, max_orb - 0.3))
    x_edge_sel = (rx >= -b_edge - 0.30 * ring_w) & (rx <= -b_edge + 0.08 * b_edge)
    x_bg_sel   = (rx >= -b_edge - 0.85 * ring_w) & (rx <= -b_edge - 0.50 * ring_w)

    edge_sub_mod = rmod["I_F"][np.ix_(y_sel, x_edge_sel)]
    edge_tr_mod  = rmod["trans"][np.ix_(y_sel, x_edge_sel)]
    edge_lit_mod = rmod["lit"][np.ix_(y_sel, x_edge_sel)]
    bg_sub_mod   = rmod["I_F"][np.ix_(y_sel, x_bg_sel)]
    bg_tr_mod    = rmod["trans"][np.ix_(y_sel, x_bg_sel)]
    bg_lit_mod   = rmod["lit"][np.ix_(y_sel, x_bg_sel)]

    # Separate active wavy edge crest (opaque/compressed edge pixels) from empty wave troughs
    valid_e = edge_tr_mod < 0.80
    crest_thresh = np.percentile(edge_sub_mod[valid_e], 75) if np.any(valid_e) else 0.0
    crest_e = valid_e & (edge_sub_mod >= crest_thresh)

    if_bg_mod = float(np.mean(bg_sub_mod))
    if_crest_mod = float(np.mean(edge_sub_mod[crest_e])) if np.any(crest_e) else 0.0
    if_edge_p95_mod = float(np.percentile(edge_sub_mod[valid_e], 95)) if np.any(valid_e) else 0.0
    bright_crest_ratio_mod = if_crest_mod / max(1e-6, if_bg_mod)
    bright_peak_ratio_mod = if_edge_p95_mod / max(1e-6, if_bg_mod)

    mu_cam_mod = np.sin(np.deg2rad(20.0))
    tau_phot_bg = float(-mu_cam_mod * np.log(np.clip(np.mean(bg_tr_mod), 1e-4, 0.9999)))
    tau_phot_crest = float(-mu_cam_mod * np.log(np.clip(np.mean(edge_tr_mod[crest_e]), 1e-4, 0.9999))) if np.any(crest_e) else 0.0
    lit_crest_mod = float(np.mean(edge_lit_mod[crest_e])) if np.any(crest_e) else 0.0
    lit_bg_mod = float(np.mean(bg_lit_mod))

    edge_sub_eq = req_lo["I_F"][np.ix_(y_sel, x_edge_sel)]
    edge_tr_eq  = req_lo["trans"][np.ix_(y_sel, x_edge_sel)]
    bg_sub_eq   = req_lo["I_F"][np.ix_(y_sel, x_bg_sel)]
    valid_eq = edge_tr_eq < 0.80
    if_bg_eq = float(np.mean(bg_sub_eq))
    if_edge_p95_eq = float(np.percentile(edge_sub_eq[valid_eq], 95)) if np.any(valid_eq) else 0.0
    bright_peak_ratio_eq = if_edge_p95_eq / max(1e-6, if_bg_eq)

    dy_sel = (y_orb_d >= 0.5) & (y_orb_d <= min(4.5, max_orb - 0.3))
    dx_e = (d["x"] >= -b_edge - 0.30 * ring_w) & (d["x"] <= -b_edge + 0.08 * b_edge)
    dx_b = (d["x"] >= -b_edge - 0.85 * ring_w) & (d["x"] <= -b_edge - 0.50 * ring_w)
    tau_e_sub = tau_2d[np.ix_(dy_sel, dx_e)]
    tau_dyn_bg = float(np.mean(tau_2d[np.ix_(dy_sel, dx_b)]))
    tau_dyn_crest = float(np.mean(tau_e_sub[tau_e_sub >= np.percentile(tau_e_sub[tau_e_sub > 0.1], 75)])) if np.any(tau_e_sub > 0.1) else 0.0

    # --- Q3: Per-crest vertical heights & exponential damping fit ---
    n_crests_max = int(np.floor(max_orb - 0.15))
    crest_z99, crest_zrms, crest_orbs = [], [], []
    for k in range(n_crests_max):
        m_c = (orb >= k + 0.20) & (orb < k + 1.20) & (p["n_edge"] > 20)
        if np.any(m_c):
            idx_pk = int(np.argmax(p["z_p99_edge_m"][m_c]))
            crest_orbs.append(float(orb[m_c][idx_pk]))
            crest_z99.append(float(p["z_p99_edge_m"][m_c][idx_pk]))
            crest_zrms.append(float(p["z_rms_edge_m"][m_c][idx_pk]))

    # Fit exponential decay from the global peak crest to the end of the domain
    n_damp_z99 = np.nan
    n_damp_zrms = np.nan
    peak_crest_idx = int(np.argmax(crest_z99)) if crest_z99 else 0
    if len(crest_z99) - peak_crest_idx >= 3:
        xs = np.array(crest_orbs[peak_crest_idx:])
        y99 = np.array(crest_z99[peak_crest_idx:])
        yrm = np.array(crest_zrms[peak_crest_idx:])
        if np.all(y99 > 0):
            slope, _ = np.polyfit(xs, np.log(y99), 1)
            if slope < -1e-3:
                n_damp_z99 = float(-1.0 / slope)
        if np.all(yrm > 0):
            slope, _ = np.polyfit(xs, np.log(yrm), 1)
            if slope < -1e-3:
                n_damp_zrms = float(-1.0 / slope)

    m_seg = (orb >= 0.5) & (orb <= min(4.5, max_orb - 0.2)) & (p["z_rms_large_m"] > 0)
    z_small_to_large = float(np.mean(p["z_rms_small_m"][m_seg] / np.maximum(1e-6, p["z_rms_large_m"][m_seg]))) if np.any(m_seg) else 1.0

    return {
        "summary": s, "profile": p, "diag": d,
        "ray_mod": rmod, "ray_eq_low": req_lo, "ray_eq_med": req_md,
        "metrics": {
            "name": name, "scale": s["scale"], "b_edge_km": b_edge / 1e3,
            "sg": s["self_gravity"], "z_daphnis_m": s["z_daphnis_m"], "ae_daphnis_m": s["ae_daphnis_m"],
            "r_min_m": s["r_min_m"], "r_max_m": s["r_max_m"], "q_size": s["q_size"], "r_eff_m": s["r_eff_m"],
            "sigma_kgm2": s["sigma_kgm2"], "lambda_cr_m": s["lambda_cr_m"],
            "N_alive": s["n_particles_alive"], "wall_s": s["wall_seconds"], "max_orb": max_orb,
            "pb_1orb_m": pb_1, "pb_3orb_m": pb_3,
            "pb_45orb_p98_m": pb_45_98, "pb_45orb_p95_m": pb_45_95,
            "pb_end_p98_m": pb_end_98, "pb_end_p95_m": pb_end_95,
            "pb_tau_edge_end_m": pb_tau_edge_end,
            "pb_45orb_over_b": pb_45_98 / b_edge,
            "pb_end_over_b": pb_end_98 / b_edge,
            "frac_shear_reversed": frac_shear_rev, "frac_flux_reversed": frac_flux_rev,
            "tau_dyn_bg": tau_dyn_bg, "tau_dyn_crest": tau_dyn_crest,
            "tau_phot_bg": tau_phot_bg, "tau_phot_crest": tau_phot_crest,
            "wake_eff_bg": tau_phot_bg / max(1e-6, tau_dyn_bg),
            "if_bg_mod": if_bg_mod, "if_crest_mod": if_crest_mod,
            "bright_crest_ratio_mod": bright_crest_ratio_mod,
            "bright_peak_ratio_mod": bright_peak_ratio_mod,
            "lit_crest_mod": lit_crest_mod, "lit_bg_mod": lit_bg_mod,
            "bright_peak_ratio_eq": bright_peak_ratio_eq,
            "crest_orbs": crest_orbs, "crest_z99_m": crest_z99, "crest_zrms_m": crest_zrms,
            "peak_crest_num": peak_crest_idx + 1,
            "max_z99_m": float(max(crest_z99)) if crest_z99 else 0.0,
            "max_zrms_m": float(max(crest_zrms)) if crest_zrms else 0.0,
            "n_damp_z99_orbits": n_damp_z99, "n_damp_zrms_orbits": n_damp_zrms,
            "z_small_to_large": z_small_to_large,
        },
        "derived_2d": {
            "tau": tau_2d, "sigma": sigma_2d, "shear_ratio": shear_ratio,
            "flux_kin": flux_kin, "flux_coll": flux_coll, "flux_tot": flux_tot,
            "x_half_edge": x_half_edge,
        },
    }


def make_figures(run_dir: Path, fig_dir: Path, ref_dir: Path):
    fig_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.size": 10, "axes.titlesize": 10.5, "axes.labelsize": 10,
        "legend.fontsize": 8.2, "figure.dpi": 160,
    })

    names = sorted([p.name.replace("_summary.json", "") for p in run_dir.glob("*_summary.json")])
    print(f"Found {len(names)} completed runs: {names}")
    runs = {n: extract_derived_metrics(run_dir, n) for n in names}
    all_metrics = {n: runs[n]["metrics"] for n in names}

    with open(fig_dir / "metrics_table.json", "w") as f:
        json.dump(all_metrics, f, indent=2)

    print("\n=== QUANTITATIVE SUMMARY TABLE ===")
    hdr = f"{'Run':<22} {'b(km)':>5} {'SG':>2} {'Zd(m)':>5} {'R(m)':>8} {'PB_end':>7} {'PB/b%':>6} {'IF_cr':>6} {'IF_pk':>6} {'IF_eq':>6} {'z99(m)':>7} {'tdamp':>5}"
    print(hdr)
    print("-" * len(hdr))
    for n in names:
        m = all_metrics[n]
        r_str = f"{m['r_min_m']:.1f}" if m["q_size"] <= 0 else f"{m['r_min_m']:.1f}-{m['r_max_m']:.1f}"
        td = f"{m['n_damp_z99_orbits']:5.2f}" if np.isfinite(m["n_damp_z99_orbits"]) else "  n/a"
        print(f"{n:<22} {m['b_edge_km']:5.1f} {int(m['sg']):2d} {m['z_daphnis_m']:5.0f} {r_str:>8} "
              f"{m['pb_end_p98_m']:7.1f} {100*m['pb_end_over_b']:6.2f} "
              f"{m['bright_crest_ratio_mod']:6.2f} {m['bright_peak_ratio_mod']:6.2f} {m['bright_peak_ratio_eq']:6.2f} "
              f"{m['max_z99_m']:7.1f} {td}")

    # =========================================================================
    # FIGURE 1: Real Cassini Observations vs 3D Particle-Level Ray-Traced Views
    # =========================================================================
    if "A1_base_incl_sg" in runs:
        fig, axes = plt.subplots(4, 1, figsize=(13.5, 10.8), gridspec_kw={"height_ratios": [1.0, 1.0, 1.0, 1.0]})
        pia1 = ref_dir / "PIA08319.jpg"
        pia2 = ref_dir / "Daphnis_edge_wave_shadows.jpg"

        if pia1.exists():
            axes[0].imshow(np.asarray(Image.open(pia1).convert("L")), cmap="gray")
            axes[0].set_title("A. Cassini Observation PIA08319 (Moderate Sun: Bright Wavy Edges Along Keeler Gap)", loc="left", fontweight="bold")
            axes[0].axis("off")

        rm = runs["A1_base_incl_sg"]["ray_mod"]
        img_mod = np.flipud(rm["I_F"]).T
        vmax_m = np.percentile(img_mod[img_mod > 0], 99.5) if np.any(img_mod > 0) else 1.0
        axes[1].imshow(img_mod, cmap="gray", origin="upper", aspect="auto",
                       extent=[rm["y1"]/1e3, rm["y0"]/1e3, rm["x1"]/1e3, rm["x0"]/1e3], vmin=0.0, vmax=vmax_m)
        axes[1].set_title("B. 3D Ray-Traced Simulation (A1, 1:1 Scale, Moderate Sun B'=15°) — Bright Wavy Edge & Density Wake Bands", loc="left", fontweight="bold")
        axes[1].set_ylabel("x (km)")
        axes[1].set_xlabel("Downstream Distance from Daphnis y (km)  [← Leading Inner-Edge Waves]")

        if pia2.exists():
            axes[2].imshow(np.asarray(Image.open(pia2).convert("L")), cmap="gray")
            axes[2].set_title("C. Cassini Equinox Observation (Low Sun Near Ring Plane: Vertical Wave Shadows & Damping)", loc="left", fontweight="bold")
            axes[2].axis("off")

        eq_key = "A8_long_10orb_sg" if "A8_long_10orb_sg" in runs else ("A7_ecc_incl_sg" if "A7_ecc_incl_sg" in runs else "A1_base_incl_sg")
        re = runs[eq_key]["ray_eq_med"]
        img_eq = np.flipud(re["I_F"]).T
        vmax_e = np.percentile(img_eq[img_eq > 0], 99.2) if np.any(img_eq > 0) else 1.0
        axes[3].imshow(np.power(np.clip(img_eq / max(1e-6, vmax_e), 0, 1), 0.65),
                       cmap="gray", origin="upper", aspect="auto",
                       extent=[re["y1"]/1e3, re["y0"]/1e3, re["x1"]/1e3, re["x0"]/1e3], vmin=0.0, vmax=1.0)
        axes[3].set_title(f"D. 3D Ray-Traced Equinox Simulation ({eq_key}, Grazing Sun B'=6°) — Daphnis Needle Shadow, Bright Crests & Decay", loc="left", fontweight="bold")
        axes[3].set_ylabel("x (km)")
        axes[3].set_xlabel("Downstream Distance from Daphnis y (km)  [← Leading Inner-Edge Waves]")

        plt.tight_layout()
        plt.savefig(fig_dir / "fig1_cassini_comparison.png", dpi=160)
        plt.close(fig)

    # =========================================================================
    # FIGURE 2: Question 1 — Semimajor-Axis Pullback & Angular Momentum Reversal
    # =========================================================================
    tierA_q1 = [k for k in ["A8_long_10orb_sg", "A9_long_10orb_copl_sg", "A1_base_incl_sg",
                            "A3_incl_nosg", "A5_largeR_sg", "A6_poly_sg", "A7_ecc_incl_sg"] if k in runs]
    if tierA_q1:
        fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.2))
        colors = plt.cm.tab10(np.linspace(0, 0.9, len(tierA_q1)))
        for c, k in zip(colors, tierA_q1):
            p = runs[k]["profile"]
            orb = p["orbits"]
            m_up = (orb >= -0.18) & (orb <= -0.02) & (p["n_edge"] > 20)
            pb0 = np.mean(p["pullback_p98_m"][m_up]) if np.any(m_up) else 0.0
            pb_km = (p["pullback_p98_m"] - pb0) / 1e3
            lw = 2.2 if "long" in k or k == "A1_base_incl_sg" else 1.4
            ls = "--" if "copl" in k else "-"
            axes[0, 0].plot(orb, pb_km, label=k, color=c, lw=lw, ls=ls)
        axes[0, 0].axhline(0.119, color="k", ls=":", lw=1.2, label="Collisionless Jacobi b=21 km (0.12 km)")
        axes[0, 0].axhline(0.285, color="gray", ls=":", lw=1.2, label="Collisionless Jacobi b=17.5 km (0.29 km)")
        axes[0, 0].set_xlim(-0.2, 10.2 if "A8_long_10orb_sg" in runs else 5.2)
        axes[0, 0].set_xlabel("Orbits Downstream of Daphnis (y / 3πb)")
        axes[0, 0].set_ylabel("Edge Semimajor-Axis Pullback Δa (km)")
        axes[0, 0].set_title("A. Ring-Edge Semimajor-Axis Pullback Over 5–10 Orbits", fontweight="bold")
        axes[0, 0].grid(alpha=0.3)
        axes[0, 0].legend(loc="upper left", fontsize=7.5, ncol=2)

        all_pb_keys = [k for k in ["A8_long_10orb_sg", "A9_long_10orb_copl_sg", "A1_base_incl_sg", "A3_incl_nosg",
                                   "A5_largeR_sg", "A6_poly_sg", "B4_smallR_sg", "B2_wake_incl_nosg",
                                   "B1_wake_incl_sg", "B5_largeR_sg", "B6_poly_sg"] if k in runs]
        xp = np.arange(len(all_pb_keys))
        vals = [100.0 * all_metrics[k]["pb_end_over_b"] for k in all_pb_keys]
        bar_cols = ["#1f77b4" if all_metrics[k]["sg"] else "#ff7f0e" for k in all_pb_keys]
        axes[0, 1].bar(xp, vals, color=bar_cols, edgecolor="black", alpha=0.88)
        axes[0, 1].axhline(100.0 * 0.119 / 21.0, color="k", ls="--", lw=1.1, label="Collisionless Jacobi b=21 km (0.57%)")
        axes[0, 1].set_xticks(xp)
        axes[0, 1].set_xticklabels(all_pb_keys, rotation=34, ha="right", fontsize=7.8)
        axes[0, 1].set_ylabel("Final Pullback Δa / b (%)")
        axes[0, 1].set_title("B. Gravity & Particle Size Control Pullback vs Viscous Spreading", fontweight="bold")
        axes[0, 1].grid(axis="y", alpha=0.3)
        axes[0, 1].legend(fontsize=8)

        r0 = runs["A8_long_10orb_sg"] if "A8_long_10orb_sg" in runs else runs["A1_base_incl_sg"]
        d0 = r0["diag"]
        lam0 = r0["summary"]["lambda_m"]
        sr = r0["derived_2d"]["shear_ratio"].T
        tau_m = r0["derived_2d"]["tau"].T
        sr_masked = np.where(tau_m > 0.05, sr, np.nan)
        im_sr = axes[1, 0].imshow(sr_masked, origin="lower", aspect="auto", cmap="RdBu",
                                  extent=[d0["y0"]/lam0, d0["y1"]/lam0, d0["x0"]/1e3, d0["x1"]/1e3],
                                  vmin=-2.5, vmax=2.5)
        axes[1, 0].set_xlim(0.0, min(6.0, r0["metrics"]["max_orb"]))
        axes[1, 0].set_ylim((r0["summary"]["b_edge_m"] + 7500) / -1e3, (r0["summary"]["b_edge_m"] - 3000) / -1e3)
        axes[1, 0].set_xlabel("Orbits Downstream of Daphnis")
        axes[1, 0].set_ylabel("Radial Position x (km)")
        axes[1, 0].set_title(f"C. Local Shear Ratio ({r0['metrics']['name']}): Red (<0) = Shear Reversal", fontweight="bold")
        plt.colorbar(im_sr, ax=axes[1, 0], label="(∂v_y/∂x) / (-3Ω/2)")

        ftot = r0["derived_2d"]["flux_tot"]
        fkin = r0["derived_2d"]["flux_kin"]
        fcol = r0["derived_2d"]["flux_coll"]
        b0 = r0["summary"]["b_edge_m"]
        ex_m = (d0["x"] >= -b0 - 4500.0) & (d0["x"] <= -b0 + 1500.0)
        y_orb = d0["y"] / lam0
        kern = np.ones(5) / 5.0
        axes[1, 1].plot(y_orb, np.convolve(np.mean(fkin[:, ex_m], axis=1), kern, mode="same"), label="Kinetic Reynolds flux", lw=1.4)
        axes[1, 1].plot(y_orb, np.convolve(np.mean(fcol[:, ex_m], axis=1), kern, mode="same"), label="Collisional nonlocal flux", lw=1.4)
        axes[1, 1].plot(y_orb, np.convolve(np.mean(ftot[:, ex_m], axis=1), kern, mode="same"), "k-", label="Total radial angular momentum flux", lw=2.0)
        axes[1, 1].axhline(0.0, color="red", ls="--", lw=1.0, label="Flux reversal (negative diffusion)")
        axes[1, 1].set_xlim(0.0, min(8.0, r0["metrics"]["max_orb"]))
        axes[1, 1].set_xlabel("Orbits Downstream of Daphnis")
        axes[1, 1].set_ylabel("Radial Angular Momentum Flux (kg/s²)")
        axes[1, 1].set_title("D. Angular Momentum Luminosity Reversal Inside Compressed Crests", fontweight="bold")
        axes[1, 1].grid(alpha=0.3)
        axes[1, 1].legend(fontsize=8)

        plt.tight_layout()
        plt.savefig(fig_dir / "fig2_q1_pullback.png", dpi=160)
        plt.close(fig)

    # =========================================================================
    # FIGURE 3: Question 2 — Why the Wavy Edges Appear Brighter
    # =========================================================================
    if "B1_wake_incl_sg" in runs and "B2_wake_incl_nosg" in runs:
        fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.2))

        rB1, rB2 = runs["B1_wake_incl_sg"], runs["B2_wake_incl_nosg"]
        rm1, rm2 = rB1["ray_mod"], rB2["ray_mod"]
        lamB = rB1["summary"]["lambda_m"]
        y_arr = np.linspace(rm1["y0"], rm1["y1"], rm1["ny"])
        y_idx = (y_arr >= 0.35 * lamB) & (y_arr <= 2.6 * lamB)
        im1, im2 = rm1["I_F"][y_idx, :].T, rm2["I_F"][y_idx, :].T
        vmax = max(np.percentile(im1[im1 > 0], 99.5), np.percentile(im2[im2 > 0], 99.5))

        axes[0, 0].imshow(im1, origin="lower", aspect="auto", cmap="gray",
                          extent=[y_arr[y_idx][0]/lamB, y_arr[y_idx][-1]/lamB, rm1["x0"]/1e3, rm1["x1"]/1e3], vmin=0, vmax=vmax)
        axes[0, 0].set_title("A. Tier B1 (SG ON, R=2.2m): Self-Gravity Wakes Shredded in Edge", fontweight="bold")
        axes[0, 0].set_xlabel("Orbits Downstream of Daphnis")
        axes[0, 0].set_ylabel("Radial Position x (km)")

        axes[0, 1].imshow(im2, origin="lower", aspect="auto", cmap="gray",
                          extent=[y_arr[y_idx][0]/lamB, y_arr[y_idx][-1]/lamB, rm2["x0"]/1e3, rm2["x1"]/1e3], vmin=0, vmax=vmax)
        axes[0, 1].set_title("B. Tier B2 (SG OFF, R=2.2m): Uniform Ring, Lower Contrast", fontweight="bold")
        axes[0, 1].set_xlabel("Orbits Downstream of Daphnis")
        axes[0, 1].set_ylabel("Radial Position x (km)")

        # Panel C: Absolute I/F & Sunlit Fraction across radial slice at Crest 2 (orb 1.2–1.4)
        ry_cr = (y_arr >= 1.15 * lamB) & (y_arr <= 1.45 * lamB)
        rx_b = np.linspace(rm1["x0"], rm1["x1"], rm1["nx"])
        bg_m = (rx_b >= -2.10e3) & (rx_b <= -1.90e3)
        if_sg = np.mean(rm1["I_F"][ry_cr, :], axis=0)
        if_no = np.mean(rm2["I_F"][ry_cr, :], axis=0)
        axes[1, 0].plot(rx_b / 1e3, if_sg, "b-", lw=2.2, label=f"SG ON (B1): bg I/F={np.mean(if_sg[bg_m]):.3f}, τ_phot_bg={all_metrics['B1_wake_incl_sg']['tau_phot_bg']:.3f}")
        axes[1, 0].plot(rx_b / 1e3, if_no, "r--", lw=2.0, label=f"SG OFF (B2): bg I/F={np.mean(if_no[bg_m]):.3f}, τ_phot_bg={all_metrics['B2_wake_incl_nosg']['tau_phot_bg']:.3f}")
        axes[1, 0].axvline(-1.5, color="green", ls="-.", lw=1.0, label="Unperturbed gap edge (-b)")
        axes[1, 0].set_xlim(-2.15, -1.35)
        axes[1, 0].set_xlabel("Radial Position x (km)")
        axes[1, 0].set_ylabel("3D Ray-Traced Reflectance I/F (B'=15°)")
        axes[1, 0].set_title("C. Self-Gravity Wakes Darken Background; Edge Disruption Restores Brightness", fontweight="bold")
        axes[1, 0].grid(alpha=0.3)
        axes[1, 0].legend(fontsize=8)

        # Panel D: Quantitative brightness ratio comparison (Crest moderate-Sun vs Equinox)
        q2_keys = [k for k in ["B1_wake_incl_sg", "B2_wake_incl_nosg", "B3_wake_copl_sg",
                               "B4_smallR_sg", "B5_largeR_sg", "B6_poly_sg",
                               "A1_base_incl_sg", "A7_ecc_incl_sg", "A8_long_10orb_sg"] if k in runs]
        xp = np.arange(len(q2_keys))
        w = 0.27
        cr_r = [all_metrics[k]["bright_crest_ratio_mod"] for k in q2_keys]
        pk_r = [all_metrics[k]["bright_peak_ratio_mod"] for k in q2_keys]
        lit_r = [all_metrics[k]["lit_crest_mod"] / max(1e-6, all_metrics[k]["lit_bg_mod"]) for k in q2_keys]
        axes[1, 1].bar(xp - w, cr_r, width=w, label="Crest mean I/F / bg (B'=15°)")
        axes[1, 1].bar(xp,     pk_r, width=w, label="Crest 95th-pct I/F / bg (B'=15°)")
        axes[1, 1].bar(xp + w, lit_r, width=w, label="3D Sunlit fraction boost (edge/bg)")
        axes[1, 1].axhline(1.0, color="k", ls="--", lw=1.0)
        axes[1, 1].set_xticks(xp)
        axes[1, 1].set_xticklabels(q2_keys, rotation=32, ha="right", fontsize=7.8)
        axes[1, 1].set_ylabel("Edge Crest / Interior A-Ring Ratio")
        axes[1, 1].set_title("D. Moderate-Sun Edge Brightening & 3D De-Shadowing (Equinox: 6–21×)", fontweight="bold")
        axes[1, 1].grid(axis="y", alpha=0.3)
        axes[1, 1].legend(fontsize=8)

        plt.tight_layout()
        plt.savefig(fig_dir / "fig3_q2_brightness.png", dpi=160)
        plt.close(fig)

    # =========================================================================
    # FIGURE 4: Question 3 — Vertical Splashing, Shadow Heights & Damping Rate
    # =========================================================================
    q3_keys = [k for k in ["A8_long_10orb_sg", "A9_long_10orb_copl_sg", "A7_ecc_incl_sg",
                           "A1_base_incl_sg", "A2_coplanar_sg", "A3_incl_nosg", "A6_poly_sg"] if k in runs]
    if q3_keys:
        fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.4))

        for k in q3_keys:
            p = runs[k]["profile"]
            ls = "--" if "copl" in k else "-"
            lw = 2.2 if k in ("A8_long_10orb_sg", "A9_long_10orb_copl_sg", "A1_base_incl_sg") else 1.4
            axes[0, 0].plot(p["orbits"], p["z_p99_edge_m"], ls=ls, lw=lw, label=k)
        axes[0, 0].axhspan(500, 1500, color="gold", alpha=0.18, label="Cassini equinox shadows (0.5–1.5 km)")
        axes[0, 0].set_xlim(0.0, 10.2 if "A8_long_10orb_sg" in runs else 5.2)
        axes[0, 0].set_xlabel("Orbits Downstream of Daphnis")
        axes[0, 0].set_ylabel("Vertical Edge Height z₉₉ (m)")
        axes[0, 0].set_title("A. Vertical Wave Growth, 0.5–1.5 km Peak & Downstream Damping", fontweight="bold")
        axes[0, 0].grid(alpha=0.3)
        axes[0, 0].legend(fontsize=7.3, ncol=2)

        # Panel B: Collisional vertical kinetic energy rate dEz/dt (heating vs damping!)
        d_keys = [x for x in [("A8_long_10orb_sg", "tab:blue"), ("A9_long_10orb_copl_sg", "tab:orange"), ("A1_base_incl_sg", "tab:green")] if x[0] in runs]
        for k, col in d_keys:
            d = runs[k]["diag"]
            lam = runs[k]["summary"]["lambda_m"]
            b0 = runs[k]["summary"]["b_edge_m"]
            ex_m = (d["x"] >= -b0 - 4500.0) & (d["x"] <= -b0 + 2000.0)
            dez_rate = np.sum(d["f"]["coll_dEz"][:, ex_m], axis=1) / d["coll_dt"]
            kern = np.ones(7) / 7.0
            axes[0, 1].plot(d["y"] / lam, np.convolve(dez_rate, kern, mode="same"), color=col, lw=1.8, label=k)
        axes[0, 1].axhline(0.0, color="k", ls="--", lw=1.0)
        axes[0, 1].set_xlim(0.0, 10.0 if "A8_long_10orb_sg" in runs else 5.0)
        axes[0, 1].set_xlabel("Orbits Downstream of Daphnis")
        axes[0, 1].set_ylabel("Net Collisional Vertical Power dE_z/dt (W/bin)")
        axes[0, 1].set_title("B. Vertical Energy Budget: Crest Splashing (>0) vs Midplane Damping (<0)", fontweight="bold")
        axes[0, 1].grid(alpha=0.3)
        axes[0, 1].legend(fontsize=8)

        # Panel C: Per-crest height decay & exponential damping fit
        c_keys = [k for k in ["A8_long_10orb_sg", "A9_long_10orb_copl_sg", "A7_ecc_incl_sg",
                              "A1_base_incl_sg", "A2_coplanar_sg", "A6_poly_sg"] if k in runs]
        for k in c_keys:
            zs = all_metrics[k]["crest_z99_m"]
            os_c = np.arange(1, len(zs) + 1)
            td = all_metrics[k]["n_damp_z99_orbits"]
            lbl = f"{k} (τ_d={td:.1f} orb)" if np.isfinite(td) else k
            ls = "--" if "copl" in k else "-"
            axes[1, 0].plot(os_c, zs, "o" + ls, lw=1.8, markersize=4.5, label=lbl)
        axes[1, 0].axhspan(500, 1500, color="gold", alpha=0.16)
        axes[1, 0].set_yscale("log")
        axes[1, 0].set_xlabel("Downstream Wave Crest Number")
        axes[1, 0].set_ylabel("Peak Crest Height z₉₉ (m, log scale)")
        axes[1, 0].set_title("C. Crest-by-Crest Vertical Evolution & Exponential Damping Scale", fontweight="bold")
        axes[1, 0].grid(True, which="both", alpha=0.3)
        axes[1, 0].legend(fontsize=7.5)

        # Panel D: Polydisperse size segregation in vertical splashing
        poly_runs = [k for k in ["A6_poly_sg", "B6_poly_sg"] if k in runs]
        for idx_p, k in enumerate(poly_runs):
            p = runs[k]["profile"]
            scale_norm = 1.0 if idx_p == 0 else (21000.0 / runs[k]["summary"]["b_edge_m"])
            ratio = all_metrics[k]["z_small_to_large"]
            axes[1, 1].plot(p["orbits"], p["z_rms_small_m"] * scale_norm, "-", lw=2.0,
                            label=f"{k}: Small R ≤ R_mid (small/large = {ratio:.2f}×)")
            axes[1, 1].plot(p["orbits"], p["z_rms_large_m"] * scale_norm, "--", lw=1.8,
                            label=f"{k}: Large R > R_mid")
        axes[1, 1].set_xlim(0.0, 5.0)
        axes[1, 1].set_xlabel("Orbits Downstream of Daphnis")
        axes[1, 1].set_ylabel("Vertical RMS Scale Height z_rms (scaled to 1:1 m)")
        axes[1, 1].set_title("D. Size Segregation: Small Particles Splash Higher (Equipartition)", fontweight="bold")
        axes[1, 1].grid(alpha=0.3)
        axes[1, 1].legend(fontsize=8)

        plt.tight_layout()
        plt.savefig(fig_dir / "fig4_q3_vertical_splashing.png", dpi=160)
        plt.close(fig)

    # =========================================================================
    # FIGURE 5: Pre-Equilibration Shearing Box Self-Gravity Wakes Validation
    # =========================================================================
    sb_sg = run_dir / "val_sbox_sg_sbox.bin"
    sb_no = run_dir / "val_sbox_nosg_sbox.bin"
    if sb_sg.exists() and sb_no.exists():
        d_sg = load_sbox(sb_sg)
        d_no = load_sbox(sb_no)
        fig, axes = plt.subplots(1, 2, figsize=(11, 5))
        for ax, dat, title in [
            (axes[0], d_no, f"Self-Gravity OFF (600m×600m, R=2m, τ=0.50)\nc_r={d_no['cr']*1e3:.2f} mm/s, c_z/c_r={d_no['cz']/d_no['cr']:.2f}, τ_phot={d_no['tau_phot']:.3f}"),
            (axes[1], d_sg, f"Self-Gravity ON (Trailing Wakes, ρ_p=330 kg/m³)\nc_r={d_sg['cr']*1e3:.2f} mm/s, Q={d_sg['Q']:.2f}, pitch={d_sg['pitch_deg']:.1f}°, τ_phot={d_sg['tau_phot']:.3f}"),
        ]:
            h, _, _ = np.histogram2d(dat["x"], dat["y"], bins=128, range=[[0, dat["Lx"]], [0, dat["Ly"]]])
            ax.imshow(h.T, origin="lower", cmap="inferno", extent=[0, dat["Lx"], 0, dat["Ly"]])
            ax.set_title(title, fontweight="bold")
            ax.set_xlabel("Radial x (m)")
            ax.set_ylabel("Azimuthal y (m)")
        plt.tight_layout()
        plt.savefig(fig_dir / "fig5_shearing_box_wakes.png", dpi=160)
        plt.close(fig)

    print(f"\nSaved polished figures and metrics_table.json to {fig_dir}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, required=True)
    ap.add_argument("--figures", type=Path, required=True)
    ap.add_argument("--ref", type=Path, default=Path("/home/node/work/ref"))
    args = ap.parse_args()
    make_figures(args.results, args.figures, args.ref)
