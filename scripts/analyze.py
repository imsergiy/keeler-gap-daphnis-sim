#!/usr/bin/env python3
"""
Scientific analysis and figure generation for the Keeler Gap / Daphnis simulations.
Unbiased extraction of Q1 (semimajor-axis pullback), Q2 (wavy-edge brightening),
and Q3 (vertical splashing & damping), isolating self-gravity and particle-size effects.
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

DIAG_FIELD_NAMES = [
    "count", "mass", "area",
    "vx", "vy", "vxvy",
    "coll_flux", "coll_dEz",
]


def load_summary(path: Path):
    with open(path) as f:
        return json.load(f)


def load_profile(path: Path):
    cols = {}
    with open(path) as f:
        reader = csv.DictReader(f)
        for name in reader.fieldnames:
            cols[name] = []
        for row in reader:
            for name in reader.fieldnames:
                cols[name].append(float(row[name]))
    return {k: np.array(v, dtype=np.float64) for k, v in cols.items()}


def load_diag(path: Path):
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


def load_ray(path: Path):
    with open(path, "rb") as f:
        nx, ny = struct.unpack("<2i", f.read(8))
        x0, x1, y0, y1 = struct.unpack("<4d", f.read(32))
        buf = np.frombuffer(f.read(), dtype=np.float32).reshape((3, ny, nx))
    return {
        "nx": nx, "ny": ny,
        "x0": x0, "x1": x1, "y0": y0, "y1": y1,
        "I_F": buf[0], "trans": buf[1], "lit": buf[2],
    }


def load_sbox(path: Path):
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


def block_mean_2d(arr: np.ndarray, by: int, bx: int) -> np.ndarray:
    ny, nx = arr.shape
    ny2 = (ny // by) * by
    nx2 = (nx // bx) * bx
    return arr[:ny2, :nx2].reshape(ny2 // by, by, nx2 // bx, bx).mean(axis=(1, 3))


def find_crest_peaks(orb: np.ndarray, z99: np.ndarray, zrms: np.ndarray, n_edge: np.ndarray):
    """Detect one true peak per orbital wavelength without splitting peaks across fixed bin boundaries."""
    valid = (orb >= 0.25) & (n_edge > 20)
    ov, zv, rv = orb[valid], z99[valid], zrms[valid]
    if len(ov) < 5:
        return [], [], []
    # Smooth slightly (3-bin moving average) only for peak localization, then read unsmoothed peak height
    zs = np.convolve(zv, np.ones(3) / 3.0, mode="same")
    # Greedy non-maximum suppression with minimum spacing 0.65 orbits
    order = np.argsort(zs)[::-1]
    chosen = []
    for idx in order:
        o = ov[idx]
        if all(abs(o - ov[c]) >= 0.65 for c in chosen):
            chosen.append(idx)
    chosen.sort()
    # Refine each peak to the local maximum within +/- 0.25 orbits
    crest_o, crest_z99, crest_zrms = [], [], []
    for c in chosen:
        win = np.abs(ov - ov[c]) <= 0.25
        sub_i = int(np.argmax(zv[win]))
        crest_o.append(float(ov[win][sub_i]))
        crest_z99.append(float(zv[win][sub_i]))
        crest_zrms.append(float(rv[win][sub_i]))
    return crest_o, crest_z99, crest_zrms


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

    # --- Q1: Unbiased Semimajor-Axis Pullback measured directly against -b_edge ---
    # Subtract ONLY the exact static quantile offset of an unperturbed uniform band of width 0.30*ring_w
    # (never subtract upstream osculating X inside Daphnis's potential well!)
    edge_band_w = 0.30 * ring_w
    static_p98_off = 0.02 * edge_band_w
    static_p95_off = 0.05 * edge_band_w

    def mean_pb(o_lo, o_hi, col="pullback_p98_m", static_off=static_p98_off):
        m = (orb >= o_lo) & (orb <= o_hi) & (p["n_edge"] > 20)
        return float(np.mean(p[col][m]) - static_off) if np.any(m) else None

    pb_1 = mean_pb(0.8, 1.2)
    pb_3 = mean_pb(2.8, 3.2)
    pb_45_98 = mean_pb(3.8, min(5.0, max_orb - 0.1))
    pb_end_98 = mean_pb(max_orb - 2.15, max_orb - 0.15)
    pb_end_95 = mean_pb(max_orb - 2.15, max_orb - 0.15, "pullback_p95_m", static_p95_off)

    # Eulerian shear reversal, angular momentum flux, and independent half-tau edge pullback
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

    y_orb_d = d["y"] / lam
    x_half_edge = np.full(d["ny"], -b_edge)
    for j in range(d["ny"]):
        idx_ring = np.where(tau_2d[j] > 0.25)[0]
        if len(idx_ring) > 0:
            x_half_edge[j] = d["x"][idx_ring[-1]]
    # Average over an exact 2.00-orbit integer window to cancel radial wave-phase oscillation
    m_d_end = (y_orb_d >= max_orb - 2.15) & (y_orb_d <= max_orb - 0.15)
    pb_tau_edge_end = float(np.mean((-x_half_edge[m_d_end]) - b_edge)) if np.any(m_d_end) else None

    ym_2d = y_orb_d[:, None]
    xm_2d = d["x"][None, :]
    edge_mask = (ym_2d >= 0.3) & (ym_2d <= min(4.8, max_orb - 0.2)) & (xm_2d >= -b_edge - 0.35 * ring_w) & (xm_2d <= -b_edge + 0.25 * b_edge) & (tau_2d > 0.08)
    frac_shear_rev = float(np.mean(shear_ratio[edge_mask] < 0.0)) if np.any(edge_mask) else 0.0
    frac_flux_rev = float(np.mean(flux_tot[edge_mask] < 0.0)) if np.any(edge_mask) else 0.0

    # --- Q2: Unbiased Brightness & Wake-Disruption Decomposition ---
    # Map Eulerian 24-snapshot dynamical optical depth tau_2d onto ray-traced grid so crest masks
    # are defined purely by physical surface density (ZERO Monte Carlo selection bias on noisy I_F!).
    rx = np.linspace(rmod["x0"], rmod["x1"], rmod["nx"])
    ry = np.linspace(rmod["y0"], rmod["y1"], rmod["ny"])
    ry_orb = ry / lam

    # Nearest-grid lookup of Eulerian tau_2d onto ray pixels
    ix_map = np.clip(np.searchsorted(d["x"], rx), 0, d["nx"] - 1)
    iy_map = np.clip(np.searchsorted(d["y"], ry), 0, d["ny"] - 1)
    tau_on_ray = tau_2d[np.ix_(iy_map, ix_map)]

    y_sel = (ry_orb >= 0.5) & (ry_orb <= min(4.5, max_orb - 0.3))
    x_edge_band = (rx >= -b_edge - 0.35 * ring_w) & (rx <= -b_edge + 0.20 * b_edge)
    x_bg_band   = (rx >= -b_edge - 0.85 * ring_w) & (rx <= -b_edge - 0.50 * ring_w)

    # Spatially defined regions:
    # - bg_mask: unperturbed interior A ring
    # - edge_crest_mask: compressed wavy edge crests (tau_dyn >= 0.65 inside edge band)
    # - edge_all_mask: all ring material in wavy edge band (tau_dyn >= 0.35, excluding empty gap vacuum)
    mask_2d_y = y_sel[:, None]
    bg_mask         = mask_2d_y & x_bg_band[None, :]
    edge_crest_mask = mask_2d_y & x_edge_band[None, :] & (tau_on_ray >= 0.65)
    edge_all_mask   = mask_2d_y & x_edge_band[None, :] & (tau_on_ray >= 0.35)

    mu_cam_mod = np.sin(np.deg2rad(20.0))
    if_bg_mod     = float(np.mean(rmod["I_F"][bg_mask]))
    if_crest_mod  = float(np.mean(rmod["I_F"][edge_crest_mask]))
    if_edge_mod   = float(np.mean(rmod["I_F"][edge_all_mask]))
    lit_bg_mod    = float(np.mean(rmod["lit"][bg_mask]))
    lit_crest_mod = float(np.mean(rmod["lit"][edge_crest_mask]))
    lit_edge_mod  = float(np.mean(rmod["lit"][edge_all_mask]))

    tau_phot_bg    = float(-mu_cam_mod * np.log(np.clip(np.mean(rmod["trans"][bg_mask]), 1e-4, 0.9999)))
    tau_phot_crest = float(-mu_cam_mod * np.log(np.clip(np.mean(rmod["trans"][edge_crest_mask]), 1e-4, 0.9999)))
    tau_phot_edge  = float(-mu_cam_mod * np.log(np.clip(np.mean(rmod["trans"][edge_all_mask]), 1e-4, 0.9999)))
    tau_dyn_bg     = float(np.mean(tau_on_ray[bg_mask]))
    tau_dyn_crest  = float(np.mean(tau_on_ray[edge_crest_mask]))
    tau_dyn_edge   = float(np.mean(tau_on_ray[edge_all_mask]))

    bright_crest_ratio_mod = if_crest_mod / max(1e-6, if_bg_mod)
    bright_edge_ratio_mod  = if_edge_mod / max(1e-6, if_bg_mod)

    # Grazing equinox brightness: 4x4 spatial superpixels (512 rays/superpixel -> <2% shot noise)
    eq_if_blk  = block_mean_2d(req_lo["I_F"], 4, 4)
    eq_tau_blk = block_mean_2d(tau_on_ray, 4, 4)
    ry_blk = block_mean_2d(ry_orb[:, None] * np.ones((1, len(rx))), 4, 4)[:, 0]
    rx_blk = block_mean_2d(np.ones((len(ry), 1)) * rx[None, :], 4, 4)[0, :]
    y_blk_sel = (ry_blk >= 0.5) & (ry_blk <= min(4.5, max_orb - 0.3))
    bg_blk   = y_blk_sel[:, None] & ((rx_blk >= -b_edge - 0.85 * ring_w) & (rx_blk <= -b_edge - 0.50 * ring_w))[None, :]
    edge_blk = y_blk_sel[:, None] & ((rx_blk >= -b_edge - 0.35 * ring_w) & (rx_blk <= -b_edge + 0.20 * b_edge))[None, :] & (eq_tau_blk >= 0.20)
    if_bg_eq = float(np.mean(eq_if_blk[bg_blk]))
    if_edge_mean_eq = float(np.mean(eq_if_blk[edge_blk])) if np.any(edge_blk) else 0.0
    if_edge_p95_eq  = float(np.percentile(eq_if_blk[edge_blk], 95)) if np.any(edge_blk) else 0.0
    bright_mean_ratio_eq = if_edge_mean_eq / max(1e-6, if_bg_eq)
    bright_peak_ratio_eq = if_edge_p95_eq / max(1e-6, if_bg_eq)

    # --- Q3: Clean Local-Maxima Crest Detection & Exponential Damping Fit ---
    crest_orbs, crest_z99, crest_zrms = find_crest_peaks(orb, p["z_p99_edge_m"], p["z_rms_edge_m"], p["n_edge"])
    n_damp_z99 = None
    n_damp_zrms = None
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

    is_poly = (s["q_size"] > 0.0 and s["r_max_m"] > s["r_min_m"] * 1.0001)
    if is_poly:
        m_seg = (orb >= 0.5) & (orb <= min(4.5, max_orb - 0.2)) & (p["z_rms_large_m"] > 0)
        z_small_to_large = float(np.mean(p["z_rms_small_m"][m_seg] / np.maximum(1e-6, p["z_rms_large_m"][m_seg]))) if np.any(m_seg) else 1.0
    else:
        z_small_to_large = None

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
            "pb_45orb_p98_m": pb_45_98,
            "pb_end_p98_m": pb_end_98, "pb_end_p95_m": pb_end_95,
            "pb_tau_edge_end_m": pb_tau_edge_end,
            "pb_end_over_b": (pb_end_98 / b_edge) if pb_end_98 is not None else None,
            "frac_shear_reversed": frac_shear_rev, "frac_flux_reversed": frac_flux_rev,
            "tau_dyn_bg": tau_dyn_bg, "tau_dyn_edge": tau_dyn_edge, "tau_dyn_crest": tau_dyn_crest,
            "tau_phot_bg": tau_phot_bg, "tau_phot_edge": tau_phot_edge, "tau_phot_crest": tau_phot_crest,
            "wake_eff_bg": tau_phot_bg / max(1e-6, tau_dyn_bg),
            "wake_eff_edge": tau_phot_edge / max(1e-6, tau_dyn_edge),
            "if_bg_mod": if_bg_mod, "if_edge_mod": if_edge_mod, "if_crest_mod": if_crest_mod,
            "bright_edge_ratio_mod": bright_edge_ratio_mod,
            "bright_crest_ratio_mod": bright_crest_ratio_mod,
            "lit_bg_mod": lit_bg_mod, "lit_edge_mod": lit_edge_mod, "lit_crest_mod": lit_crest_mod,
            "bright_mean_ratio_eq": bright_mean_ratio_eq,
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


def make_figures(run_dir: Path, fig_dir: Path, ref_dir: Path | None):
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
        json.dump(all_metrics, f, indent=2, allow_nan=False)

    print("\n=== UNBIASED QUANTITATIVE SUMMARY TABLE ===")
    hdr = f"{'Run':<20} {'b(km)':>5} {'SG':>2} {'Zd(m)':>5} {'R(m)':>8} {'PB_p98':>7} {'PB_tau':>7} {'IF_cr':>6} {'lit+':>6} {'IF_eq':>6} {'z99(m)':>7} {'tdamp':>5}"
    print(hdr)
    print("-" * len(hdr))
    for n in names:
        m = all_metrics[n]
        r_str = f"{m['r_min_m']:.1f}" if m["q_size"] <= 0 else f"{m['r_min_m']:.1f}-{m['r_max_m']:.1f}"
        td = f"{m['n_damp_z99_orbits']:5.2f}" if m["n_damp_z99_orbits"] is not None else "  n/a"
        pb_t = f"{m['pb_tau_edge_end_m']:7.1f}" if m["pb_tau_edge_end_m"] is not None else "    n/a"
        lit_pct = 100.0 * (m["lit_crest_mod"] / max(1e-6, m["lit_bg_mod"]) - 1.0)
        print(f"{n:<20} {m['b_edge_km']:5.1f} {int(m['sg']):2d} {m['z_daphnis_m']:5.0f} {r_str:>8} "
              f"{m['pb_end_p98_m']:7.1f} {pb_t} "
              f"{m['bright_crest_ratio_mod']:6.2f} {lit_pct:+5.1f}% {m['bright_peak_ratio_eq']:6.2f} "
              f"{m['max_z99_m']:7.1f} {td}")

    # =========================================================================
    # FIGURE 1: Real Cassini Observations vs 3D Particle-Level Ray-Traced Views
    # =========================================================================
    mod_key = "A6_b21_incl_sg" if "A6_b21_incl_sg" in runs else ("A1_incl_sg_10orb" if "A1_incl_sg_10orb" in runs else None)
    eq_key  = "A1_incl_sg_10orb" if "A1_incl_sg_10orb" in runs else mod_key
    if mod_key is not None:
        pia1 = (ref_dir / "PIA08319.jpg") if ref_dir else None
        pia2 = (ref_dir / "Daphnis_edge_wave_shadows.jpg") if ref_dir else None
        has_refs = bool(pia1 and pia1.exists() and pia2 and pia2.exists())
        nrows = 4 if has_refs else 2
        fig, axes = plt.subplots(nrows, 1, figsize=(13.5, 2.75 * nrows))
        idx_ax = 0

        if has_refs:
            axes[idx_ax].imshow(np.asarray(Image.open(pia1).convert("L")), cmap="gray")
            axes[idx_ax].set_title("A. Cassini Observation PIA08319 (Moderate Sun: Bright Wavy Edges Along Keeler Gap)", loc="left", fontweight="bold")
            axes[idx_ax].axis("off")
            idx_ax += 1

        rm = runs[mod_key]["ray_mod"]
        img_mod = np.flipud(rm["I_F"]).T
        vmax_m = np.percentile(img_mod[img_mod > 0], 99.5) if np.any(img_mod > 0) else 1.0
        axes[idx_ax].imshow(img_mod, cmap="gray", origin="upper", aspect="auto",
                            extent=[rm["y1"]/1e3, rm["y0"]/1e3, rm["x1"]/1e3, rm["x0"]/1e3], vmin=0.0, vmax=vmax_m)
        lbl_b = "B" if has_refs else "A"
        axes[idx_ax].set_title(f"{lbl_b}. 3D Ray-Traced Simulation ({mod_key}, Moderate Sun B'=15°, 32 spp) — Bright Wavy Edge & Trailing Density Crests", loc="left", fontweight="bold")
        axes[idx_ax].set_ylabel("x (km)")
        axes[idx_ax].set_xlabel("Downstream Distance from Daphnis y (km)  [← Leading Inner-Edge Waves]")
        idx_ax += 1

        if has_refs:
            axes[idx_ax].imshow(np.asarray(Image.open(pia2).convert("L")), cmap="gray")
            axes[idx_ax].set_title("C. Cassini Equinox Observation (Low Sun Near Ring Plane: Vertical Wave Shadows & Damping)", loc="left", fontweight="bold")
            axes[idx_ax].axis("off")
            idx_ax += 1

        re = runs[eq_key]["ray_eq_med"]
        img_eq = np.flipud(re["I_F"]).T
        vmax_e = np.percentile(img_eq[img_eq > 0], 99.2) if np.any(img_eq > 0) else 1.0
        axes[idx_ax].imshow(np.power(np.clip(img_eq / max(1e-6, vmax_e), 0, 1), 0.65),
                            cmap="gray", origin="upper", aspect="auto",
                            extent=[re["y1"]/1e3, re["y0"]/1e3, re["x1"]/1e3, re["x0"]/1e3], vmin=0.0, vmax=1.0)
        lbl_d = "D" if has_refs else "B"
        axes[idx_ax].set_title(f"{lbl_d}. 3D Ray-Traced Equinox Simulation ({eq_key}, Grazing Sun B'=6°, 32 spp) — Daphnis Needle Shadow, Bright Crests & Decay", loc="left", fontweight="bold")
        axes[idx_ax].set_ylabel("x (km)")
        axes[idx_ax].set_xlabel("Downstream Distance from Daphnis y (km)  [← Leading Inner-Edge Waves]")

        plt.tight_layout()
        plt.savefig(fig_dir / "fig1_cassini_comparison.png", dpi=160)
        plt.close(fig)

    # =========================================================================
    # FIGURE 2: Question 1 — Unbiased Semimajor-Axis Pullback & Flux Reversal
    # =========================================================================
    tierA_q1 = [k for k in ["A1_incl_sg_10orb", "A2_copl_sg_10orb", "A3_incl_nosg_10orb",
                            "A4_largeR_sg_10orb", "A5_poly_sg_10orb", "A6_b21_incl_sg"] if k in runs]
    if tierA_q1:
        fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.2))
        colors = plt.cm.tab10(np.linspace(0, 0.85, len(tierA_q1)))
        for c, k in zip(colors, tierA_q1):
            p = runs[k]["profile"]
            orb = p["orbits"]
            static_off = 0.02 * 0.30 * runs[k]["summary"]["ring_width_m"]
            pb_km = (p["pullback_p98_m"] - static_off) / 1e3
            lw = 2.2 if k in ("A1_incl_sg_10orb", "A2_copl_sg_10orb") else 1.5
            ls = "--" if "copl" in k else "-"
            axes[0, 0].plot(orb, pb_km, label=k, color=c, lw=lw, ls=ls)
        # Exact symmetric nonlinear collisionless flyby pullback (verified in Test 2a/2b!)
        axes[0, 0].axhline(0.360, color="k", ls=":", lw=1.3, label="Exact collisionless flyby b=17.5 km (0.36 km)")
        axes[0, 0].axhline(0.119, color="gray", ls=":", lw=1.2, label="Exact collisionless flyby b=21.0 km (0.12 km)")
        axes[0, 0].set_xlim(0.0, 10.1)
        axes[0, 0].set_xlabel("Orbits Downstream of Daphnis (y / 3πb)")
        axes[0, 0].set_ylabel("Unbiased Edge Pullback Δa (km)")
        axes[0, 0].set_title("A. Ring-Edge Semimajor-Axis Pullback vs Exact Collisionless Limit", fontweight="bold")
        axes[0, 0].grid(alpha=0.3)
        axes[0, 0].legend(loc="upper left", fontsize=7.6, ncol=2)

        all_pb_keys = [k for k in ["A2_copl_sg_10orb", "A1_incl_sg_10orb", "A3_incl_nosg_10orb",
                                   "A5_poly_sg_10orb", "A4_largeR_sg_10orb", "A6_b21_incl_sg",
                                   "B3_wake_smallR_sg", "B1_wake_incl_sg", "B2_wake_incl_nosg", "B4_wake_poly_sg"] if k in runs]
        xp = np.arange(len(all_pb_keys))
        w_pb = 0.38
        vals_tau = [100.0 * all_metrics[k]["pb_tau_edge_end_m"] / (all_metrics[k]["b_edge_km"] * 1e3) for k in all_pb_keys]
        vals_p98 = [100.0 * all_metrics[k]["pb_end_over_b"] for k in all_pb_keys]
        axes[0, 1].bar(xp - 0.5 * w_pb, vals_tau, width=w_pb, color="#1f77b4", edgecolor="black", alpha=0.90, label="Dense edge pullback (τ=0.25 contour)")
        axes[0, 1].bar(xp + 0.5 * w_pb, vals_p98, width=w_pb, color="#ff7f0e", edgecolor="black", alpha=0.85, label="Outer 2% fringe (p98; viscous/wake spread)")
        axes[0, 1].axhline(0.0, color="k", lw=0.8)
        axes[0, 1].axhline(100.0 * 0.360 / 17.5, color="k", ls="--", lw=1.1, label="Collisionless flyby b=17.5 km (2.06%)")
        axes[0, 1].axhline(100.0 * 0.119 / 21.0, color="gray", ls=":", lw=1.1, label="Collisionless flyby b=21.0 km / Tier B (0.57%)")
        axes[0, 1].set_xticks(xp)
        axes[0, 1].set_xticklabels(all_pb_keys, rotation=34, ha="right", fontsize=7.8)
        axes[0, 1].set_ylabel("Final Unbiased Pullback Δa / b (%)")
        axes[0, 1].set_ylim(-7.3, 9.5)
        axes[0, 1].set_title("B. Dense Edge Pulls Back; Large R & Wakes Spread Outer Fringe", fontweight="bold")
        axes[0, 1].grid(axis="y", alpha=0.3)
        axes[0, 1].legend(fontsize=7.2, loc="upper right")

        r0 = runs["A1_incl_sg_10orb"] if "A1_incl_sg_10orb" in runs else runs[tierA_q1[0]]
        d0 = r0["diag"]
        lam0 = r0["summary"]["lambda_m"]
        b0 = r0["summary"]["b_edge_m"]
        sr = r0["derived_2d"]["shear_ratio"].T
        tau_m = r0["derived_2d"]["tau"].T
        sr_masked = np.where(tau_m > 0.05, sr, np.nan)
        im_sr = axes[1, 0].imshow(sr_masked, origin="lower", aspect="auto", cmap="RdBu",
                                  extent=[d0["y0"]/lam0, d0["y1"]/lam0, d0["x0"]/1e3, d0["x1"]/1e3],
                                  vmin=-2.5, vmax=2.5)
        axes[1, 0].set_xlim(0.0, min(6.5, r0["metrics"]["max_orb"]))
        axes[1, 0].set_ylim(-(b0 + 7500) / 1e3, -(b0 - 3500) / 1e3)
        axes[1, 0].set_xlabel("Orbits Downstream of Daphnis")
        axes[1, 0].set_ylabel("Radial Position x (km)")
        axes[1, 0].set_title(f"C. Local Shear Ratio ({r0['metrics']['name']}): Red (<0) = Shear Reversal", fontweight="bold")
        plt.colorbar(im_sr, ax=axes[1, 0], label="(∂v_y/∂x) / (-3Ω/2)")

        ftot = r0["derived_2d"]["flux_tot"]
        fkin = r0["derived_2d"]["flux_kin"]
        fcol = r0["derived_2d"]["flux_coll"]
        ex_m = (d0["x"] >= -b0 - 4500.0) & (d0["x"] <= -b0 + 2000.0)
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
    # FIGURE 3: Question 2 — Unbiased Wavy-Edge Brightening & Wake Disruption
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
        axes[0, 0].set_title("A. Tier B1 (SG ON, R=2.2m, 32 spp): Self-Gravity Wakes Shredded", fontweight="bold")
        axes[0, 0].set_xlabel("Orbits Downstream of Daphnis")
        axes[0, 0].set_ylabel("Radial Position x (km)")

        axes[0, 1].imshow(im2, origin="lower", aspect="auto", cmap="gray",
                          extent=[y_arr[y_idx][0]/lamB, y_arr[y_idx][-1]/lamB, rm2["x0"]/1e3, rm2["x1"]/1e3], vmin=0, vmax=vmax)
        axes[0, 1].set_title("B. Tier B2 (SG OFF, R=2.2m, 32 spp): Uniform Background Ring", fontweight="bold")
        axes[0, 1].set_xlabel("Orbits Downstream of Daphnis")
        axes[0, 1].set_ylabel("Radial Position x (km)")

        # Panel C: Unbiased radial reflectance profile across Crest 2 (32 spp averaged over ~120 y-rows!)
        ry_cr = (y_arr >= 1.15 * lamB) & (y_arr <= 1.45 * lamB)
        rx_b = np.linspace(rm1["x0"], rm1["x1"], rm1["nx"])
        if_sg = np.mean(rm1["I_F"][ry_cr, :], axis=0)
        if_no = np.mean(rm2["I_F"][ry_cr, :], axis=0)
        m1, m2 = all_metrics["B1_wake_incl_sg"], all_metrics["B2_wake_incl_nosg"]
        axes[1, 0].plot(rx_b / 1e3, if_sg, "b-", lw=2.2,
                        label=f"SG ON (B1): bg I/F={m1['if_bg_mod']:.3f}, τ_phot_bg={m1['tau_phot_bg']:.3f}, crest/bg={m1['bright_crest_ratio_mod']:.2f}×")
        axes[1, 0].plot(rx_b / 1e3, if_no, "r--", lw=2.0,
                        label=f"SG OFF (B2): bg I/F={m2['if_bg_mod']:.3f}, τ_phot_bg={m2['tau_phot_bg']:.3f}, crest/bg={m2['bright_crest_ratio_mod']:.2f}×")
        axes[1, 0].axvline(-1.5, color="green", ls="-.", lw=1.0, label="Unperturbed gap edge (-b)")
        axes[1, 0].set_xlim(-2.15, -1.35)
        axes[1, 0].set_xlabel("Radial Position x (km)")
        axes[1, 0].set_ylabel("3D Ray-Traced Reflectance I/F (B'=15°)")
        axes[1, 0].set_title("C. Radial I/F Across Crest 2: Wakes Darken Background Ring", fontweight="bold")
        axes[1, 0].grid(alpha=0.3)
        axes[1, 0].legend(fontsize=7.8)

        # Panel D: Unbiased spatially-defined crest I/F ratio & background wake transparency factor
        q2_keys = [k for k in ["B1_wake_incl_sg", "B2_wake_incl_nosg", "B3_wake_smallR_sg", "B4_wake_poly_sg",
                               "A1_incl_sg_10orb", "A2_copl_sg_10orb", "A3_incl_nosg_10orb", "A6_b21_incl_sg"] if k in runs]
        xp = np.arange(len(q2_keys))
        w = 0.27
        cr_r = [all_metrics[k]["bright_crest_ratio_mod"] for k in q2_keys]
        ed_r = [all_metrics[k]["bright_edge_ratio_mod"] for k in q2_keys]
        wk_bg = [all_metrics[k]["wake_eff_bg"] for k in q2_keys]
        axes[1, 1].bar(xp - w, cr_r, width=w, label="Density-defined crest I/F / bg (B'=15°)")
        axes[1, 1].bar(xp,     ed_r, width=w, label="Mean edge-band I/F / bg (B'=15°)")
        axes[1, 1].bar(xp + w, wk_bg, width=w, label="Background wake factor (τ_phot/τ_dyn)_bg")
        axes[1, 1].axhline(1.0, color="k", ls="--", lw=1.0)
        axes[1, 1].set_ylim(0.0, 1.66)
        axes[1, 1].set_xticks(xp)
        axes[1, 1].set_xticklabels(q2_keys, rotation=32, ha="right", fontsize=7.8)
        axes[1, 1].set_ylabel("Unbiased Ratio")
        eq_vals = [all_metrics[k]["bright_peak_ratio_eq"] for k in q2_keys]
        axes[1, 1].set_title(
            f"D. Unbiased Brightness (32 spp; Equinox Peak: {min(eq_vals):.1f}–{max(eq_vals):.1f}×)",
            fontweight="bold",
        )
        axes[1, 1].grid(axis="y", alpha=0.3)
        axes[1, 1].legend(fontsize=7.5, loc="upper left")

        plt.tight_layout()
        plt.savefig(fig_dir / "fig3_q2_brightness.png", dpi=160)
        plt.close(fig)

    # =========================================================================
    # FIGURE 4: Question 3 — Vertical Splashing, Shadow Heights & Damping Rate
    # =========================================================================
    q3_keys = [k for k in ["A1_incl_sg_10orb", "A2_copl_sg_10orb", "A3_incl_nosg_10orb",
                           "A4_largeR_sg_10orb", "A5_poly_sg_10orb", "A6_b21_incl_sg"] if k in runs]
    if q3_keys:
        fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.4))

        for k in q3_keys:
            p = runs[k]["profile"]
            ls = "--" if "copl" in k else "-"
            lw = 2.2 if k in ("A1_incl_sg_10orb", "A2_copl_sg_10orb") else 1.4
            axes[0, 0].plot(p["orbits"], p["z_p99_edge_m"], ls=ls, lw=lw, label=k)
        axes[0, 0].axhspan(500, 1500, color="gold", alpha=0.18, label="Cassini equinox shadows (0.5–1.5 km)")
        axes[0, 0].set_xlim(0.0, 10.1)
        axes[0, 0].set_xlabel("Orbits Downstream of Daphnis")
        axes[0, 0].set_ylabel("Vertical Edge Height z₉₉ (m)")
        axes[0, 0].set_title("A. Vertical Wave Growth, 0.5–1.5 km Peak & Downstream Damping", fontweight="bold")
        axes[0, 0].grid(alpha=0.3)
        axes[0, 0].legend(fontsize=7.6, ncol=2)

        d_keys = [x for x in [("A1_incl_sg_10orb", "tab:blue"), ("A2_copl_sg_10orb", "tab:orange"), ("A3_incl_nosg_10orb", "tab:green")] if x[0] in runs]
        for k, col in d_keys:
            d = runs[k]["diag"]
            lam = runs[k]["summary"]["lambda_m"]
            b0 = runs[k]["summary"]["b_edge_m"]
            ex_m = (d["x"] >= -b0 - 4500.0) & (d["x"] <= -b0 + 2000.0)
            dez_rate = np.sum(d["f"]["coll_dEz"][:, ex_m], axis=1) / d["coll_dt"]
            kern = np.ones(7) / 7.0
            axes[0, 1].plot(d["y"] / lam, np.convolve(dez_rate, kern, mode="same"), color=col, lw=1.8, label=k)
        axes[0, 1].axhline(0.0, color="k", ls="--", lw=1.0)
        axes[0, 1].set_xlim(0.0, 10.0)
        axes[0, 1].set_xlabel("Orbits Downstream of Daphnis")
        axes[0, 1].set_ylabel("Net Collisional Vertical Power dE_z/dt (W/bin)")
        axes[0, 1].set_title("B. Vertical Energy Budget: Crest Splashing (>0) vs Midplane Damping (<0)", fontweight="bold")
        axes[0, 1].grid(alpha=0.3)
        axes[0, 1].legend(fontsize=8)

        for k in q3_keys:
            m = all_metrics[k]
            zs = m["crest_z99_m"]
            os_c = m["crest_orbs"]
            td = m["n_damp_z99_orbits"]
            lbl = f"{k} (τ_d={td:.1f} orb)" if td is not None else k
            ls = "--" if "copl" in k else "-"
            axes[1, 0].plot(os_c, zs, "o" + ls, lw=1.8, markersize=4.5, label=lbl)
        axes[1, 0].axhspan(500, 1500, color="gold", alpha=0.16)
        axes[1, 0].set_yscale("log")
        axes[1, 0].set_xlabel("Downstream Crest Position (Orbits)")
        axes[1, 0].set_ylabel("Peak Crest Height z₉₉ (m, log scale)")
        axes[1, 0].set_title("C. Crest-by-Crest Vertical Evolution & Exponential Damping Scale", fontweight="bold")
        axes[1, 0].grid(True, which="both", alpha=0.3)
        axes[1, 0].legend(fontsize=7.5)

        poly_runs = [k for k in ["A5_poly_sg_10orb", "B4_wake_poly_sg"] if k in runs]
        for k in poly_runs:
            p = runs[k]["profile"]
            scale_norm = 17500.0 / runs[k]["summary"]["b_edge_m"]
            ratio = all_metrics[k]["z_small_to_large"]
            axes[1, 1].plot(p["orbits"], p["z_rms_small_m"] * scale_norm, "-", lw=2.0,
                            label=f"{k}: Small R ≤ R_mid (small/large = {ratio:.2f}×)")
            axes[1, 1].plot(p["orbits"], p["z_rms_large_m"] * scale_norm, "--", lw=1.8,
                            label=f"{k}: Large R > R_mid")
        axes[1, 1].set_xlim(0.0, 6.0)
        axes[1, 1].set_xlabel("Orbits Downstream of Daphnis")
        axes[1, 1].set_ylabel("Vertical RMS Scale Height z_rms (scaled to b=17.5 km m)")
        axes[1, 1].set_title("D. Size Segregation: Small Particles Splash Higher (Equipartition)", fontweight="bold")
        axes[1, 1].grid(alpha=0.3)
        axes[1, 1].legend(fontsize=7.8)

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

    print(f"\nSaved unbiased figures and metrics_table.json to {fig_dir}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, required=True)
    ap.add_argument("--figures", type=Path, required=True)
    ap.add_argument("--ref", type=Path, default=None, help="Optional directory containing PIA08319.jpg and Daphnis_edge_wave_shadows.jpg")
    args = ap.parse_args()
    make_figures(args.results, args.figures, args.ref)
