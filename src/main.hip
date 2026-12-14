#include "sim_types.hpp"
#include "spatial_grid.hpp"
#include "collisions.hpp"
#include "pppm_gravity.hpp"
#include "shearing_box.hpp"
#include "diagnostics.hpp"
#include "upstream_inflow.hpp"

#include <chrono>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <random>
#include <vector>

namespace fs = std::filesystem;

// Compute Daphnis exact 3D gravitational acceleration on all active particles
__global__ void k_daphnis_accel(
    int n,
    const double* __restrict__ px, const double* __restrict__ py, const double* __restrict__ pz,
    const uint8_t* __restrict__ active,
    double xd, double yd, double zd, double gm_d, double r_soft2,
    double* __restrict__ ax, double* __restrict__ ay, double* __restrict__ az)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n || !active[i]) return;
    double dx = px[i] - xd;
    double dy = py[i] - yd;
    double dz = pz[i] - zd;
    double r2 = dx * dx + dy * dy + dz * dz + r_soft2;
    double inv_r = rsqrt(r2);
    double coeff = -gm_d * inv_r * inv_r * inv_r;
    ax[i] = coeff * dx;
    ay[i] = coeff * dy;
    az[i] = coeff * dz;
}

// Exact SEI Hill drift + streamline-matched inner A-ring boundary (x_ring_min) + exit/absorption handling
__global__ void k_stream_drift_and_bounds(
    int n, double omega, double dt, double cos_wt, double sin_wt,
    double x_ring_min, double x_dom_max, double y_min, double y_max, double y_blowback,
    double gm_d, double xd, double yd, double zd, double r_daphnis2,
    double* __restrict__ px, double* __restrict__ py, double* __restrict__ pz,
    double* __restrict__ vx, double* __restrict__ vy, double* __restrict__ vz,
    uint8_t* __restrict__ active,
    int* __restrict__ free_slots, int* __restrict__ free_count)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n || !active[i]) return;

    double xi = px[i], yi = py[i], zi = pz[i];
    double vxi = vx[i], vyi = vy[i], vzi = vz[i];

    sei_hill_drift(xi, yi, zi, vxi, vyi, vzi, omega, dt, cos_wt, sin_wt);

    // Check exit at downstream outlet, upstream blowback, or Daphnis impact
    double dxd = xi - xd, dyd = yi - yd, dzd = zi - zd;
    bool hit_moon = (dxd * dxd + dyd * dyd + dzd * dzd) < r_daphnis2;
    if (yi >= y_max || yi < y_min - y_blowback || xi > x_dom_max || hit_moon) {
        active[i] = 0;
        int pos = atomicAdd(free_count, 1);
        free_slots[pos] = i;
        return;
    }

    // Streamline-matched reflecting boundary at x_ring_min prevents artificial wave reflections
    double b_wall = -x_ring_min;
    double x_wall = x_ring_min;
    double vx_wall = 0.0;
    if (yi > 0.0) {
        double A_wall = 2.24 * gm_d / (omega * omega * b_wall * b_wall);
        double phi = (2.0 * yi) / (3.0 * b_wall);
        x_wall  = x_ring_min + A_wall * sin(phi);
        vx_wall = omega * A_wall * cos(phi);
    }
    if (xi < x_wall) {
        xi = 2.0 * x_wall - xi;
        if (vxi < vx_wall) {
            vxi = 2.0 * vx_wall - vxi;
        }
    }

    px[i] = xi; py[i] = yi; pz[i] = zi;
    vx[i] = vxi; vy[i] = vyi; vz[i] = vzi;
}

// Reorder SoA particle arrays into cell-sorted order for optimal GPU L2 cache locality
__global__ void k_reorder_soa(
    int n_sorted, const int* __restrict__ sorted_idx,
    const double* __restrict__ sx,  const double* __restrict__ sy,  const double* __restrict__ sz,
    const double* __restrict__ svx, const double* __restrict__ svy, const double* __restrict__ svz,
    const double* __restrict__ sax, const double* __restrict__ say, const double* __restrict__ saz,
    const float*  __restrict__ srad, const float* __restrict__ smass,
    double* __restrict__ dx,  double* __restrict__ dy,  double* __restrict__ dz,
    double* __restrict__ dvx, double* __restrict__ dvy, double* __restrict__ dvz,
    double* __restrict__ dax, double* __restrict__ day, double* __restrict__ daz,
    float*  __restrict__ drad, float* __restrict__ dmass, uint8_t* __restrict__ dact)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_sorted) return;
    int src = sorted_idx[i];
    dx[i] = sx[src];   dy[i] = sy[src];   dz[i] = sz[src];
    dvx[i] = svx[src]; dvy[i] = svy[src]; dvz[i] = svz[src];
    dax[i] = sax[src]; day[i] = say[src]; daz[i] = saz[src];
    drad[i] = srad[src]; dmass[i] = smass[src];
    dact[i] = 1;
}

// Live-reservoir inlet feeder: tracks equilibrated shearing-box tiles sliding across y_min at exact local shear speed
struct LiveInletFeeder {
    double x_ring_min = 0.0, ring_width = 0.0;
    double tile_lx = 0.0, tile_ly = 0.0;
    double y_min = 0.0;
    int    n_tiles_x = 1;
    int    n_res = 0;

    // Reservoir state on GPU (each reservoir particle slides in y at exact -1.5*Omega*x)
    double* res_x   = nullptr; // physical x in [x_ring_min, x_ring_max)
    double* res_y   = nullptr; // phase in [0, tile_ly)
    double* res_z   = nullptr;
    double* res_vx  = nullptr;
    double* res_vy  = nullptr; // full vy including -1.5*Omega*x
    double* res_vz  = nullptr;
    float*  res_rad = nullptr;
    float*  res_mass = nullptr;

    void init(const EquilibratedBox& eq, double x_min_ring, double r_width, double y_inlet) {
        x_ring_min = x_min_ring;
        ring_width = r_width;
        tile_lx = eq.Lx;
        tile_ly = eq.Ly;
        y_min = y_inlet;
        n_tiles_x = std::max(1, (int)std::ceil(ring_width / tile_lx));

        std::vector<double> hx, hy, hz, hvx, hvy, hvz;
        std::vector<float> hrad, hmass;
        int n_eq = (int)eq.x.size();
        hx.reserve(n_eq * n_tiles_x);
        hy.reserve(n_eq * n_tiles_x);
        hz.reserve(n_eq * n_tiles_x);
        hvx.reserve(n_eq * n_tiles_x);
        hvy.reserve(n_eq * n_tiles_x);
        hvz.reserve(n_eq * n_tiles_x);
        hrad.reserve(n_eq * n_tiles_x);
        hmass.reserve(n_eq * n_tiles_x);

        for (int tx = 0; tx < n_tiles_x; ++tx) {
            for (int i = 0; i < n_eq; ++i) {
                double px = x_ring_min + tx * tile_lx + eq.x[i];
                if (px >= x_ring_min + ring_width) continue;
                hx.push_back(px);
                hy.push_back(eq.y[i]);
                hz.push_back(eq.z[i]);
                hvx.push_back(eq.vx[i]);
                hvy.push_back(-1.5 * OMEGA_KEELER * px + eq.vy[i]);
                hvz.push_back(eq.vz[i]);
                hrad.push_back(eq.rad[i]);
                hmass.push_back(eq.mass[i]);
            }
        }
        n_res = (int)hx.size();
        HIP_CHECK(hipMalloc(&res_x,    n_res * sizeof(double)));
        HIP_CHECK(hipMalloc(&res_y,    n_res * sizeof(double)));
        HIP_CHECK(hipMalloc(&res_z,    n_res * sizeof(double)));
        HIP_CHECK(hipMalloc(&res_vx,   n_res * sizeof(double)));
        HIP_CHECK(hipMalloc(&res_vy,   n_res * sizeof(double)));
        HIP_CHECK(hipMalloc(&res_vz,   n_res * sizeof(double)));
        HIP_CHECK(hipMalloc(&res_rad,  n_res * sizeof(float)));
        HIP_CHECK(hipMalloc(&res_mass, n_res * sizeof(float)));
        HIP_CHECK(hipMemcpy(res_x,    hx.data(),    n_res * sizeof(double), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(res_y,    hy.data(),    n_res * sizeof(double), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(res_z,    hz.data(),    n_res * sizeof(double), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(res_vx,   hvx.data(),   n_res * sizeof(double), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(res_vy,   hvy.data(),   n_res * sizeof(double), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(res_vz,   hvz.data(),   n_res * sizeof(double), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(res_rad,  hrad.data(),  n_res * sizeof(float), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(res_mass, hmass.data(), n_res * sizeof(float), hipMemcpyHostToDevice));
    }

    void free_all() {
        if (!res_x) return;
        HIP_CHECK(hipFree(res_x)); HIP_CHECK(hipFree(res_y)); HIP_CHECK(hipFree(res_z));
        HIP_CHECK(hipFree(res_vx)); HIP_CHECK(hipFree(res_vy)); HIP_CHECK(hipFree(res_vz));
        HIP_CHECK(hipFree(res_rad)); HIP_CHECK(hipFree(res_mass));
        res_x = nullptr;
    }
};

__global__ void k_feed_inlet(
    int n_res, double omega, double dt, double t_cur, double tile_ly, double y_min,
    const double* __restrict__ rx, double* __restrict__ ry, const double* __restrict__ rz,
    const double* __restrict__ rvx, const double* __restrict__ rvy, const double* __restrict__ rvz,
    const float* __restrict__ rrad, const float* __restrict__ rmass,
    int up_nr, int up_nphi, double up_bmin, double up_bmax,
    const double* __restrict__ up_dx, const double* __restrict__ up_dz,
    const double* __restrict__ up_dvx, const double* __restrict__ up_dvy, const double* __restrict__ up_dvz,
    int cap, int* __restrict__ n_used,
    const int* __restrict__ free_slots, int* __restrict__ free_count,
    double* __restrict__ px, double* __restrict__ py, double* __restrict__ pz,
    double* __restrict__ vx, double* __restrict__ vy, double* __restrict__ vz,
    double* __restrict__ ax, double* __restrict__ ay, double* __restrict__ az,
    float* __restrict__ rad, float* __restrict__ mass, uint8_t* __restrict__ active)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_res) return;

    double xi = rx[i];
    double v_drift = -1.5 * omega * xi;
    double y_new = ry[i] + v_drift * dt;
    if (y_new < tile_ly) {
        ry[i] = y_new;
        return;
    }
    double overshoot = y_new - tile_ly;
    while (overshoot >= tile_ly) overshoot -= tile_ly;
    ry[i] = overshoot;

    int slot = -1;
    int fc = atomicSub(free_count, 1);
    if (fc > 0) {
        slot = free_slots[fc - 1];
    } else {
        atomicAdd(free_count, 1);
        slot = atomicAdd(n_used, 1);
    }
    if (slot < 0 || slot >= cap) return;

    // Apply exact collisionless upstream perturbation (-45*b -> y_min) so particles enter with true infinite-approach Jacobi energy
    double b = -xi;
    double fr = (b - up_bmin) / fmax(1e-12, up_bmax - up_bmin) * (up_nr - 1);
    fr = fmin((double)(up_nr - 1.0001), fmax(0.0, fr));
    int ir = (int)fr;
    double tr = fr - ir;

    double phi = fmod(omega * t_cur, 2.0 * M_PI);
    if (phi < 0.0) phi += 2.0 * M_PI;
    double fp = (up_nphi > 1) ? (phi / (2.0 * M_PI) * up_nphi) : 0.0;
    int ip0 = (int)fp % up_nphi;
    int ip1 = (ip0 + 1) % up_nphi;
    double tp = (up_nphi > 1) ? (fp - floor(fp)) : 0.0;

    auto bilerp = [&](const double* tab) -> double {
        double v00 = tab[ir * up_nphi + ip0],       v01 = tab[ir * up_nphi + ip1];
        double v10 = tab[(ir + 1) * up_nphi + ip0], v11 = tab[(ir + 1) * up_nphi + ip1];
        return (1.0 - tr) * ((1.0 - tp) * v00 + tp * v01) + tr * ((1.0 - tp) * v10 + tp * v11);
    };

    double dx_u = bilerp(up_dx), dz_u = bilerp(up_dz);
    double dvx_u = bilerp(up_dvx), dvy_u = bilerp(up_dvy), dvz_u = bilerp(up_dvz);

    px[slot] = xi + dx_u;
    py[slot] = y_min + overshoot;
    pz[slot] = rz[i] + dz_u;
    vx[slot] = rvx[i] + dvx_u;
    vy[slot] = rvy[i] + dvy_u;
    vz[slot] = rvz[i] + dvz_u;
    ax[slot] = 0.0; ay[slot] = 0.0; az[slot] = 0.0;
    rad[slot] = rrad[i];
    mass[slot] = rmass[i];
    active[slot] = 1;
}

// Compute 1D vertical height percentiles and optical-depth shadow heights directly on GPU/CPU at end of run
inline void save_particle_summary_and_profiles(
    const std::string& json_path, const std::string& profile_csv_path,
    const SimConfig& cfg, const EquilibratedBox& eq,
    const ParticleArrays& p, int n_slots, double wall_sec, unsigned long long total_colls,
    double t_end)
{
    std::vector<double> hx(n_slots), hy(n_slots), hz(n_slots), hvx(n_slots), hvy(n_slots), hvz(n_slots);
    std::vector<float> hrad(n_slots), hmass(n_slots);
    std::vector<uint8_t> hact(n_slots);

    HIP_CHECK(hipMemcpy(hx.data(),   p.x,   n_slots * sizeof(double), hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(hy.data(),   p.y,   n_slots * sizeof(double), hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(hz.data(),   p.z,   n_slots * sizeof(double), hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(hvx.data(),  p.vx,  n_slots * sizeof(double), hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(hvy.data(),  p.vy,  n_slots * sizeof(double), hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(hvz.data(),  p.vz,  n_slots * sizeof(double), hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(hrad.data(), p.rad, n_slots * sizeof(float), hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(hmass.data(), p.mass, n_slots * sizeof(float), hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(hact.data(), p.active, n_slots * sizeof(uint8_t), hipMemcpyDeviceToHost));

    // Bin along downstream azimuth y (220 bins) to measure edge position, guiding-center pullback,
    // edge wave amplitude, vertical percentiles (rms, p90, p95, p99, z_shadow), and size segregation
    const int n_bins = 220;
    double dy_bin = (cfg.y_max - cfg.y_min) / n_bins;
    double r_split = cfg.r_split_threshold();

    struct BinStats {
        std::vector<double> xs;     // all x near edge
        std::vector<double> Xs;     // guiding center X = 4x + 2vy/Omega
        std::vector<double> zs;     // |z| for edge band
        std::vector<double> zs_all; // signed z for edge band
        std::vector<double> zs_small;
        std::vector<double> zs_large;
        std::vector<double> Xs_small;
        std::vector<double> Xs_large;
        double sum_area_edge = 0.0;
        double sum_area_bg   = 0.0;
        double sum_mass_edge = 0.0;
        double sum_Ae_edge   = 0.0;
        double sum_cr2_edge  = 0.0;
        double sum_cz2_edge  = 0.0;
        int n_edge = 0, n_bg = 0;
    };
    std::vector<BinStats> bins(n_bins);

    double edge_band_w = 0.30 * cfg.ring_width; // innermost 30% of ring (~2.7 km in Tier A, ~270 m in Tier B)
    double bg_x_hi     = cfg.x_ring_min() + 0.40 * cfg.ring_width;
    double bg_x_lo     = cfg.x_ring_min() + 0.15 * cfg.ring_width;
    int alive_total = 0;

    for (int i = 0; i < n_slots; ++i) {
        if (!hact[i]) continue;
        alive_total++;
        int bi = (int)std::floor((hy[i] - cfg.y_min) / dy_bin);
        if (bi < 0 || bi >= n_bins) continue;

        double xi = hx[i], zi = hz[i];
        double X = 4.0 * xi + 2.0 * hvy[i] / OMEGA_KEELER;
        double ex = xi - X;
        double ev = hvx[i] / OMEGA_KEELER;
        double Ae = std::sqrt(ex * ex + ev * ev);
        double area_i = M_PI * (double)hrad[i] * (double)hrad[i];

        auto& B = bins[bi];
        B.xs.push_back(xi);
        // Track edge material: particles in innermost edge_band_w from the unperturbed edge (or displaced into gap)
        if (xi >= cfg.x_ring_max() - edge_band_w) {
            B.Xs.push_back(X);
            B.zs.push_back(std::abs(zi));
            B.zs_all.push_back(zi);
            B.sum_area_edge += area_i;
            B.sum_mass_edge += hmass[i];
            B.sum_Ae_edge   += Ae;
            B.sum_cr2_edge  += hvx[i] * hvx[i];
            B.sum_cz2_edge  += hvz[i] * hvz[i];
            B.n_edge++;
            if (hrad[i] <= r_split) {
                B.zs_small.push_back(std::abs(zi));
                B.Xs_small.push_back(X);
            } else {
                B.zs_large.push_back(std::abs(zi));
                B.Xs_large.push_back(X);
            }
        }
        if (xi >= bg_x_lo && xi <= bg_x_hi) {
            B.sum_area_bg += area_i;
            B.n_bg++;
        }
    }

    auto percentile = [](std::vector<double>& v, double q) -> double {
        if (v.empty()) return 0.0;
        size_t idx = (size_t)std::min((double)(v.size() - 1), std::max(0.0, q * (v.size() - 1)));
        std::nth_element(v.begin(), v.begin() + idx, v.end());
        return v[idx];
    };

    double lambda = 3.0 * M_PI * cfg.b_edge;
    std::ofstream csv(profile_csv_path);
    csv << "y_m,orbits,x_edge_p98,X_edge_p98,X_edge_p95,X_edge_mean,pullback_p98_m,pullback_p95_m,"
        << "Ae_edge_m,z_mean_edge_m,z_rms_edge_m,z_p90_edge_m,z_p95_edge_m,z_p99_edge_m,"
        << "z_rms_small_m,z_rms_large_m,X_p95_small_m,X_p95_large_m,"
        << "tau_edge,tau_bg,cr_edge_mps,cz_edge_mps,n_edge\n";

    double pullback_far = 0.0;
    int n_far = 0;
    double max_z_p99 = 0.0;
    double max_z_rms = 0.0;

    for (int bi = 0; bi < n_bins; ++bi) {
        double yc = cfg.y_min + (bi + 0.5) * dy_bin;
        double orb = yc / lambda;
        auto& B = bins[bi];
        double x_p98 = percentile(B.xs, 0.98); // closest to Daphnis (most positive x < 0)
        // Guiding-center edge position: 98th and 95th percentile of X (most positive X = closest to Daphnis)
        double X_p98 = percentile(B.Xs, 0.98);
        double X_p95 = percentile(B.Xs, 0.95);
        double X_mean = 0.0;
        for (double v : B.Xs) X_mean += v;
        if (!B.Xs.empty()) X_mean /= B.Xs.size();

        // Pullback = how much farther from Daphnis the edge guiding center is compared to unperturbed edge (-b_edge)
        // More negative X_p98 => larger |X_p98| => positive pullback!
        double pb_98 = (-X_p98) - cfg.b_edge;
        double pb_95 = (-X_p95) - cfg.b_edge;

        double z_mean = 0.0, z_rms = 0.0;
        for (double v : B.zs_all) { z_mean += v; z_rms += v * v; }
        if (!B.zs_all.empty()) {
            z_mean /= B.zs_all.size();
            z_rms = std::sqrt(z_rms / B.zs_all.size());
        }
        double z_p90 = percentile(B.zs, 0.90);
        double z_p95 = percentile(B.zs, 0.95);
        double z_p99 = percentile(B.zs, 0.99);

        auto rms_vec = [](const std::vector<double>& v) {
            if (v.empty()) return 0.0;
            double s = 0.0;
            for (double a : v) s += a * a;
            return std::sqrt(s / v.size());
        };
        double z_rms_s = rms_vec(B.zs_small);
        double z_rms_l = rms_vec(B.zs_large);
        double X_p95_s = percentile(B.Xs_small, 0.95);
        double X_p95_l = percentile(B.Xs_large, 0.95);

        double tau_e = B.sum_area_edge / (edge_band_w * dy_bin);
        double tau_b = B.sum_area_bg   / ((bg_x_hi - bg_x_lo) * dy_bin);
        double Ae_m  = (B.n_edge > 0) ? (B.sum_Ae_edge / B.n_edge) : 0.0;
        double cr_e  = (B.n_edge > 0) ? std::sqrt(B.sum_cr2_edge / B.n_edge) : 0.0;
        double cz_e  = (B.n_edge > 0) ? std::sqrt(B.sum_cz2_edge / B.n_edge) : 0.0;

        if (orb >= 3.5 && orb <= 5.0) { pullback_far += pb_98; n_far++; }
        if (orb >= 0.3 && orb <= 5.0) {
            max_z_p99 = std::max(max_z_p99, z_p99);
            max_z_rms = std::max(max_z_rms, z_rms);
        }

        csv << yc << "," << orb << "," << x_p98 << "," << X_p98 << "," << X_p95 << "," << X_mean << ","
            << pb_98 << "," << pb_95 << "," << Ae_m << "," << z_mean << "," << z_rms << ","
            << z_p90 << "," << z_p95 << "," << z_p99 << ","
            << z_rms_s << "," << z_rms_l << "," << X_p95_s << "," << X_p95_l << ","
            << tau_e << "," << tau_b << "," << cr_e << "," << cz_e << "," << B.n_edge << "\n";
    }
    if (n_far > 0) pullback_far /= n_far;

    std::ofstream js(json_path);
    js << "{\n"
       << "  \"run_name\": \"" << cfg.run_name << "\",\n"
       << "  \"scale\": " << cfg.scale << ",\n"
       << "  \"b_edge_m\": " << cfg.b_edge << ",\n"
       << "  \"ring_width_m\": " << cfg.ring_width << ",\n"
       << "  \"y_min_m\": " << cfg.y_min << ",\n"
       << "  \"y_max_m\": " << cfg.y_max << ",\n"
       << "  \"lambda_m\": " << lambda << ",\n"
       << "  \"m_daphnis_kg\": " << cfg.m_daphnis << ",\n"
       << "  \"z_daphnis_m\": " << cfg.z_daphnis << ",\n"
       << "  \"ae_daphnis_m\": " << cfg.ae_daphnis << ",\n"
       << "  \"self_gravity\": " << (cfg.self_gravity ? "true" : "false") << ",\n"
       << "  \"tau\": " << cfg.tau << ",\n"
       << "  \"r_min_m\": " << cfg.r_min << ",\n"
       << "  \"r_max_m\": " << cfg.r_max << ",\n"
       << "  \"q_size\": " << cfg.q_size << ",\n"
       << "  \"r_eff_m\": " << cfg.r_eff() << ",\n"
       << "  \"rho_p_kgm3\": " << cfg.effective_rho_p() << ",\n"
       << "  \"sigma_kgm2\": " << cfg.effective_sigma() << ",\n"
       << "  \"lambda_cr_m\": " << cfg.lambda_cr() << ",\n"
       << "  \"n_orbits\": " << cfg.n_orbits << ",\n"
       << "  \"steps_per_orbit\": " << cfg.steps_per_orbit << ",\n"
       << "  \"n_particles_alive\": " << alive_total << ",\n"
       << "  \"total_collisions\": " << total_colls << ",\n"
       << "  \"wall_seconds\": " << wall_sec << ",\n"
       << "  \"t_end_orbits\": " << (t_end / T_ORBIT) << ",\n"
       << "  \"eq_cr_mms\": " << (eq.cr_rms * 1e3) << ",\n"
       << "  \"eq_cz_cr\": " << (eq.cz_rms / std::max(1e-12, eq.cr_rms)) << ",\n"
       << "  \"eq_H_m\": " << eq.H_rms << ",\n"
       << "  \"eq_toomre_Q\": " << eq.toomre_Q << ",\n"
       << "  \"eq_tau_dyn\": " << eq.tau_actual << ",\n"
       << "  \"eq_tau_phot\": " << eq.tau_phot << ",\n"
       << "  \"eq_wake_pitch_deg\": " << eq.wake_pitch_deg << ",\n"
       << "  \"pullback_far_p98_m\": " << pullback_far << ",\n"
       << "  \"max_z_rms_edge_m\": " << max_z_rms << ",\n"
       << "  \"max_z_p99_edge_m\": " << max_z_p99 << "\n"
       << "}\n";

    printf("[%s] DONE in %.1fs | N=%d | colls=%llu | pullback(3.5-5 orb)=%.1f m | max_z_rms=%.1f m | max_z_p99=%.1f m\n",
           cfg.run_name.c_str(), wall_sec, alive_total, total_colls, pullback_far, max_z_rms, max_z_p99);
}

void run_streaming_keeler(const SimConfig& cfg) {
    auto t_wall0 = std::chrono::high_resolution_clock::now();
    fs::create_directories(cfg.out_dir);

    double lambda = 3.0 * M_PI * cfg.b_edge;
    double lcr = cfg.lambda_cr();
    printf("\n=== Starting run: %s ===\n", cfg.run_name.c_str());
    printf("  b_edge=%.1f m, ring_width=%.1f m, y=[%.1f, %.1f] m (%.2f orbits), lambda=%.1f m\n",
           cfg.b_edge, cfg.ring_width, cfg.y_min, cfg.y_max, cfg.y_max / lambda, lambda);
    printf("  R=[%.2f, %.2f] m (q=%.1f, R_eff=%.2f m), tau=%.2f, rho_p=%.1f kg/m3, Sigma=%.1f kg/m2, lambda_cr=%.1f m\n",
           cfg.r_min, cfg.r_max, cfg.q_size, cfg.r_eff(), cfg.tau, cfg.effective_rho_p(), cfg.effective_sigma(), lcr);
    printf("  SG=%d, Zd=%.1f m, ae_d=%.1f m, n_orbits=%.1f, steps/orb=%d\n",
           (int)cfg.self_gravity, cfg.z_daphnis, cfg.ae_daphnis, cfg.n_orbits, cfg.steps_per_orbit);

    // 1. Pre-equilibrate periodic shearing box to generate realistic unperturbed A-ring inflow (with mature self-gravity wakes!)
    double eq_L = cfg.self_gravity
        ? std::min(cfg.ring_width, std::max(8.0 * lcr, 40.0 * cfg.r_max))
        : std::min(cfg.ring_width, std::max(30.0 * cfg.r_max, 0.15 * cfg.ring_width));
    // Ensure reasonable particle count in pre-equilibration box (8k - 80k particles)
    double eq_est_n = cfg.tau * eq_L * eq_L / (M_PI * cfg.r_min * cfg.r_eff());
    if (eq_est_n > 65000.0) eq_L *= std::sqrt(65000.0 / eq_est_n);
    if (eq_est_n < 4000.0)  eq_L *= std::sqrt(4000.0 / std::max(1.0, eq_est_n));
    eq_L = std::min(eq_L, cfg.ring_width);
    EquilibratedBox eq = run_shearing_box(cfg, eq_L, eq_L, cfg.eq_orbits, true);

    // 2. Tile equilibrated box across [x_ring_min, x_ring_max) x [y_min, y_max)
    int n_tx = (int)std::ceil(cfg.ring_width / eq.Lx);
    int n_ty = (int)std::ceil((cfg.y_max - cfg.y_min) / eq.Ly);
    size_t est_N = (size_t)((double)eq.x.size() * (cfg.ring_width / eq.Lx) * ((cfg.y_max - cfg.y_min) / eq.Ly));

    std::vector<double> hx, hy, hz, hvx, hvy, hvz;
    std::vector<float> hrad, hmass;
    hx.reserve((size_t)(est_N * 1.05));
    hy.reserve((size_t)(est_N * 1.05));
    hz.reserve((size_t)(est_N * 1.05));
    hvx.reserve((size_t)(est_N * 1.05));
    hvy.reserve((size_t)(est_N * 1.05));
    hvz.reserve((size_t)(est_N * 1.05));
    hrad.reserve((size_t)(est_N * 1.05));
    hmass.reserve((size_t)(est_N * 1.05));

    double x_rmin = cfg.x_ring_min();
    double x_rmax = cfg.x_ring_max();
    int n_eq = (int)eq.x.size();

    for (int ty = 0; ty < n_ty; ++ty) {
        double y_base = cfg.y_min + ty * eq.Ly;
        for (int tx = 0; tx < n_tx; ++tx) {
            double x_base = x_rmin + tx * eq.Lx;
            for (int i = 0; i < n_eq; ++i) {
                double px = x_base + eq.x[i];
                double py = y_base + eq.y[i];
                if (px >= x_rmax || py >= cfg.y_max) continue;
                hx.push_back(px);
                hy.push_back(py);
                hz.push_back(eq.z[i]);
                hvx.push_back(eq.vx[i]);
                hvy.push_back(-1.5 * OMEGA_KEELER * px + eq.vy[i]);
                hvz.push_back(eq.vz[i]);
                hrad.push_back(eq.rad[i]);
                hmass.push_back(eq.mass[i]);
            }
        }
    }

    int N_init = (int)hx.size();
    int cap = (int)(N_init * 1.15) + 4096;
    printf("  Initialized N_init=%d particles (cap=%d, %.1f MB SoA)\n",
           N_init, cap, cap * 65.0 / 1e6);

    ParticleArrays p, p_tmp;
    p.allocate(cap);
    p_tmp.allocate(cap);
    p.n = N_init;

    std::vector<uint8_t> hact(N_init, 1);
    HIP_CHECK(hipMemcpy(p.x,   hx.data(),   N_init * sizeof(double), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(p.y,   hy.data(),   N_init * sizeof(double), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(p.z,   hz.data(),   N_init * sizeof(double), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(p.vx,  hvx.data(),  N_init * sizeof(double), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(p.vy,  hvy.data(),  N_init * sizeof(double), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(p.vz,  hvz.data(),  N_init * sizeof(double), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(p.rad, hrad.data(), N_init * sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(p.mass, hmass.data(), N_init * sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(p.active, hact.data(), N_init * sizeof(uint8_t), hipMemcpyHostToDevice));

    // Release host vectors early
    hx.clear(); hy.clear(); hz.clear(); hvx.clear(); hvy.clear(); hvz.clear();
    hrad.clear(); hmass.clear(); hact.clear();

    // 3. Allocate free-slot tracker and live equilibrated inlet feeder
    int *d_free_slots = nullptr, *d_free_count = nullptr, *d_n_used = nullptr;
    HIP_CHECK(hipMalloc(&d_free_slots, cap * sizeof(int)));
    HIP_CHECK(hipMalloc(&d_free_count, sizeof(int)));
    HIP_CHECK(hipMalloc(&d_n_used, sizeof(int)));
    HIP_CHECK(hipMemset(d_free_count, 0, sizeof(int)));
    HIP_CHECK(hipMemcpy(d_n_used, &N_init, sizeof(int), hipMemcpyHostToDevice));

    LiveInletFeeder inlet;
    inlet.init(eq, x_rmin, cfg.ring_width, cfg.y_min);

    UpstreamInflowTable up_tab;
    up_tab.build(0.95 * cfg.b_edge, 1.05 * (cfg.b_edge + cfg.ring_width), cfg.y_min,
                 cfg.m_daphnis, cfg.r_daphnis, cfg.ae_daphnis, cfg.z_daphnis, cfg.z_phase);
    up_tab.upload();
    double u_dx0, u_dz0, u_dvx0, u_dvy0, u_dvz0;
    up_tab.eval_host(cfg.b_edge, 0.0, u_dx0, u_dz0, u_dvx0, u_dvy0, u_dvz0);
    printf("  Upstream inflow table (-45b -> y_min=%.1fm): edge dvy=%.4fm/s, dx=%.1fm\n",
           cfg.y_min, u_dvy0, u_dx0);

    // 4. Spatial grid for collisions, short-range gravity, and 3D ray-tracing
    double dt = T_ORBIT / cfg.steps_per_orbit;
    double A_r_est = 2.24 * G_CONST * cfg.m_daphnis / (OMEGA_KEELER * OMEGA_KEELER * cfg.b_edge * cfg.b_edge);
    double v_max_est = 2.5 * OMEGA_KEELER * A_r_est;
    double cell_s = std::max(2.6 * cfg.r_max, 2.0 * cfg.r_max + 2.0 * v_max_est * dt);
    double x_dmin = cfg.x_dom_min();
    double x_dmax = cfg.x_dom_max();
    double Lx_dom = x_dmax - x_dmin;
    double Ly_dom = cfg.y_max - cfg.y_min;
    int gnx = std::max(16, (int)std::ceil(Lx_dom / cell_s));
    int gny = std::max(64, (int)std::ceil(Ly_dom / cell_s));
    // Cap total cells at ~6M to keep prefix scan < 0.5 ms
    while ((long long)gnx * gny > 6000000LL) {
        cell_s *= 1.15;
        gnx = std::max(16, (int)std::ceil(Lx_dom / cell_s));
        gny = std::max(64, (int)std::ceil(Ly_dom / cell_s));
    }
    SpatialGrid2D grid;
    grid.allocate(gnx, gny, x_dmin, cfg.y_min, Lx_dom / gnx, Ly_dom / gny, cap);
    printf("  SpatialGrid2D: %dx%d cells (dx=%.1fm, dy=%.1fm)\n", gnx, gny, grid.dx, grid.dy);

    CollisionWorkspace cw;
    cw.allocate(cap);
    HIP_CHECK(hipMemset(cw.dvx, 0, cap * sizeof(double)));
    HIP_CHECK(hipMemset(cw.dvy, 0, cap * sizeof(double)));
    HIP_CHECK(hipMemset(cw.dvz, 0, cap * sizeof(double)));
    HIP_CHECK(hipMemset(cw.dpx, 0, cap * sizeof(double)));
    HIP_CHECK(hipMemset(cw.dpy, 0, cap * sizeof(double)));
    HIP_CHECK(hipMemset(cw.dpz, 0, cap * sizeof(double)));
    HIP_CHECK(hipMemset(cw.d_total_colls, 0, sizeof(unsigned long long)));

    // 5. Optional 3D open-boundary PPPM self-gravity
    PPPMGravity pm;
    if (cfg.self_gravity) {
        double hx = Lx_dom / (cfg.pm_nx - 4);
        double hy = Ly_dom / (cfg.pm_ny - 4);
        double hz = (2.0 * cfg.z_box_half) / (cfg.pm_nz - 2);
        double pm_x0 = x_dmin - 2.0 * hx;
        double pm_y0 = cfg.y_min - 2.0 * hy;
        double pm_z0 = -0.5 * (cfg.pm_nz - 1) * hz;
        double h_max = std::max(hx, std::max(hy, hz));
        double sigma = cfg.pm_sigma_cells * h_max;
        double r_cut = cfg.sr_rcut_sigmas * sigma;
        printf("  PPPM 3D FFT: active %dx%dx%d -> padded %dx%dx%d, h=(%.1f,%.1f,%.1f)m, sigma=%.1fm, r_cut=%.1fm\n",
               cfg.pm_nx, cfg.pm_ny, cfg.pm_nz, 2 * cfg.pm_nx, 2 * cfg.pm_ny, 2 * cfg.pm_nz,
               hx, hy, hz, sigma, r_cut);
        pm.init(cfg.pm_nx, cfg.pm_ny, cfg.pm_nz, pm_x0, pm_y0, pm_z0,
                hx, hy, hz, sigma, r_cut, false, eq.sigma_actual, x_rmin, x_rmax, cfg.y_min, cfg.y_max);
    }

    // 6. Diagnostic accumulation grids
    DiagnosticFields diag;
    diag.allocate(cfg.diag_nx, cfg.diag_ny, x_dmin, x_dmax, cfg.y_min, cfg.y_max);

    // 7. Main time-integration loop (symplectic r-RESPA: outer self-gravity every sg_stride steps,
    //    inner exact SEI Hill KDK + Daphnis + hard-sphere Bridges collisions every step!)
    int total_steps = (int)std::round(cfg.n_orbits * cfg.steps_per_orbit);
    int diag_start_step = (int)std::round((cfg.n_orbits - 1.0) * cfg.steps_per_orbit);
    int diag_sample_stride = std::max(1, cfg.steps_per_orbit / 24);
    double cos_wt = std::cos(OMEGA_KEELER * dt);
    double sin_wt = std::sin(OMEGA_KEELER * dt);
    double gm_d = G_CONST * cfg.m_daphnis;
    double r_daphnis2 = cfg.r_daphnis * cfg.r_daphnis;
    double r_soft2 = (0.05 * cfg.r_daphnis) * (0.05 * cfg.r_daphnis);
    int sg_stride = cfg.self_gravity ? std::max(1, cfg.sg_stride) : 1;
    double r_soft_sg = 1.6 * cfg.r_min;
    int blk = 256;

    // Separate self-gravity acceleration buffer for exact symplectic r-RESPA multi-time-stepping
    double *sg_ax = nullptr, *sg_ay = nullptr, *sg_az = nullptr;
    if (cfg.self_gravity) {
        HIP_CHECK(hipMalloc(&sg_ax, cap * sizeof(double)));
        HIP_CHECK(hipMalloc(&sg_ay, cap * sizeof(double)));
        HIP_CHECK(hipMalloc(&sg_az, cap * sizeof(double)));
        HIP_CHECK(hipMemset(sg_ax, 0, cap * sizeof(double)));
        HIP_CHECK(hipMemset(sg_ay, 0, cap * sizeof(double)));
        HIP_CHECK(hipMemset(sg_az, 0, cap * sizeof(double)));
    }

    auto eval_daphnis = [&](double t_cur, int ns) {
        double xd, yd, zd;
        daphnis_position(t_cur, OMEGA_KEELER, cfg.ae_daphnis, cfg.z_daphnis, cfg.z_phase, xd, yd, zd);
        int grd = (ns + blk - 1) / blk;
        hipLaunchKernelGGL(k_daphnis_accel, dim3(grd), dim3(blk), 0, 0,
            ns, p.x, p.y, p.z, p.active, xd, yd, zd, gm_d, r_soft2, p.ax, p.ay, p.az);
    };

    auto eval_sg = [&](int ns) {
        if (!cfg.self_gravity) return;
        // Temporarily zero p.ax/ay/az -> compute PPPM -> copy into sg_ax/ay/az
        double *ox = p.ax, *oy = p.ay, *oz = p.az;
        p.ax = sg_ax; p.ay = sg_ay; p.az = sg_az;
        HIP_CHECK(hipMemset(p.ax, 0, ns * sizeof(double)));
        HIP_CHECK(hipMemset(p.ay, 0, ns * sizeof(double)));
        HIP_CHECK(hipMemset(p.az, 0, ns * sizeof(double)));
        compute_pppm_gravity(pm, p, ns, grid, Lx_dom, Ly_dom, 0.0, r_soft_sg);
        p.ax = ox; p.ay = oy; p.az = oz;
    };

    int n_slots = N_init;
    build_spatial_grid(grid, p, n_slots);
    eval_daphnis(0.0, n_slots);
    eval_sg(n_slots);

    for (int step = 0; step < total_steps; ++step) {
        double t_next = (step + 1) * dt;
        int grd = (n_slots + blk - 1) / blk;

        // Outer r-RESPA self-gravity first half-kick at start of each sg_stride macro-step
        if (cfg.self_gravity && (step % sg_stride == 0)) {
            hipLaunchKernelGGL(k_half_kick, dim3(grd), dim3(blk), 0, 0,
                n_slots, 0.5 * sg_stride * dt, p.vx, p.vy, p.vz, sg_ax, sg_ay, sg_az, p.active);
        }

        // Inner Daphnis first half-kick
        hipLaunchKernelGGL(k_half_kick, dim3(grd), dim3(blk), 0, 0,
            n_slots, 0.5 * dt, p.vx, p.vy, p.vz, p.ax, p.ay, p.az, p.active);

        // Exact SEI Hill drift + boundaries
        double xd, yd, zd;
        daphnis_position(t_next, OMEGA_KEELER, cfg.ae_daphnis, cfg.z_daphnis, cfg.z_phase, xd, yd, zd);
        hipLaunchKernelGGL(k_stream_drift_and_bounds, dim3(grd), dim3(blk), 0, 0,
            n_slots, OMEGA_KEELER, dt, cos_wt, sin_wt,
            x_rmin, x_dmax, cfg.y_min, cfg.y_max, 0.25 * cfg.b_edge,
            gm_d, xd, yd, zd, r_daphnis2,
            p.x, p.y, p.z, p.vx, p.vy, p.vz, p.active,
            d_free_slots, d_free_count);

        // Feed fresh equilibrated ring particles with exact upstream (-45b -> y_min) Daphnis perturbation
        hipLaunchKernelGGL(k_feed_inlet, dim3((inlet.n_res + blk - 1) / blk), dim3(blk), 0, 0,
            inlet.n_res, OMEGA_KEELER, dt, t_next, inlet.tile_ly, cfg.y_min,
            inlet.res_x, inlet.res_y, inlet.res_z, inlet.res_vx, inlet.res_vy, inlet.res_vz,
            inlet.res_rad, inlet.res_mass,
            up_tab.nr, up_tab.nphi, up_tab.b_min, up_tab.b_max,
            up_tab.d_dx, up_tab.d_dz, up_tab.d_dvx, up_tab.d_dvy, up_tab.d_dvz,
            cap, d_n_used, d_free_slots, d_free_count,
            p.x, p.y, p.z, p.vx, p.vy, p.vz, p.ax, p.ay, p.az, p.rad, p.mass, p.active);

        HIP_CHECK(hipMemcpy(&n_slots, d_n_used, sizeof(int), hipMemcpyDeviceToHost));
        if (n_slots > cap) n_slots = cap;

        // Rebuild spatial hash grid
        build_spatial_grid(grid, p, n_slots);

        // Compact & sort SoA memory ONLY on macro-step boundaries so sg_ax stays aligned with particle indices!
        bool end_of_macro = ((step + 1) % sg_stride == 0);
        if (cfg.sort_interval > 0 && end_of_macro && ((step + 1) % cfg.sort_interval == 0)) {
            int n_alive = 0;
            HIP_CHECK(hipMemcpy(&n_alive, grid.cell_end + (grid.n_cells - 1), sizeof(int), hipMemcpyDeviceToHost));
            if (n_alive > 0 && n_alive <= cap) {
                HIP_CHECK(hipMemset(p_tmp.active, 0, cap * sizeof(uint8_t)));
                hipLaunchKernelGGL(k_reorder_soa, dim3((n_alive + blk - 1) / blk), dim3(blk), 0, 0,
                    n_alive, grid.sorted_idx,
                    p.x, p.y, p.z, p.vx, p.vy, p.vz, p.ax, p.ay, p.az, p.rad, p.mass,
                    p_tmp.x, p_tmp.y, p_tmp.z, p_tmp.vx, p_tmp.vy, p_tmp.vz,
                    p_tmp.ax, p_tmp.ay, p_tmp.az, p_tmp.rad, p_tmp.mass, p_tmp.active);
                std::swap(p, p_tmp);
                n_slots = n_alive;
                HIP_CHECK(hipMemcpy(d_n_used, &n_slots, sizeof(int), hipMemcpyHostToDevice));
                HIP_CHECK(hipMemset(d_free_count, 0, sizeof(int)));
                build_spatial_grid(grid, p, n_slots);
            }
        }

        // Resolve 3D hard-sphere collisions
        bool log_coll = (step >= diag_start_step);
        resolve_collisions(p, n_slots, grid, cw, false, Lx_dom, Ly_dom, 0.0, 0.0,
                           dt, cfg.use_bridges, cfg.fixed_eps, cfg.bridges_vc,
                           cfg.coll_passes, diag.coll_grid(log_coll));
        if (log_coll) diag.coll_dt_total += dt;

        // Inner Daphnis force & second half-kick
        eval_daphnis(t_next, n_slots);
        grd = (n_slots + blk - 1) / blk;
        hipLaunchKernelGGL(k_half_kick, dim3(grd), dim3(blk), 0, 0,
            n_slots, 0.5 * dt, p.vx, p.vy, p.vz, p.ax, p.ay, p.az, p.active);

        // Outer r-RESPA self-gravity recompute & second half-kick at end of macro-step
        if (cfg.self_gravity && end_of_macro) {
            eval_sg(n_slots);
            hipLaunchKernelGGL(k_half_kick, dim3(grd), dim3(blk), 0, 0,
                n_slots, 0.5 * sg_stride * dt, p.vx, p.vy, p.vz, sg_ax, sg_ay, sg_az, p.active);
        }

        // Sample Eulerian diagnostic fields over the final steady-state orbit
        if (step >= diag_start_step && ((step - diag_start_step) % diag_sample_stride == 0)) {
            sample_diagnostics(diag, p, n_slots);
        }

        // Progress print at step 25 and once per orbit
        if (step == 24 || (step + 1) % cfg.steps_per_orbit == 0) {
            HIP_CHECK(hipDeviceSynchronize());
            auto t_now = std::chrono::high_resolution_clock::now();
            double elap = std::chrono::duration<double>(t_now - t_wall0).count();
            unsigned long long colls = 0;
            HIP_CHECK(hipMemcpy(&colls, cw.d_total_colls, sizeof(unsigned long long), hipMemcpyDeviceToHost));
            printf("  [%s] step %d/%d (orbit %.2f/%.1f) | N=%d | colls=%llu | %.1fs (%.2f ms/step)\n",
                   cfg.run_name.c_str(), step + 1, total_steps, (double)(step + 1) / cfg.steps_per_orbit, cfg.n_orbits,
                   n_slots, colls, elap, (elap * 1e3) / (step + 1));
            fflush(stdout);
        }
    }

    HIP_CHECK(hipDeviceSynchronize());
    auto t_sim_end = std::chrono::high_resolution_clock::now();
    double sim_wall = std::chrono::duration<double>(t_sim_end - t_wall0).count();

    unsigned long long total_colls = 0;
    HIP_CHECK(hipMemcpy(&total_colls, cw.d_total_colls, sizeof(unsigned long long), hipMemcpyDeviceToHost));

    // 8. Save diagnostic grids, 1D profiles, JSON summary, and 3D particle-level ray-traced images!
    std::string prefix = cfg.out_dir + "/" + cfg.run_name;
    save_diagnostic_fields(prefix + "_diag.bin", diag);
    save_particle_summary_and_profiles(
        prefix + "_summary.json", prefix + "_profile.csv",
        cfg, eq, p, n_slots, sim_wall, total_colls, total_steps * dt);

    // Ensure fresh grid before 3D GPU ray-tracing
    build_spatial_grid(grid, p, n_slots);
    double xd_end, yd_end, zd_end;
    daphnis_position(total_steps * dt, OMEGA_KEELER, cfg.ae_daphnis, cfg.z_daphnis, cfg.z_phase, xd_end, yd_end, zd_end);
    double z_ray_top = std::max(cfg.z_box_half * 1.5, 40.0 * cfg.r_max);

    // View 1: Moderate solar elevation (PIA08319 geometry: B'=15 deg, B=20 deg)
    render_raytraced_view(
        prefix + "_ray_mod.bin", cfg.ray_nx, cfg.ray_ny, cfg.ray_spp,
        x_dmin, x_dmax, cfg.y_min, cfg.y_max, z_ray_top,
        cfg.sun_elev_mod_deg, 0.0, cfg.cam_elev_mod_deg, 0.0,
        xd_end, yd_end, zd_end, cfg.r_daphnis, p, grid);

    // View 2: Grazing equinox solar elevation (Daphnis_edge_wave_shadows geometry)
    render_raytraced_view(
        prefix + "_ray_eq_low.bin", cfg.ray_nx, cfg.ray_ny, cfg.ray_spp,
        x_dmin, x_dmax, cfg.y_min, cfg.y_max, z_ray_top,
        cfg.sun_elev_eq_deg, 0.0, cfg.cam_elev_eq_deg, 0.0,
        xd_end, yd_end, zd_end, cfg.r_daphnis, p, grid);

    // View 3: Medium-low equinox elevation (B'=6.0 deg, keeps tall shadow tips fully inside radial box)
    render_raytraced_view(
        prefix + "_ray_eq_med.bin", cfg.ray_nx, cfg.ray_ny, cfg.ray_spp,
        x_dmin, x_dmax, cfg.y_min, cfg.y_max, z_ray_top,
        6.0, 0.0, cfg.cam_elev_eq_deg, 0.0,
        xd_end, yd_end, zd_end, cfg.r_daphnis, p, grid);

    // Cleanup
    if (sg_ax) { HIP_CHECK(hipFree(sg_ax)); HIP_CHECK(hipFree(sg_ay)); HIP_CHECK(hipFree(sg_az)); }
    diag.free_all();
    if (cfg.self_gravity) pm.free_all();
    cw.free_all();
    grid.free_all();
    up_tab.free_all();
    inlet.free_all();
    HIP_CHECK(hipFree(d_free_slots));
    HIP_CHECK(hipFree(d_free_count));
    HIP_CHECK(hipFree(d_n_used));
    p.free_all();
    p_tmp.free_all();
}

int main(int argc, char** argv) {
    SimConfig cfg;
    bool mode_shearing_box = false;
    double sbox_L = 800.0;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto require_arg = [&]() {
            if (i + 1 >= argc) {
                fprintf(stderr, "Missing value for %s\n", a.c_str());
                std::exit(1);
            }
        };
        auto next_d = [&]() -> double { require_arg(); return std::atof(argv[++i]); };
        auto next_i = [&]() -> int    { require_arg(); return std::atoi(argv[++i]); };
        auto next_s = [&]() -> std::string { require_arg(); return std::string(argv[++i]); };

        if (a == "--name") cfg.run_name = next_s();
        else if (a == "--out") cfg.out_dir = next_s();
        else if (a == "--scale") {
            double s = next_d();
            cfg.scale = s;
            cfg.b_edge     *= s;
            cfg.ring_width *= s;
            cfg.gap_margin *= s;
            cfg.y_min      *= s;
            cfg.y_max      *= s;
            cfg.z_box_half *= s;
            cfg.r_daphnis  *= s;
            cfg.z_daphnis  *= s;
            cfg.ae_daphnis *= s;
            cfg.m_daphnis  *= (s * s * s);
        }
        else if (a == "--b-edge")     cfg.b_edge = next_d();
        else if (a == "--ring-width") cfg.ring_width = next_d();
        else if (a == "--gap-margin") cfg.gap_margin = next_d();
        else if (a == "--y-min")      cfg.y_min = next_d();
        else if (a == "--y-max")      cfg.y_max = next_d();
        else if (a == "--z-box")      cfg.z_box_half = next_d();
        else if (a == "--z-daphnis")  cfg.z_daphnis = next_d();
        else if (a == "--ae-daphnis") cfg.ae_daphnis = next_d();
        else if (a == "--z-phase")    cfg.z_phase = next_d();
        else if (a == "--tau")        cfg.tau = next_d();
        else if (a == "--r-min")      cfg.r_min = next_d();
        else if (a == "--r-max")      cfg.r_max = next_d();
        else if (a == "--q-size")     cfg.q_size = next_d();
        else if (a == "--rho-p")      cfg.rho_p = next_d();
        else if (a == "--sigma")      cfg.sigma_target = next_d();
        else if (a == "--sg")         cfg.self_gravity = (next_i() != 0);
        else if (a == "--bridges")    cfg.use_bridges = (next_i() != 0);
        else if (a == "--eps")        cfg.fixed_eps = next_d();
        else if (a == "--orbits")     cfg.n_orbits = next_d();
        else if (a == "--steps")      cfg.steps_per_orbit = next_i();
        else if (a == "--eq-orbits")  cfg.eq_orbits = next_i();
        else if (a == "--pm-nx")      cfg.pm_nx = next_i();
        else if (a == "--pm-ny")      cfg.pm_ny = next_i();
        else if (a == "--pm-nz")      cfg.pm_nz = next_i();
        else if (a == "--sun-eq")     cfg.sun_elev_eq_deg = next_d();
        else if (a == "--ray-spp")    cfg.ray_spp = next_i();
        else if (a == "--seed")       { require_arg(); cfg.seed = (uint64_t)std::atoll(argv[++i]); }
        else if (a == "--shearing-box") { mode_shearing_box = true; sbox_L = next_d(); }
        else {
            fprintf(stderr, "Unknown arg: %s\n", a.c_str());
            return 1;
        }
    }

    if (mode_shearing_box) {
        EquilibratedBox eq = run_shearing_box(cfg, sbox_L, sbox_L, (int)cfg.n_orbits, true);
        // Save shearing box particle snapshot for wake visualization
        fs::create_directories(cfg.out_dir);
        std::ofstream out(cfg.out_dir + "/" + cfg.run_name + "_sbox.bin", std::ios::binary);
        int32_t n = (int32_t)eq.x.size();
        double meta[8] = {eq.Lx, eq.Ly, eq.cr_rms, eq.cz_rms, eq.H_rms, eq.toomre_Q, eq.tau_phot, eq.wake_pitch_deg};
        out.write((const char*)&n, sizeof(n));
        out.write((const char*)meta, sizeof(meta));
        out.write((const char*)eq.x.data(), n * sizeof(double));
        out.write((const char*)eq.y.data(), n * sizeof(double));
        out.write((const char*)eq.z.data(), n * sizeof(double));
        out.write((const char*)eq.rad.data(), n * sizeof(float));
        return 0;
    }

    run_streaming_keeler(cfg);
    return 0;
}
