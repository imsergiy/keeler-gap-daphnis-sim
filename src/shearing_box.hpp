#pragma once

#include "sim_types.hpp"
#include "spatial_grid.hpp"
#include "collisions.hpp"
#include "pppm_gravity.hpp"
#include <random>
#include <vector>

// Exact sheared-coordinate Green's function builder for Wisdom-Tremaine periodic shearing box
__global__ void k_build_sheared_green(
    int nx, int ny, int pz,
    double hx, double hy, double hz, double Lx, double shear_dy, double sigma,
    float* __restrict__ green_real)
{
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)nx * ny * pz;
    if (idx >= total) return;

    int iz = (int)(idx % pz);
    size_t t = idx / pz;
    int iy = (int)(t % ny);
    int ix = (int)(t / ny);

    int dx_i = (ix <= nx / 2) ? ix : (ix - nx);
    int dy_i = (iy <= ny / 2) ? iy : (iy - ny);
    int dz_i = (iz <= pz / 2) ? iz : (iz - pz);

    double dx = dx_i * hx;
    // Transform back from sheared coordinate ys = y + (shear_dy/Lx)*x to physical y
    double dy = dy_i * hy - (shear_dy / Lx) * dx;
    double Ly = ny * hy;
    if (dy >  0.5 * Ly) dy -= Ly;
    if (dy < -0.5 * Ly) dy += Ly;
    double dz = dz_i * hz;

    double r = sqrt(dx * dx + dy * dy + dz * dz);
    double val = (r > 1e-12)
        ? (-G_CONST * erf(r / (1.4142135623730951 * sigma)) / r)
        : (-G_CONST * sqrt(2.0 / M_PI) / sigma);
    green_real[idx] = (float)(val / (double)total);
}

__global__ void k_cic_deposit_sheared(
    int n, const double* __restrict__ px, const double* __restrict__ py, const double* __restrict__ pz,
    const float* __restrict__ mass, const uint8_t* __restrict__ active,
    double x0, double y0, double z0, double inv_hx, double inv_hy, double inv_hz,
    double Lx, double Ly, double shear_dy,
    int nx, int ny, int nz, int pz_pad,
    float* __restrict__ grid)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n || !active[i]) return;

    double x_rel = px[i] - x0;
    double ys = (py[i] - y0) + (shear_dy / Lx) * x_rel;
    ys = ys - Ly * floor(ys / Ly);

    double fx = x_rel * inv_hx;
    double fy = ys * inv_hy;
    double fz = (pz[i] - z0) * inv_hz;

    int ix = (int)floor(fx);
    int iy = (int)floor(fy);
    int iz = (int)floor(fz);
    float wx1 = (float)(fx - ix), wx0 = 1.0f - wx1;
    float wy1 = (float)(fy - iy), wy0 = 1.0f - wy1;
    float wz1 = (float)(fz - iz), wz0 = 1.0f - wz1;
    float m = mass[i];

    if (iz < 0) { iz = 0; wz0 = 1.0f; wz1 = 0.0f; }
    else if (iz >= nz - 1) { iz = nz - 2; wz0 = 0.0f; wz1 = 1.0f; }

    for (int dx = 0; dx <= 1; ++dx) {
        int gx = ((ix + dx) % nx + nx) % nx;
        float wx = dx ? wx1 : wx0;
        for (int dy = 0; dy <= 1; ++dy) {
            int gy = ((iy + dy) % ny + ny) % ny;
            float wxy = m * wx * (dy ? wy1 : wy0);
            size_t base = ((size_t)gx * ny + gy) * pz_pad;
            atomicAdd(&grid[base + iz],     wxy * wz0);
            atomicAdd(&grid[base + iz + 1], wxy * wz1);
        }
    }
}

__global__ void k_cic_interp_sheared(
    int n, const double* __restrict__ px, const double* __restrict__ py, const double* __restrict__ pz,
    const uint8_t* __restrict__ active,
    const float* __restrict__ phi,
    double x0, double y0, double z0, double inv_hx, double inv_hy, double inv_hz,
    double Lx, double Ly, double shear_dy,
    int nx, int ny, int nz, int pz_pad,
    double* __restrict__ ax, double* __restrict__ ay, double* __restrict__ az)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n || !active[i]) return;

    double x_rel = px[i] - x0;
    double ys = (py[i] - y0) + (shear_dy / Lx) * x_rel;
    ys = ys - Ly * floor(ys / Ly);

    double fx = x_rel * inv_hx;
    double fy = ys * inv_hy;
    double fz = (pz[i] - z0) * inv_hz;

    int ix = (int)floor(fx);
    int iy = (int)floor(fy);
    int iz = (int)floor(fz);
    double wx1 = fx - ix, wx0 = 1.0 - wx1;
    double wy1 = fy - iy, wy0 = 1.0 - wy1;
    double wz1 = fz - iz, wz0 = 1.0 - wz1;

    if (iz < 0) { iz = 0; wz0 = 1.0; wz1 = 0.0; }
    else if (iz >= nz - 1) { iz = nz - 2; wz0 = 0.0; wz1 = 1.0; }

    double dphi_dxs = 0.0, dphi_dys = 0.0, dphi_dz = 0.0;
    double ihx12 = inv_hx / 12.0;
    double ihy12 = inv_hy / 12.0;
    double ihz12 = inv_hz / 12.0;

    auto at = [&](int cx, int cy, int cz) -> double {
        cx = ((cx % nx) + nx) % nx;
        cy = ((cy % ny) + ny) % ny;
        cz = ((cz % pz_pad) + pz_pad) % pz_pad;
        return (double)phi[((size_t)cx * ny + cy) * pz_pad + cz];
    };

    for (int dx = 0; dx <= 1; ++dx) {
        int cx = ix + dx;
        double wx = dx ? wx1 : wx0;
        for (int dy = 0; dy <= 1; ++dy) {
            int cy = iy + dy;
            double wxy = wx * (dy ? wy1 : wy0);
            for (int dz = 0; dz <= 1; ++dz) {
                int cz = iz + dz;
                double w = wxy * (dz ? wz1 : wz0);
                dphi_dxs += w * (at(cx - 2, cy, cz) - 8.0 * at(cx - 1, cy, cz) + 8.0 * at(cx + 1, cy, cz) - at(cx + 2, cy, cz)) * ihx12;
                dphi_dys += w * (at(cx, cy - 2, cz) - 8.0 * at(cx, cy - 1, cz) + 8.0 * at(cx, cy + 1, cz) - at(cx, cy + 2, cz)) * ihy12;
                dphi_dz  += w * (at(cx, cy, cz - 2) - 8.0 * at(cx, cy, cz - 1) + 8.0 * at(cx, cy, cz + 1) - at(cx, cy, cz + 2)) * ihz12;
            }
        }
    }

    // Chain rule: dPhi/dx = dPhi/dxs + (shear_dy/Lx) * dPhi/dys, dPhi/dy = dPhi/dys
    ax[i] += -(dphi_dxs + (shear_dy / Lx) * dphi_dys);
    ay[i] += -dphi_dys;
    az[i] += -dphi_dz;
}

__global__ void k_sbox_kick(
    int n, double dt_half,
    double* __restrict__ vx, double* __restrict__ vy, double* __restrict__ vz,
    const double* __restrict__ ax, const double* __restrict__ ay, const double* __restrict__ az,
    const uint8_t* __restrict__ active)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n || !active[i]) return;
    vx[i] += dt_half * ax[i];
    vy[i] += dt_half * ay[i];
    vz[i] += dt_half * az[i];
}

__global__ void k_sbox_drift_wrap(
    int n, double omega, double dt, double c, double s,
    double x0, double y0, double Lx, double Ly, double shear_dy, double shear_dvy,
    double* __restrict__ x, double* __restrict__ y, double* __restrict__ z,
    double* __restrict__ vx, double* __restrict__ vy, double* __restrict__ vz,
    const uint8_t* __restrict__ active)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n || !active[i]) return;

    double xi = x[i], yi = y[i], zi = z[i];
    double vxi = vx[i], vyi = vy[i], vzi = vz[i];

    sei_hill_drift(xi, yi, zi, vxi, vyi, vzi, omega, dt, c, s);

    // Wisdom-Tremaine shearing-periodic radial wrap
    while (xi < x0) {
        xi  += Lx;
        yi  -= shear_dy;
        vyi -= shear_dvy;
    }
    while (xi >= x0 + Lx) {
        xi  -= Lx;
        yi  += shear_dy;
        vyi += shear_dvy;
    }
    // Azimuthal periodic wrap
    yi = y0 + (yi - y0) - Ly * floor((yi - y0) / Ly);

    x[i] = xi; y[i] = yi; z[i] = zi;
    vx[i] = vxi; vy[i] = vyi; vz[i] = vzi;
}

// Host snapshot of an equilibrated shearing box (for tiling & live inflow)
struct EquilibratedBox {
    double Lx = 0.0, Ly = 0.0;
    double cr_rms = 0.0, cy_rms = 0.0, cz_rms = 0.0, H_rms = 0.0;
    double toomre_Q = 0.0, tau_actual = 0.0, sigma_actual = 0.0;
    double wake_pitch_deg = 0.0, tau_phot = 0.0;
    std::vector<double> x, y, z, vx, vy, vz; // x in [0, Lx), y in [0, Ly), vy is peculiar (deviation from -1.5*Omega*x)
    std::vector<float>  rad, mass;
};

// Run a Wisdom-Tremaine periodic shearing box to equilibrium using identical collision & self-gravity physics
inline EquilibratedBox run_shearing_box(const SimConfig& cfg, double Lx, double Ly, int n_orbits, bool verbose = true) {
    EquilibratedBox res;
    res.Lx = Lx;
    res.Ly = Ly;

    double rho_p = cfg.effective_rho_p();
    double area = Lx * Ly;
    double target_area = cfg.tau * area;

    // Sample particles until cumulative pi*R^2 matches target optical depth
    std::mt19937_64 rng(cfg.seed + 1001);
    std::uniform_real_distribution<double> u01(0.0, 1.0);
    std::normal_distribution<double> norm01(0.0, 1.0);

    std::vector<float> h_rad, h_mass;
    double sum_area = 0.0;
    double sum_mass = 0.0;
    while (sum_area < target_area) {
        double r = sample_particle_radius(u01(rng), cfg.r_min, cfg.r_max, cfg.q_size);
        double a = M_PI * r * r;
        double m = (4.0 / 3.0) * M_PI * r * r * r * rho_p;
        h_rad.push_back((float)r);
        h_mass.push_back((float)m);
        sum_area += a;
        sum_mass += m;
    }
    int N = (int)h_rad.size();
    res.tau_actual = sum_area / area;
    res.sigma_actual = sum_mass / area;

    // Initial random positions in [-Lx/2, Lx/2) x [-Ly/2, Ly/2) with small initial dispersion ~ 2*Omega*R_eff
    double c0 = std::max(2.0 * OMEGA_KEELER * cfg.r_eff(),
                         cfg.self_gravity ? (2.0 * G_CONST * res.sigma_actual / OMEGA_KEELER) : 0.0);
    std::vector<double> h_x(N), h_y(N), h_z(N), h_vx(N), h_vy(N), h_vz(N);
    std::vector<uint8_t> h_act(N, 1);
    for (int i = 0; i < N; ++i) {
        double xi = (u01(rng) - 0.5) * Lx;
        double yi = (u01(rng) - 0.5) * Ly;
        double zi = norm01(rng) * (0.6 * c0 / OMEGA_KEELER + 0.5 * h_rad[i]);
        h_x[i]  = xi;
        h_y[i]  = yi;
        h_z[i]  = zi;
        h_vx[i] = norm01(rng) * c0;
        h_vy[i] = -1.5 * OMEGA_KEELER * xi + norm01(rng) * 0.5 * c0;
        h_vz[i] = norm01(rng) * 0.6 * c0;
    }

    ParticleArrays p;
    p.allocate(N);
    p.n = N;
    HIP_CHECK(hipMemcpy(p.x,  h_x.data(),  N * sizeof(double), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(p.y,  h_y.data(),  N * sizeof(double), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(p.z,  h_z.data(),  N * sizeof(double), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(p.vx, h_vx.data(), N * sizeof(double), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(p.vy, h_vy.data(), N * sizeof(double), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(p.vz, h_vz.data(), N * sizeof(double), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(p.rad,  h_rad.data(),  N * sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(p.mass, h_mass.data(), N * sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(p.active, h_act.data(), N * sizeof(uint8_t), hipMemcpyHostToDevice));

    // Collision spatial grid
    double cell_s = std::max(2.6 * cfg.r_max, Lx / 128.0);
    int gnx = std::max(8, (int)std::floor(Lx / cell_s));
    int gny = std::max(8, (int)std::floor(Ly / cell_s));
    SpatialGrid2D grid;
    grid.allocate(gnx, gny, -0.5 * Lx, -0.5 * Ly, Lx / gnx, Ly / gny, N);

    CollisionWorkspace cw;
    cw.allocate(N);
    HIP_CHECK(hipMemset(cw.dvx, 0, N * sizeof(double)));
    HIP_CHECK(hipMemset(cw.dvy, 0, N * sizeof(double)));
    HIP_CHECK(hipMemset(cw.dvz, 0, N * sizeof(double)));
    HIP_CHECK(hipMemset(cw.dpx, 0, N * sizeof(double)));
    HIP_CHECK(hipMemset(cw.dpy, 0, N * sizeof(double)));
    HIP_CHECK(hipMemset(cw.dpz, 0, N * sizeof(double)));
    HIP_CHECK(hipMemset(cw.hit_count, 0, N * sizeof(int)));
    HIP_CHECK(hipMemset(cw.d_total_colls, 0, sizeof(unsigned long long)));

    // Optional sheared-periodic 3D PPPM self-gravity
    PPPMGravity pm;
    if (cfg.self_gravity) {
        int pm_nx = 64, pm_ny = 64, pm_nz = 8;
        double hx = Lx / pm_nx;
        double hy = Ly / pm_ny;
        double hz = std::max(hx, 6.0 * cfg.r_max);
        double sig = 1.15 * std::max(hx, std::max(hy, hz));
        double rcut = std::min(0.45 * std::min(Lx, Ly), 3.0 * sig);
        pm.init(pm_nx, pm_ny, pm_nz, -0.5 * Lx, -0.5 * Ly, -0.5 * pm_nz * hz,
                hx, hy, hz, sig, rcut, true, 0.0, 0.0, 0.0);
    }

    int steps_per_orb = std::max(200, cfg.steps_per_orbit / 2);
    double dt = T_ORBIT / steps_per_orb;
    double cos_wt = std::cos(OMEGA_KEELER * dt);
    double sin_wt = std::sin(OMEGA_KEELER * dt);
    double shear_dvy = 1.5 * OMEGA_KEELER * Lx;
    int total_steps = n_orbits * steps_per_orb;
    int blk = 256;
    int grd = (N + blk - 1) / blk;
    CollisionDiagGrid no_diag;

    auto eval_sg = [&](double shear_dy) {
        HIP_CHECK(hipMemset(p.ax, 0, N * sizeof(double)));
        HIP_CHECK(hipMemset(p.ay, 0, N * sizeof(double)));
        HIP_CHECK(hipMemset(p.az, 0, N * sizeof(double)));
        if (!cfg.self_gravity) return;

        size_t n_real = (size_t)pm.px * pm.py * pm.pz;
        size_t n_cplx = (size_t)pm.px * pm.py * (pm.pz / 2 + 1);

        // Update exact sheared Green's function for current shear_dy
        hipLaunchKernelGGL(k_build_sheared_green, dim3((unsigned)((n_real + blk - 1) / blk)), dim3(blk), 0, 0,
            pm.nx, pm.ny, pm.pz, pm.hx, pm.hy, pm.hz, Lx, shear_dy, pm.sigma, pm.d_grid);
        HIPFFT_CHECK(hipfftExecR2C(pm.plan_fwd, pm.d_grid, pm.d_green_k));

        HIP_CHECK(hipMemset(pm.d_grid, 0, n_real * sizeof(float)));
        hipLaunchKernelGGL(k_cic_deposit_sheared, dim3(grd), dim3(blk), 0, 0,
            N, p.x, p.y, p.z, p.mass, p.active,
            pm.x0, pm.y0, pm.z0, 1.0 / pm.hx, 1.0 / pm.hy, 1.0 / pm.hz,
            Lx, Ly, shear_dy, pm.nx, pm.ny, pm.nz, pm.pz, pm.d_grid);
        HIPFFT_CHECK(hipfftExecR2C(pm.plan_fwd, pm.d_grid, pm.d_grid_k));
        hipLaunchKernelGGL(k_complex_mul, dim3((unsigned)((n_cplx + blk - 1) / blk)), dim3(blk), 0, 0,
            n_cplx, pm.d_grid_k, pm.d_green_k);
        HIPFFT_CHECK(hipfftExecC2R(pm.plan_inv, pm.d_grid_k, pm.d_grid));
        hipLaunchKernelGGL(k_cic_interp_sheared, dim3(grd), dim3(blk), 0, 0,
            N, p.x, p.y, p.z, p.active, pm.d_grid,
            pm.x0, pm.y0, pm.z0, 1.0 / pm.hx, 1.0 / pm.hy, 1.0 / pm.hz,
            Lx, Ly, shear_dy, pm.nx, pm.ny, pm.nz, pm.pz, p.ax, p.ay, p.az);

        compute_sr_sorted(pm, p, N, grid, Lx, Ly, shear_dy, 1.6 * cfg.r_min);
    };

    build_spatial_grid(grid, p, N);
    eval_sg(0.0);

    for (int step = 0; step < total_steps; ++step) {
        double t_next = (step + 1) * dt;
        // Wrap shear_dy into [-Ly/2, Ly/2] so sheared mesh stays minimally distorted
        double shear_dy = std::fmod(1.5 * OMEGA_KEELER * Lx * t_next, Ly);
        if (shear_dy > 0.5 * Ly) shear_dy -= Ly;

        hipLaunchKernelGGL(k_sbox_kick, dim3(grd), dim3(blk), 0, 0,
            N, 0.5 * dt, p.vx, p.vy, p.vz, p.ax, p.ay, p.az, p.active);
        hipLaunchKernelGGL(k_sbox_drift_wrap, dim3(grd), dim3(blk), 0, 0,
            N, OMEGA_KEELER, dt, cos_wt, sin_wt,
            -0.5 * Lx, -0.5 * Ly, Lx, Ly, shear_dy, shear_dvy,
            p.x, p.y, p.z, p.vx, p.vy, p.vz, p.active);

        build_spatial_grid(grid, p, N);
        resolve_collisions(p, N, grid, cw, true, Lx, Ly, shear_dy, shear_dvy,
                           dt, cfg.use_bridges, cfg.fixed_eps, cfg.bridges_vc,
                           cfg.coll_passes, no_diag);
        if (cfg.self_gravity) {
            eval_sg(shear_dy);
            hipLaunchKernelGGL(k_sbox_kick, dim3(grd), dim3(blk), 0, 0,
                N, 0.5 * dt, p.vx, p.vy, p.vz, p.ax, p.ay, p.az, p.active);
        }
    }

    HIP_CHECK(hipMemcpy(h_x.data(),  p.x,  N * sizeof(double), hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(h_y.data(),  p.y,  N * sizeof(double), hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(h_z.data(),  p.z,  N * sizeof(double), hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(h_vx.data(), p.vx, N * sizeof(double), hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(h_vy.data(), p.vy, N * sizeof(double), hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(h_vz.data(), p.vz, N * sizeof(double), hipMemcpyDeviceToHost));

    // Compute equilibrium velocity dispersions, scale height, Toomre Q, and wake autocorrelation pitch angle
    double s_vx2 = 0.0, s_vy2 = 0.0, s_vz2 = 0.0, s_z2 = 0.0;
    res.x.resize(N); res.y.resize(N); res.z.resize(N);
    res.vx.resize(N); res.vy.resize(N); res.vz.resize(N);
    res.rad = h_rad;
    res.mass = h_mass;

    for (int i = 0; i < N; ++i) {
        double v_pec_y = h_vy[i] + 1.5 * OMEGA_KEELER * h_x[i];
        s_vx2 += h_vx[i] * h_vx[i];
        s_vy2 += v_pec_y * v_pec_y;
        s_vz2 += h_vz[i] * h_vz[i];
        s_z2  += h_z[i] * h_z[i];
        res.x[i]  = h_x[i] + 0.5 * Lx; // [0, Lx)
        res.y[i]  = h_y[i] + 0.5 * Ly; // [0, Ly)
        res.z[i]  = h_z[i];
        res.vx[i] = h_vx[i];
        res.vy[i] = v_pec_y;
        res.vz[i] = h_vz[i];
    }
    res.cr_rms = std::sqrt(s_vx2 / N);
    res.cy_rms = std::sqrt(s_vy2 / N);
    res.cz_rms = std::sqrt(s_vz2 / N);
    res.H_rms  = std::sqrt(s_z2 / N);
    res.toomre_Q = (res.sigma_actual > 0.0)
        ? (res.cr_rms * OMEGA_KEELER / (3.36 * G_CONST * res.sigma_actual))
        : 0.0;

    // Measure overhead normal photometric optical depth via fine bitmap coverage
    int mnx = 256, mny = 256;
    std::vector<uint8_t> hit(mnx * mny, 0);
    double dx_m = Lx / mnx, dy_m = Ly / mny;
    for (int i = 0; i < N; ++i) {
        double r = res.rad[i];
        int rx = (int)std::ceil(r / dx_m);
        int ry = (int)std::ceil(r / dy_m);
        int cx = (int)std::floor(res.x[i] / dx_m);
        int cy = (int)std::floor(res.y[i] / dy_m);
        for (int ox = -rx; ox <= rx; ++ox) {
            int gx = ((cx + ox) % mnx + mnx) % mnx;
            double ddx = ((cx + ox + 0.5) * dx_m) - res.x[i];
            for (int oy = -ry; oy <= ry; ++oy) {
                int gy = ((cy + oy) % mny + mny) % mny;
                double ddy = ((cy + oy + 0.5) * dy_m) - res.y[i];
                if (ddx * ddx + ddy * ddy <= r * r) hit[gy * mnx + gx] = 1;
            }
        }
    }
    int covered = 0;
    for (uint8_t v : hit) covered += v;
    double trans = std::max(1e-6, 1.0 - (double)covered / (mnx * mny));
    res.tau_phot = -std::log(trans);

    // Measure 2D wake pitch angle from density gradient structure tensor
    int bnx = 64, bny = 64;
    std::vector<double> rho2d(bnx * bny, 0.0);
    for (int i = 0; i < N; ++i) {
        int gx = std::min(bnx - 1, std::max(0, (int)(res.x[i] / Lx * bnx)));
        int gy = std::min(bny - 1, std::max(0, (int)(res.y[i] / Ly * bny)));
        rho2d[gy * bnx + gx] += res.mass[i];
    }
    double Jxx = 0.0, Jxy = 0.0, Jyy = 0.0;
    for (int gy = 0; gy < bny; ++gy) {
        for (int gx = 0; gx < bnx; ++gx) {
            double gx_d = (rho2d[gy * bnx + (gx + 1) % bnx] - rho2d[gy * bnx + (gx + bnx - 1) % bnx]) / (2.0 * Lx / bnx);
            double gy_d = (rho2d[((gy + 1) % bny) * bnx + gx] - rho2d[((gy + bny - 1) % bny) * bnx + gx]) / (2.0 * Ly / bny);
            Jxx += gx_d * gx_d;
            Jxy += gx_d * gy_d;
            Jyy += gy_d * gy_d;
        }
    }
    // Minor eigenvector of gradient tensor points along wake crest
    double theta = 0.5 * std::atan2(2.0 * Jxy, Jxx - Jyy);
    // Gradient points normal to wake; pitch angle relative to azimuthal (+y) axis:
    double pitch = std::abs(theta) * 180.0 / M_PI;
    if (pitch > 90.0) pitch = 180.0 - pitch;
    res.wake_pitch_deg = pitch;

    if (verbose) {
        printf("[ShearingBox] N=%d L=%.0fx%.0fm SG=%d tau=%.3f tau_phot=%.3f Sigma=%.1f cr=%.4f mm/s cz/cr=%.2f H=%.2fm Q=%.2f pitch=%.1fdeg\n",
               N, Lx, Ly, (int)cfg.self_gravity, res.tau_actual, res.tau_phot, res.sigma_actual,
               res.cr_rms * 1e3, res.cz_rms / std::max(1e-12, res.cr_rms), res.H_rms, res.toomre_Q, res.wake_pitch_deg);
    }

    if (cfg.self_gravity) pm.free_all();
    cw.free_all();
    grid.free_all();
    p.free_all();
    return res;
}
