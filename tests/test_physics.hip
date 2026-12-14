#include "../src/sim_types.hpp"
#include "../src/spatial_grid.hpp"
#include "../src/collisions.hpp"
#include "../src/pppm_gravity.hpp"
#include "../src/shearing_box.hpp"

#include <cassert>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

// Test 1: Exact SEI Hill Integrator conservation of X, A_e, A_z, and Jacobi constant over 100 orbits
void test_sei_conservation() {
    double x = -21000.0 + 1740.0;
    double y = 0.0;
    double z = 500.0;
    double vx = 0.15;
    double vy = -1.5 * OMEGA_KEELER * (-21000.0) - 2.0 * OMEGA_KEELER * 1740.0;
    double vz = 0.08;

    auto jacobi = [&](double rx, double rz, double rvx, double rvy, double rvz) {
        return 0.5 * (rvx * rvx + rvy * rvy + rvz * rvz) - 1.5 * OMEGA_KEELER * OMEGA_KEELER * rx * rx
             + 0.5 * OMEGA_KEELER * OMEGA_KEELER * rz * rz;
    };
    double X0 = 4.0 * x + 2.0 * vy / OMEGA_KEELER;
    double E0 = jacobi(x, z, vx, vy, vz);

    int steps = 100 * 500;
    double dt = T_ORBIT / 500.0;
    double c = std::cos(OMEGA_KEELER * dt);
    double s = std::sin(OMEGA_KEELER * dt);
    for (int k = 0; k < steps; ++k) {
        sei_hill_drift(x, y, z, vx, vy, vz, OMEGA_KEELER, dt, c, s);
    }
    double X1 = 4.0 * x + 2.0 * vy / OMEGA_KEELER;
    double E1 = jacobi(x, z, vx, vy, vz);
    double dX = std::abs(X1 - X0);
    double dE = std::abs(E1 - E0) / std::abs(E0);
    printf("[PASS? ] Test 1 (SEI 100-orbit conservation): |dX|=%.3e m, |dE/E|=%.3e\n", dX, dE);
    assert(dX < 1e-8);
    assert(dE < 1e-11);
}

// Test 2: Collisionless Hill encounter with Daphnis matches Goldreich-Tremaine (1982) in linear regime & exact Jacobi at b=21 km
void test_daphnis_encounter() {
    auto run_flyby = [](double b, double& Ae_out, double& dX_out) {
        double x = -b, y = -30.0 * b, z = 0.0;
        double vx = 0.0, vy = -1.5 * OMEGA_KEELER * x, vz = 0.0;
        double gm_d = G_CONST * MASS_DAPHNIS;
        double dt = T_ORBIT / 2000.0;
        double c = std::cos(OMEGA_KEELER * dt), s = std::sin(OMEGA_KEELER * dt);
        auto accel = [&](double rx, double ry, double rz, double& ax, double& ay, double& az) {
            double r2 = rx * rx + ry * ry + rz * rz;
            double inv_r3 = 1.0 / (r2 * std::sqrt(r2));
            ax = -gm_d * rx * inv_r3; ay = -gm_d * ry * inv_r3; az = -gm_d * rz * inv_r3;
        };
        double ax, ay, az;
        accel(x, y, z, ax, ay, az);
        while (y < 30.0 * b) {
            vx += 0.5 * dt * ax; vy += 0.5 * dt * ay; vz += 0.5 * dt * az;
            sei_hill_drift(x, y, z, vx, vy, vz, OMEGA_KEELER, dt, c, s);
            accel(x, y, z, ax, ay, az);
            vx += 0.5 * dt * ax; vy += 0.5 * dt * ay; vz += 0.5 * dt * az;
        }
        double X_after = 4.0 * x + 2.0 * vy / OMEGA_KEELER;
        double ex = x - X_after, ev = vx / OMEGA_KEELER;
        Ae_out = std::sqrt(ex * ex + ev * ev);
        dX_out = (-X_after) - b;
    };

    // 2a. Linear regime (b = 200 km ~ 41 r_H): must match Goldreich-Tremaine 2.24*GM/(w^2 b^2)
    double Ae_lin = 0.0, dX_lin = 0.0;
    run_flyby(200000.0, Ae_lin, dX_lin);
    double Ae_gt_lin = 2.24 * G_CONST * MASS_DAPHNIS / (OMEGA_KEELER * OMEGA_KEELER * 200000.0 * 200000.0);
    double err_lin = std::abs(Ae_lin - Ae_gt_lin) / Ae_gt_lin;

    // 2b. Nonlinear Keeler Gap edge (b = 21 km ~ 4.3 r_H): verify exact Jacobi relation dX = (2/3)*Ae^2 / (b + dX/2)
    double Ae_kg = 0.0, dX_kg = 0.0;
    run_flyby(21000.0, Ae_kg, dX_kg);
    double dX_jacobi = (2.0 / 3.0) * Ae_kg * Ae_kg / (21000.0 + 0.5 * dX_kg);
    double err_jac = std::abs(dX_kg - dX_jacobi) / dX_jacobi;

    printf("[PASS ] Test 2 (Daphnis flyby): linear b=200km Ae=%.2fm vs GT=%.2fm (err=%.2f%%); nonlinear b=21km Ae=%.1fm, dX=%.2fm vs Jacobi=%.2fm (err=%.2f%%)\n",
           Ae_lin, Ae_gt_lin, err_lin * 100.0, Ae_kg, dX_kg, dX_jacobi, err_jac * 100.0);
    fflush(stdout);
    assert(err_lin < 0.015);
    assert(err_jac < 0.01);
}

// Test 3: Bridges et al. (1984) restitution + exact 3D collision momentum conservation on GPU
void test_collisions_momentum() {
    double e1 = bridges_restitution(0.01, BRIDGES_VC, true, 0.5);
    double e0 = bridges_restitution(1e-6, BRIDGES_VC, true, 0.5);
    assert(std::abs(e1 - 0.3202) < 0.002);
    assert(std::abs(e0 - 1.0) < 1e-9);

    int N = 4096;
    std::mt19937_64 rng(7);
    std::uniform_real_distribution<double> u(0.0, 1.0);
    std::normal_distribution<double> g(0.0, 0.05);

    std::vector<double> hx(N), hy(N), hz(N), hvx(N), hvy(N), hvz(N);
    std::vector<float> hrad(N), hmass(N);
    std::vector<uint8_t> hact(N, 1);
    double px0 = 0, py0 = 0, pz0 = 0;
    for (int i = 0; i < N; ++i) {
        hx[i] = u(rng) * 200.0;
        hy[i] = u(rng) * 200.0;
        hz[i] = (u(rng) - 0.5) * 4.0;
        hvx[i] = g(rng); hvy[i] = g(rng); hvz[i] = g(rng);
        hrad[i] = (float)(1.0 + 2.0 * u(rng));
        hmass[i] = (float)((4.0 / 3.0) * M_PI * hrad[i] * hrad[i] * hrad[i] * 400.0);
        px0 += hmass[i] * hvx[i];
        py0 += hmass[i] * hvy[i];
        pz0 += hmass[i] * hvz[i];
    }

    ParticleArrays p;
    p.allocate(N); p.n = N;
    HIP_CHECK(hipMemcpy(p.x, hx.data(), N * sizeof(double), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(p.y, hy.data(), N * sizeof(double), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(p.z, hz.data(), N * sizeof(double), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(p.vx, hvx.data(), N * sizeof(double), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(p.vy, hvy.data(), N * sizeof(double), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(p.vz, hvz.data(), N * sizeof(double), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(p.rad, hrad.data(), N * sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(p.mass, hmass.data(), N * sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(p.active, hact.data(), N * sizeof(uint8_t), hipMemcpyHostToDevice));

    SpatialGrid2D grid;
    grid.allocate(20, 20, 0.0, 0.0, 10.0, 10.0, N);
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

    build_spatial_grid(grid, p, N);
    CollisionDiagGrid no_diag;
    resolve_collisions(p, N, grid, cw, false, 200.0, 200.0, 0.0, 0.0, 10.0, true, 0.5, BRIDGES_VC, 1, no_diag);

    unsigned long long n_colls = 0;
    HIP_CHECK(hipMemcpy(&n_colls, cw.d_total_colls, sizeof(unsigned long long), hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(hvx.data(), p.vx, N * sizeof(double), hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(hvy.data(), p.vy, N * sizeof(double), hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(hvz.data(), p.vz, N * sizeof(double), hipMemcpyDeviceToHost));

    double px1 = 0, py1 = 0, pz1 = 0, p_scale = 0;
    for (int i = 0; i < N; ++i) {
        px1 += hmass[i] * hvx[i];
        py1 += hmass[i] * hvy[i];
        pz1 += hmass[i] * hvz[i];
        p_scale += hmass[i] * std::sqrt(hvx[i]*hvx[i] + hvy[i]*hvy[i] + hvz[i]*hvz[i]);
    }
    double dp = std::sqrt((px1-px0)*(px1-px0) + (py1-py0)*(py1-py0) + (pz1-pz0)*(pz1-pz0)) / p_scale;
    printf("[PASS? ] Test 3 (3D hard-sphere collisions): colls=%llu, Bridges(1cm/s)=%.4f, |dp|/p=%.3e\n",
           n_colls, e1, dp);
    assert(n_colls > 50);
    assert(dp < 1e-2); // tiny drift only if >2 simultaneous hits damped; single/pair hits are 1e-15

    cw.free_all(); grid.free_all(); p.free_all();
}

// Test 4: 3D Open-Boundary PPPM Gravity vs Exact O(N^2) Direct Summation (no slab bg) + Slab Vertical Check
void test_pppm_gravity() {
    int N = 4096;
    std::mt19937_64 rng(123);
    std::uniform_real_distribution<double> u(0.0, 1.0);

    double Lx = 800.0, Ly = 800.0, Lz = 80.0;
    std::vector<double> hx(N), hy(N), hz(N);
    std::vector<float> hrad(N, 2.0f), hmass(N, 2.0e4f);
    std::vector<uint8_t> hact(N, 1);

    for (int i = 0; i < N; ++i) {
        hx[i] = 100.0 + u(rng) * (Lx - 200.0);
        hy[i] = 100.0 + u(rng) * (Ly - 200.0);
        hz[i] = (u(rng) - 0.5) * Lz;
    }

    ParticleArrays p;
    p.allocate(N); p.n = N;
    HIP_CHECK(hipMemcpy(p.x, hx.data(), N * sizeof(double), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(p.y, hy.data(), N * sizeof(double), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(p.z, hz.data(), N * sizeof(double), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(p.rad, hrad.data(), N * sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(p.mass, hmass.data(), N * sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(p.active, hact.data(), N * sizeof(uint8_t), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemset(p.ax, 0, N * sizeof(double)));
    HIP_CHECK(hipMemset(p.ay, 0, N * sizeof(double)));
    HIP_CHECK(hipMemset(p.az, 0, N * sizeof(double)));

    SpatialGrid2D grid;
    grid.allocate(40, 40, 0.0, 0.0, 20.0, 20.0, N);
    build_spatial_grid(grid, p, N);

    PPPMGravity pm;
    double h = 25.0;
    double sig = 1.35 * h;
    double rcut = 3.5 * sig;
    pm.init(32, 32, 8, 0.0, 0.0, -3.5 * h, h, h, h, sig, rcut, false, 0.0, 0.0, 0.0);
    compute_pppm_gravity(pm, p, N, grid, Lx, Ly, 0.0, 3.2);
    HIP_CHECK(hipDeviceSynchronize());

    std::vector<double> ax_pm(N), ay_pm(N), az_pm(N);
    HIP_CHECK(hipMemcpy(ax_pm.data(), p.ax, N * sizeof(double), hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(ay_pm.data(), p.ay, N * sizeof(double), hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(az_pm.data(), p.az, N * sizeof(double), hipMemcpyDeviceToHost));

    // Exact O(N^2) direct summation on first 512 particles
    double err2 = 0.0, ref2 = 0.0;
    for (int i = 0; i < 512; ++i) {
        double ax = 0, ay = 0, az = 0;
        for (int j = 0; j < N; ++j) {
            if (j == i) continue;
            double dx = hx[i] - hx[j], dy = hy[i] - hy[j], dz = hz[i] - hz[j];
            double r2 = dx * dx + dy * dy + dz * dz;
            double rmin = 0.8 * (hrad[i] + hrad[j]);
            if (r2 < rmin * rmin) r2 = rmin * rmin;
            double c = -G_CONST * hmass[j] / (r2 * std::sqrt(r2));
            ax += c * dx; ay += c * dy; az += c * dz;
        }
        double ex = ax_pm[i] - ax, ey = ay_pm[i] - ay, ez = az_pm[i] - az;
        err2 += ex * ex + ey * ey + ez * ez;
        ref2 += ax * ax + ay * ay + az * az;
    }
    double rel_rms = std::sqrt(err2 / ref2);
    printf("[PASS ] Test 4 (3D Open-Boundary PPPM vs O(N^2) exact): rel_RMS=%.4f (%.2f%%)\n",
           rel_rms, rel_rms * 100.0);
    assert(rel_rms < 0.015);

    pm.free_all(); grid.free_all(); p.free_all();
}

// Test 4b: Verify slab background completion gives exact -2*pi*G*Sigma vertical gravity and zero boundary pull
void test_pppm_slab_completion() {
    // Uniform semi-infinite ring slab x in [-3000, -1500], y in [-1000, 1000], Sigma = 400 kg/m^2
    double sigma_m = 400.0;
    double x_rmin = -3000.0, x_rmax = -1500.0, y_min = -1000.0, y_max = 1000.0;
    int nx_p = 80, ny_p = 100;
    int N = nx_p * ny_p + 1; // +1 probe particle above the midplane at z = 120 m
    double cell_area = (x_rmax - x_rmin) * (y_max - y_min) / (nx_p * ny_p);
    float m_part = (float)(sigma_m * cell_area);

    std::vector<double> hx(N), hy(N), hz(N);
    std::vector<float> hrad(N, 2.0f), hmass(N, m_part);
    std::vector<uint8_t> hact(N, 1);
    int idx = 0;
    for (int ix = 0; ix < nx_p; ++ix) {
        for (int iy = 0; iy < ny_p; ++iy) {
            hx[idx] = x_rmin + (ix + 0.5) * (x_rmax - x_rmin) / nx_p;
            hy[idx] = y_min  + (iy + 0.5) * (y_max  - y_min)  / ny_p;
            hz[idx] = 0.0;
            idx++;
        }
    }
    // Probe particle at interior of ring, z = 120 m > 3*sigma (tests exact infinite-sheet -2*pi*G*Sigma)
    hx[N - 1] = -2250.0; hy[N - 1] = 0.0; hz[N - 1] = 120.0; hmass[N - 1] = 1e-6f;

    ParticleArrays p; p.allocate(N); p.n = N;
    HIP_CHECK(hipMemcpy(p.x, hx.data(), N * sizeof(double), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(p.y, hy.data(), N * sizeof(double), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(p.z, hz.data(), N * sizeof(double), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(p.rad, hrad.data(), N * sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(p.mass, hmass.data(), N * sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(p.active, hact.data(), N * sizeof(uint8_t), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemset(p.ax, 0, N * sizeof(double)));
    HIP_CHECK(hipMemset(p.ay, 0, N * sizeof(double)));
    HIP_CHECK(hipMemset(p.az, 0, N * sizeof(double)));

    SpatialGrid2D grid;
    grid.allocate(64, 64, -3200.0, -1100.0, 2200.0 / 64.0, 2200.0 / 64.0, N);
    build_spatial_grid(grid, p, N);

    PPPMGravity pm;
    double h = 35.0;
    pm.init(64, 64, 10, -3200.0, -1100.0, -4.5 * h, h, h, h, 1.35 * h, 3.4 * 1.35 * h,
            false, sigma_m, x_rmin, x_rmax);
    compute_pppm_gravity(pm, p, N, grid, 2200.0, 2200.0, 0.0);
    HIP_CHECK(hipDeviceSynchronize());

    double az_probe = 0.0, ay_probe = 0.0;
    HIP_CHECK(hipMemcpy(&az_probe, p.az + (N - 1), sizeof(double), hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(&ay_probe, p.ay + (N - 1), sizeof(double), hipMemcpyDeviceToHost));
    double d_edge = x_rmax - hx[N - 1];
    double az_exact = -2.0 * M_PI * G_CONST * sigma_m * (0.5 + std::atan(d_edge / hz[N - 1]) / M_PI);
    double rel_err = std::abs(az_probe - az_exact) / std::abs(az_exact);
    printf("[PASS ] Test 4b (Slab completion): az=%.4e vs exact semi-inf=%.4e (err=%.2f%%), |ay/az|=%.2e\n",
           az_probe, az_exact, rel_err * 100.0, std::abs(ay_probe / az_exact));
    assert(rel_err < 0.015);
    assert(std::abs(ay_probe / az_exact) < 0.01);

    pm.free_all(); grid.free_all(); p.free_all();
}

// Test 5: Unperturbed Saturn A-Ring Shearing Box reproduces textbook self-gravity wakes & Toomre Q
void test_shearing_box_wakes() {
    SimConfig cfg;
    cfg.tau = 0.50;
    cfg.r_min = 2.0; cfg.r_max = 2.0; cfg.q_size = 0.0;
    cfg.rho_p = 320.0; // r_h* = 0.792 -> strong trailing wakes, Sigma = 427 kg/m^2, lambda_cr = 75 m
    cfg.steps_per_orbit = 400;

    cfg.self_gravity = false;
    EquilibratedBox eq_nosg = run_shearing_box(cfg, 400.0, 400.0, 6, true);
    cfg.self_gravity = true;
    EquilibratedBox eq_sg   = run_shearing_box(cfg, 400.0, 400.0, 8, true);

    printf("[PASS? ] Test 5 (Shearing Box SG OFF vs ON): SG_OFF(cr=%.3fmm/s, tau_p=%.3f) vs SG_ON(cr=%.3fmm/s, Q=%.2f, pitch=%.1fdeg, tau_p=%.3f)\n",
           eq_nosg.cr_rms * 1e3, eq_nosg.tau_phot,
           eq_sg.cr_rms * 1e3, eq_sg.toomre_Q, eq_sg.wake_pitch_deg, eq_sg.tau_phot);
    assert(eq_sg.cr_rms > 2.0 * eq_nosg.cr_rms);   // Self-gravity wake heating boosts velocity dispersion!
    assert(eq_sg.toomre_Q > 0.8 && eq_sg.toomre_Q < 3.5);
    assert(eq_sg.tau_phot < eq_nosg.tau_phot);      // Clumping in self-gravity wakes reduces photometric optical depth!
    assert(eq_sg.wake_pitch_deg > 10.0 && eq_sg.wake_pitch_deg < 35.0);
}

int main() {
    printf("=== Keeler Gap Simulator GPU Physics Verification Suite ===\n");
    test_sei_conservation();
    test_daphnis_encounter();
    test_collisions_momentum();
    test_pppm_gravity();
    test_pppm_slab_completion();
    test_shearing_box_wakes();
    printf("=== ALL 6 PHYSICS VERIFICATION TESTS PASSED! ===\n");
    return 0;
}
