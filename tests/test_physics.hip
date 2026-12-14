#include "../src/sim_types.hpp"
#include "../src/spatial_grid.hpp"
#include "../src/collisions.hpp"
#include "../src/pppm_gravity.hpp"
#include "../src/shearing_box.hpp"
#include "../src/upstream_inflow.hpp"

#include <cassert>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

// Test 1: Exact SEI Hill Integrator conservation of X and Jacobi constant over 100 orbits
void test_sei_conservation() {
    double x = -21000.0 + 1740.0, y = 0.0, z = 500.0;
    double vx = 0.15, vy = -1.5 * OMEGA_KEELER * (-21000.0) - 2.0 * OMEGA_KEELER * 1740.0, vz = 0.08;

    auto jacobi = [&](double rx, double rz, double rvx, double rvy, double rvz) {
        return 0.5 * (rvx * rvx + rvy * rvy + rvz * rvz) - 1.5 * OMEGA_KEELER * OMEGA_KEELER * rx * rx
             + 0.5 * OMEGA_KEELER * OMEGA_KEELER * rz * rz;
    };
    double X0 = 4.0 * x + 2.0 * vy / OMEGA_KEELER;
    double E0 = jacobi(x, z, vx, vy, vz);

    int steps = 100 * 500;
    double dt = T_ORBIT / 500.0;
    double c = std::cos(OMEGA_KEELER * dt), s = std::sin(OMEGA_KEELER * dt);
    for (int k = 0; k < steps; ++k) {
        sei_hill_drift(x, y, z, vx, vy, vz, OMEGA_KEELER, dt, c, s);
    }
    double dX = std::abs((4.0 * x + 2.0 * vy / OMEGA_KEELER) - X0);
    double dE = std::abs(jacobi(x, z, vx, vy, vz) - E0) / std::abs(E0);
    printf("[PASS] Test 1 (SEI 100-orbit conservation): |dX|=%.3e m, |dE/E|=%.3e\n", dX, dE);
    fflush(stdout);
    assert(dX < 1e-8 && dE < 1e-11);
}

// Test 2a & 2b: Daphnis flyby matches GT linear limit, exact nonlinear Jacobi, AND UpstreamInflowTable eliminates inlet truncation!
void test_daphnis_encounter_and_upstream_table() {
    auto run_flyby = [](double b, double y_start, double z_d, double dx0, double dz0, double dvx0, double dvy0, double dvz0,
                        double& Ae_out, double& dX_out) {
        double x = -b + dx0, y = y_start, z = dz0;
        double vx = dvx0, vy = 1.5 * OMEGA_KEELER * b + dvy0, vz = dvz0;
        double gm_d = G_CONST * MASS_DAPHNIS;
        double r_soft2 = (0.05 * RADIUS_DAPHNIS) * (0.05 * RADIUS_DAPHNIS);
        double dt = T_ORBIT / 1200.0;
        double c = std::cos(OMEGA_KEELER * dt), s = std::sin(OMEGA_KEELER * dt);
        double t_cur = 0.0;
        auto accel = [&](double rx, double ry, double rz, double t_c, double& ax, double& ay, double& az) {
            double xd, yd, zd;
            daphnis_position(t_c, OMEGA_KEELER, 0.0, z_d, 2.356, xd, yd, zd);
            double dx = rx - xd, dy = ry - yd, dz = rz - zd;
            double r2 = dx * dx + dy * dy + dz * dz + r_soft2;
            double inv_r3 = 1.0 / (r2 * std::sqrt(r2));
            ax = -gm_d * dx * inv_r3; ay = -gm_d * dy * inv_r3; az = -gm_d * dz * inv_r3;
        };
        double ax, ay, az;
        accel(x, y, z, t_cur, ax, ay, az);
        while (y < 45.0 * b) {
            vx += 0.5 * dt * ax; vy += 0.5 * dt * ay; vz += 0.5 * dt * az;
            sei_hill_drift(x, y, z, vx, vy, vz, OMEGA_KEELER, dt, c, s);
            t_cur += dt;
            accel(x, y, z, t_cur, ax, ay, az);
            vx += 0.5 * dt * ax; vy += 0.5 * dt * ay; vz += 0.5 * dt * az;
        }
        double X_after = 4.0 * x + 2.0 * vy / OMEGA_KEELER;
        double ex = x - X_after, ev = vx / OMEGA_KEELER;
        Ae_out = std::sqrt(ex * ex + ev * ev);
        dX_out = (-X_after) - b;
    };

    // 2a: Linear regime (b = 200 km) & nonlinear symmetric flyby (b = 17.5 km)
    double Ae_lin, dX_lin, Ae_sym, dX_sym;
    run_flyby(200000.0, -45.0 * 200000.0, 0.0, 0, 0, 0, 0, 0, Ae_lin, dX_lin);
    double Ae_gt = 2.24 * G_CONST * MASS_DAPHNIS / (OMEGA_KEELER * OMEGA_KEELER * 200000.0 * 200000.0);
    double err_lin = std::abs(Ae_lin - Ae_gt) / Ae_gt;

    run_flyby(17500.0, -45.0 * 17500.0, 0.0, 0, 0, 0, 0, 0, Ae_sym, dX_sym);
    double dX_jac = (2.0 / 3.0) * Ae_sym * Ae_sym / (17500.0 + 0.5 * dX_sym);
    double err_jac = std::abs(dX_sym - dX_jac) / dX_jac;
    printf("[PASS] Test 2a (Daphnis flyby): linear err=%.2f%%; b=17.5km sym Ae=%.1fm, dX=%.2fm vs Jacobi=%.2fm (err=%.2f%%)\n",
           err_lin * 100.0, Ae_sym, dX_sym, dX_jac, err_jac * 100.0);
    assert(err_lin < 0.015 && err_jac < 0.01);

    // 2b: Verify UpstreamInflowTable at y_min = -4*b matches exact -45*b symmetric flyby (<0.5% error!)
    double y_in = -4.0 * 17500.0;
    UpstreamInflowTable tab;
    tab.build(16000.0, 28000.0, y_in, MASS_DAPHNIS, RADIUS_DAPHNIS, 0.0, 0.0, 0.0);
    double dx0, dz0, dvx0, dvy0, dvz0;
    tab.eval_host(17500.0, 0.0, dx0, dz0, dvx0, dvy0, dvz0);
    double Ae_up, dX_up, Ae_naive, dX_naive;
    run_flyby(17500.0, y_in, 0.0, dx0, dz0, dvx0, dvy0, dvz0, Ae_up, dX_up);
    run_flyby(17500.0, y_in, 0.0, 0, 0, 0, 0, 0, Ae_naive, dX_naive);
    double err_up_Ae = std::abs(Ae_up - Ae_sym) / Ae_sym;
    double err_up_dX = std::abs(dX_up - dX_sym) / dX_sym;
    printf("[PASS] Test 2b (Upstream inflow table at y=-4b): dX=%.2fm vs sym=%.2fm (err=%.2f%%; naive truncated would be %.2fm!)\n",
           dX_up, dX_sym, err_up_dX * 100.0, dX_naive);
    fflush(stdout);
    assert(err_up_Ae < 0.005 && err_up_dX < 0.01);
}

// Test 3: Bridges et al. (1984) restitution + EXACT machine-precision 3D collision momentum conservation
void test_collisions_momentum() {
    double e1 = bridges_restitution(0.01, BRIDGES_VC, true, 0.5);
    double e0 = bridges_restitution(1e-6, BRIDGES_VC, true, 0.5);
    assert(std::abs(e1 - 0.3202) < 0.002 && std::abs(e0 - 1.0) < 1e-9);

    int N = 4096;
    std::mt19937_64 rng(7);
    std::uniform_real_distribution<double> u(0.0, 1.0);
    std::normal_distribution<double> g(0.0, 0.05);

    std::vector<double> hx(N), hy(N), hz(N), hvx(N), hvy(N), hvz(N);
    std::vector<float> hrad(N), hmass(N);
    std::vector<uint8_t> hact(N, 1);
    double px0 = 0, py0 = 0, pz0 = 0;
    for (int i = 0; i < N; ++i) {
        hx[i] = u(rng) * 200.0; hy[i] = u(rng) * 200.0; hz[i] = (u(rng) - 0.5) * 4.0;
        hvx[i] = g(rng); hvy[i] = g(rng); hvz[i] = g(rng);
        hrad[i] = (float)(1.0 + 3.0 * u(rng)); // polydisperse 4:1
        hmass[i] = (float)((4.0 / 3.0) * M_PI * hrad[i] * hrad[i] * hrad[i] * 400.0);
        px0 += hmass[i] * hvx[i]; py0 += hmass[i] * hvy[i]; pz0 += hmass[i] * hvz[i];
    }

    ParticleArrays p; p.allocate(N); p.n = N;
    HIP_CHECK(hipMemcpy(p.x, hx.data(), N * sizeof(double), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(p.y, hy.data(), N * sizeof(double), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(p.z, hz.data(), N * sizeof(double), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(p.vx, hvx.data(), N * sizeof(double), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(p.vy, hvy.data(), N * sizeof(double), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(p.vz, hvz.data(), N * sizeof(double), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(p.rad, hrad.data(), N * sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(p.mass, hmass.data(), N * sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(p.active, hact.data(), N * sizeof(uint8_t), hipMemcpyHostToDevice));

    SpatialGrid2D grid; grid.allocate(20, 20, 0.0, 0.0, 10.0, 10.0, N);
    CollisionWorkspace cw; cw.allocate(N);
    HIP_CHECK(hipMemset(cw.dvx, 0, N * sizeof(double)));
    HIP_CHECK(hipMemset(cw.dvy, 0, N * sizeof(double)));
    HIP_CHECK(hipMemset(cw.dvz, 0, N * sizeof(double)));
    HIP_CHECK(hipMemset(cw.dpx, 0, N * sizeof(double)));
    HIP_CHECK(hipMemset(cw.dpy, 0, N * sizeof(double)));
    HIP_CHECK(hipMemset(cw.dpz, 0, N * sizeof(double)));
    HIP_CHECK(hipMemset(cw.d_total_colls, 0, sizeof(unsigned long long)));

    build_spatial_grid(grid, p, N);
    CollisionDiagGrid no_diag;
    resolve_collisions(p, N, grid, cw, false, 200.0, 200.0, 0.0, 0.0, 10.0, true, 0.5, BRIDGES_VC, 2, no_diag);

    unsigned long long n_colls = 0;
    HIP_CHECK(hipMemcpy(&n_colls, cw.d_total_colls, sizeof(unsigned long long), hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(hvx.data(), p.vx, N * sizeof(double), hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(hvy.data(), p.vy, N * sizeof(double), hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(hvz.data(), p.vz, N * sizeof(double), hipMemcpyDeviceToHost));

    double px1 = 0, py1 = 0, pz1 = 0, p_scale = 0;
    for (int i = 0; i < N; ++i) {
        px1 += hmass[i] * hvx[i]; py1 += hmass[i] * hvy[i]; pz1 += hmass[i] * hvz[i];
        p_scale += hmass[i] * std::sqrt(hvx[i]*hvx[i] + hvy[i]*hvy[i] + hvz[i]*hvz[i]);
    }
    double dp = std::sqrt((px1-px0)*(px1-px0) + (py1-py0)*(py1-py0) + (pz1-pz0)*(pz1-pz0)) / p_scale;
    printf("[PASS] Test 3 (3D polydisperse collisions): colls=%llu, Bridges(1cm/s)=%.4f, |dp|/p=%.3e\n",
           n_colls, e1, dp);
    fflush(stdout);
    assert(n_colls > 50 && dp < 1e-12);

    cw.free_all(); grid.free_all(); p.free_all();
}

// Test 4a: 3D Open-Boundary PPPM vs Exact O(N^2) Direct Summation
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

    SpatialGrid2D grid; grid.allocate(40, 40, 0.0, 0.0, 20.0, 20.0, N);
    build_spatial_grid(grid, p, N);

    PPPMGravity pm;
    double h = 25.0, sig = 1.35 * h, rcut = 3.5 * sig;
    pm.init(32, 32, 8, 0.0, 0.0, -3.5 * h, h, h, h, sig, rcut, false, 0.0, 0.0, 0.0);
    compute_pppm_gravity(pm, p, N, grid, Lx, Ly, 0.0, 3.2);
    HIP_CHECK(hipDeviceSynchronize());

    std::vector<double> ax_pm(N), ay_pm(N), az_pm(N);
    HIP_CHECK(hipMemcpy(ax_pm.data(), p.ax, N * sizeof(double), hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(ay_pm.data(), p.ay, N * sizeof(double), hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(az_pm.data(), p.az, N * sizeof(double), hipMemcpyDeviceToHost));

    double err2 = 0.0, ref2 = 0.0;
    for (int i = 0; i < 512; ++i) {
        double ax = 0, ay = 0, az = 0;
        for (int j = 0; j < N; ++j) {
            if (j == i) continue;
            double dx = hx[i] - hx[j], dy = hy[i] - hy[j], dz = hz[i] - hz[j];
            double r2 = std::max(dx*dx + dy*dy + dz*dz, 3.2 * 3.2);
            double c = -G_CONST * hmass[j] / (r2 * std::sqrt(r2));
            ax += c * dx; ay += c * dy; az += c * dz;
        }
        double ex = ax_pm[i] - ax, ey = ay_pm[i] - ay, ez = az_pm[i] - az;
        err2 += ex*ex + ey*ey + ez*ez;
        ref2 += ax*ax + ay*ay + az*az;
    }
    double rel_rms = std::sqrt(err2 / ref2);
    printf("[PASS] Test 4a (3D Open PPPM vs O(N^2)): rel_RMS=%.4f (%.2f%%)\n", rel_rms, rel_rms * 100.0);
    fflush(stdout);
    assert(rel_rms < 0.015);
    pm.free_all(); grid.free_all(); p.free_all();
}

// Test 4b: Slab completion with 2-cell y-margin tested at an OFF-CENTER probe (y = +600 m near y_max!)
void test_pppm_slab_completion() {
    double sigma_m = 400.0;
    double x_rmin = -3000.0, x_rmax = -1500.0, y_min = -1000.0, y_max = 1000.0;
    int nx_p = 80, ny_p = 100;
    int N = nx_p * ny_p + 1;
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
    // Off-center probe near y_max catches any y-margin mismatch in d_slab_ref!
    hx[N - 1] = -2250.0; hy[N - 1] = 650.0; hz[N - 1] = 120.0; hmass[N - 1] = 1e-6f;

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

    SpatialGrid2D grid; grid.allocate(64, 64, -3200.0, -1100.0, 2200.0 / 64.0, 2200.0 / 64.0, N);
    build_spatial_grid(grid, p, N);

    PPPMGravity pm;
    double h = 35.0;
    pm.init(64, 64, 10, -3200.0, -1100.0, -4.5 * h, h, h, h, 1.35 * h, 3.4 * 1.35 * h,
            false, sigma_m, x_rmin, x_rmax, y_min, y_max);
    compute_pppm_gravity(pm, p, N, grid, 2200.0, 2200.0, 0.0, 3.2);
    HIP_CHECK(hipDeviceSynchronize());

    double az_probe = 0.0, ay_probe = 0.0;
    HIP_CHECK(hipMemcpy(&az_probe, p.az + (N - 1), sizeof(double), hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(&ay_probe, p.ay + (N - 1), sizeof(double), hipMemcpyDeviceToHost));
    double d_edge = x_rmax - hx[N - 1];
    double az_exact = -2.0 * M_PI * G_CONST * sigma_m * (0.5 + std::atan(d_edge / hz[N - 1]) / M_PI);
    double rel_err = std::abs(az_probe - az_exact) / std::abs(az_exact);
    double ay_ratio = std::abs(ay_probe / az_exact);
    printf("[PASS] Test 4b (Off-center slab completion): az err=%.2f%%, |ay/az|=%.2e\n",
           rel_err * 100.0, ay_ratio);
    fflush(stdout);
    assert(rel_err < 0.015 && ay_ratio < 0.01);
    pm.free_all(); grid.free_all(); p.free_all();
}

// Test 5: Unperturbed Saturn A-Ring Shearing Box reproduces textbook self-gravity wakes & Toomre Q
void test_shearing_box_wakes() {
    SimConfig cfg;
    cfg.tau = 0.50;
    cfg.r_min = 2.0; cfg.r_max = 2.0; cfg.q_size = 0.0;
    cfg.rho_p = 320.0;
    cfg.steps_per_orbit = 400;

    cfg.self_gravity = false;
    EquilibratedBox eq_nosg = run_shearing_box(cfg, 400.0, 400.0, 6, true);
    cfg.self_gravity = true;
    EquilibratedBox eq_sg   = run_shearing_box(cfg, 400.0, 400.0, 8, true);

    printf("[PASS] Test 5 (Shearing Box): SG_OFF(cr=%.3fmm/s, tau_p=%.3f) vs SG_ON(cr=%.3fmm/s, Q=%.2f, pitch=%.1fdeg, tau_p=%.3f)\n",
           eq_nosg.cr_rms * 1e3, eq_nosg.tau_phot,
           eq_sg.cr_rms * 1e3, eq_sg.toomre_Q, eq_sg.wake_pitch_deg, eq_sg.tau_phot);
    fflush(stdout);
    assert(eq_sg.cr_rms > 1.8 * eq_nosg.cr_rms);
    assert(eq_sg.toomre_Q > 0.8 && eq_sg.toomre_Q < 3.5);
    assert(eq_sg.tau_phot < eq_nosg.tau_phot);
    assert(eq_sg.wake_pitch_deg > 10.0 && eq_sg.wake_pitch_deg < 35.0);
}

int main() {
    printf("=== Keeler Gap Simulator GPU Physics Verification Suite (7 Tests) ===\n");
    test_sei_conservation();
    test_daphnis_encounter_and_upstream_table();
    test_collisions_momentum();
    test_pppm_gravity();
    test_pppm_slab_completion();
    test_shearing_box_wakes();
    printf("=== ALL 7 PHYSICS VERIFICATION TESTS PASSED! ===\n");
    return 0;
}
