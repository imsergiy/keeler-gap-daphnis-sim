#pragma once

#include "sim_types.hpp"
#include <vector>

// Exact collisionless upstream perturbation table from y = -45*b to y_min.
// Eliminates the Jacobi truncation artifact caused by starting circular particles inside Daphnis's potential well.
struct UpstreamInflowTable {
    int nr = 64, nphi = 32;
    double b_min = 0.0, b_max = 0.0;
    // Host & device arrays of size nr * nphi: (dx, dz, dvx, dvy, dvz) at y = y_min
    std::vector<double> h_dx, h_dz, h_dvx, h_dvy, h_dvz;
    double *d_dx = nullptr, *d_dz = nullptr, *d_dvx = nullptr, *d_dvy = nullptr, *d_dvz = nullptr;

    void build(
        double b_lo, double b_hi, double y_inlet,
        double m_daphnis, double r_daphnis, double ae_d, double z_d, double z_phase)
    {
        b_min = b_lo;
        b_max = b_hi;
        nphi = (ae_d > 0.0 || z_d > 0.0) ? 32 : 1;
        int sz = nr * nphi;
        h_dx.assign(sz, 0.0);  h_dz.assign(sz, 0.0);
        h_dvx.assign(sz, 0.0); h_dvy.assign(sz, 0.0); h_dvz.assign(sz, 0.0);

        double gm_d = G_CONST * m_daphnis;
        double r_soft2 = (0.05 * r_daphnis) * (0.05 * r_daphnis);
        double dt = T_ORBIT / 800.0;
        double c = std::cos(OMEGA_KEELER * dt), s = std::sin(OMEGA_KEELER * dt);

        auto accel = [&](double rx, double ry, double rz, double t_cur,
                         double& ax, double& ay, double& az) {
            double xd, yd, zd;
            daphnis_position(t_cur, OMEGA_KEELER, ae_d, z_d, z_phase, xd, yd, zd);
            double dx = rx - xd, dy = ry - yd, dz = rz - zd;
            double r2 = dx * dx + dy * dy + dz * dz + r_soft2;
            double inv_r3 = 1.0 / (r2 * std::sqrt(r2));
            ax = -gm_d * dx * inv_r3;
            ay = -gm_d * dy * inv_r3;
            az = -gm_d * dz * inv_r3;
        };

        for (int ir = 0; ir < nr; ++ir) {
            double b = b_min + (b_max - b_min) * ir / (nr - 1);
            double y_start = -45.0 * b;
            double v_drift = 1.5 * OMEGA_KEELER * b;
            double t_flight = (y_inlet - y_start) / v_drift;
            for (int ip = 0; ip < nphi; ++ip) {
                double t_arrive = (2.0 * M_PI * ip / nphi) / OMEGA_KEELER;
                double t_cur = t_arrive - t_flight;
                double x = -b, y = y_start, z = 0.0;
                double vx = 0.0, vy = v_drift, vz = 0.0;
                double ax, ay, az;
                accel(x, y, z, t_cur, ax, ay, az);
                while (y < y_inlet) {
                    double px = x, py = y, pz = z, pvx = vx, pvy = vy, pvz = vz;
                    vx += 0.5 * dt * ax; vy += 0.5 * dt * ay; vz += 0.5 * dt * az;
                    sei_hill_drift(x, y, z, vx, vy, vz, OMEGA_KEELER, dt, c, s);
                    t_cur += dt;
                    accel(x, y, z, t_cur, ax, ay, az);
                    vx += 0.5 * dt * ax; vy += 0.5 * dt * ay; vz += 0.5 * dt * az;
                    if (y >= y_inlet) {
                        double f = (y_inlet - py) / std::max(1e-12, y - py);
                        x  = px  + f * (x  - px);
                        z  = pz  + f * (z  - pz);
                        vx = pvx + f * (vx - pvx);
                        vy = pvy + f * (vy - pvy);
                        vz = pvz + f * (vz - pvz);
                        break;
                    }
                }
                int idx = ir * nphi + ip;
                h_dx[idx]  = x - (-b);
                h_dz[idx]  = z;
                h_dvx[idx] = vx;
                h_dvy[idx] = vy - v_drift;
                h_dvz[idx] = vz;
            }
        }
    }

    void upload() {
        int sz = nr * nphi;
        HIP_CHECK(hipMalloc(&d_dx,  sz * sizeof(double)));
        HIP_CHECK(hipMalloc(&d_dz,  sz * sizeof(double)));
        HIP_CHECK(hipMalloc(&d_dvx, sz * sizeof(double)));
        HIP_CHECK(hipMalloc(&d_dvy, sz * sizeof(double)));
        HIP_CHECK(hipMalloc(&d_dvz, sz * sizeof(double)));
        HIP_CHECK(hipMemcpy(d_dx,  h_dx.data(),  sz * sizeof(double), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_dz,  h_dz.data(),  sz * sizeof(double), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_dvx, h_dvx.data(), sz * sizeof(double), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_dvy, h_dvy.data(), sz * sizeof(double), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_dvz, h_dvz.data(), sz * sizeof(double), hipMemcpyHostToDevice));
    }

    void eval_host(double b, double omega_t,
                   double& dx_o, double& dz_o, double& dvx_o, double& dvy_o, double& dvz_o) const
    {
        double fr = (b - b_min) / std::max(1e-12, b_max - b_min) * (nr - 1);
        fr = std::min((double)(nr - 1.0001), std::max(0.0, fr));
        int ir = (int)fr;
        double tr = fr - ir;

        double phi = std::fmod(omega_t, 2.0 * M_PI);
        if (phi < 0.0) phi += 2.0 * M_PI;
        double fp = (nphi > 1) ? (phi / (2.0 * M_PI) * nphi) : 0.0;
        int ip0 = (int)fp % nphi;
        int ip1 = (ip0 + 1) % nphi;
        double tp = (nphi > 1) ? (fp - std::floor(fp)) : 0.0;

        auto bilerp = [&](const std::vector<double>& tab) {
            double v00 = tab[ir * nphi + ip0],       v01 = tab[ir * nphi + ip1];
            double v10 = tab[(ir + 1) * nphi + ip0], v11 = tab[(ir + 1) * nphi + ip1];
            return (1.0 - tr) * ((1.0 - tp) * v00 + tp * v01) + tr * ((1.0 - tp) * v10 + tp * v11);
        };
        dx_o  = bilerp(h_dx);
        dz_o  = bilerp(h_dz);
        dvx_o = bilerp(h_dvx);
        dvy_o = bilerp(h_dvy);
        dvz_o = bilerp(h_dvz);
    }

    void free_all() {
        if (!d_dx) return;
        HIP_CHECK(hipFree(d_dx));  HIP_CHECK(hipFree(d_dz));
        HIP_CHECK(hipFree(d_dvx)); HIP_CHECK(hipFree(d_dvy)); HIP_CHECK(hipFree(d_dvz));
        d_dx = nullptr;
    }
};
