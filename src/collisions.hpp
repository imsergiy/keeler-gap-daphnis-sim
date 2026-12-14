#pragma once

#include "sim_types.hpp"
#include "spatial_grid.hpp"

struct CollisionWorkspace {
    int cap = 0;
    double* dvx = nullptr;
    double* dvy = nullptr;
    double* dvz = nullptr;
    double* dpx = nullptr;
    double* dpy = nullptr;
    double* dpz = nullptr;
    int*    hit_count = nullptr;
    unsigned long long* d_total_colls = nullptr;

    void allocate(int capacity) {
        cap = capacity;
        HIP_CHECK(hipMalloc(&dvx, cap * sizeof(double)));
        HIP_CHECK(hipMalloc(&dvy, cap * sizeof(double)));
        HIP_CHECK(hipMalloc(&dvz, cap * sizeof(double)));
        HIP_CHECK(hipMalloc(&dpx, cap * sizeof(double)));
        HIP_CHECK(hipMalloc(&dpy, cap * sizeof(double)));
        HIP_CHECK(hipMalloc(&dpz, cap * sizeof(double)));
        HIP_CHECK(hipMalloc(&hit_count, cap * sizeof(int)));
        HIP_CHECK(hipMalloc(&d_total_colls, sizeof(unsigned long long)));
    }

    void free_all() {
        if (!dvx) return;
        HIP_CHECK(hipFree(dvx)); HIP_CHECK(hipFree(dvy)); HIP_CHECK(hipFree(dvz));
        HIP_CHECK(hipFree(dpx)); HIP_CHECK(hipFree(dpy)); HIP_CHECK(hipFree(dpz));
        HIP_CHECK(hipFree(hit_count));
        HIP_CHECK(hipFree(d_total_colls));
        dvx = nullptr;
    }
};

struct CollisionDiagGrid {
    bool enabled = false;
    int nx = 0, ny = 0;
    double x0 = 0.0, y0 = 0.0, inv_dx = 1.0, inv_dy = 1.0;
    double* coll_count = nullptr;
    double* coll_flux  = nullptr; // sum of J_y * (x_i - x_j)
    double* coll_dEz   = nullptr; // sum of vertical kinetic energy change
    double* coll_dEtot = nullptr; // sum of total kinetic energy change
};

__device__ inline double wrap_delta(double d, double L) {
    if (d >  0.5 * L) d -= L;
    if (d < -0.5 * L) d += L;
    return d;
}

__global__ void k_resolve_collisions_pass(
    int n,
    const double* __restrict__ px, const double* __restrict__ py, const double* __restrict__ pz,
    const double* __restrict__ vx, const double* __restrict__ vy, const double* __restrict__ vz,
    const float*  __restrict__ rad, const float* __restrict__ mass,
    const uint8_t* __restrict__ active,
    const int* __restrict__ cell_start, const int* __restrict__ cell_end,
    const int* __restrict__ sorted_idx,
    int gnx, int gny, double gx0, double gy0, double g_inv_dx, double g_inv_dy,
    bool periodic_xy, double Lx, double Ly, double shear_dy, double shear_dvy,
    double dt, bool use_bridges, double fixed_eps, double bridges_vc,
    double pos_relax,
    double* __restrict__ dvx, double* __restrict__ dvy, double* __restrict__ dvz,
    double* __restrict__ dpx, double* __restrict__ dpy, double* __restrict__ dpz,
    int* __restrict__ hit_count, unsigned long long* __restrict__ total_colls,
    CollisionDiagGrid diag)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n || !active[i]) return;

    double xi = px[i], yi = py[i], zi = pz[i];
    double vxi = vx[i], vyi = vy[i], vzi = vz[i];
    double ri = (double)rad[i];
    double mi = (double)mass[i];
    double inv_mi = 1.0 / mi;

    int ix0 = (int)floor((xi - gx0) * g_inv_dx);
    int iy0 = (int)floor((yi - gy0) * g_inv_dy);
    if (ix0 < 0) ix0 = 0; else if (ix0 >= gnx) ix0 = gnx - 1;
    if (iy0 < 0) iy0 = 0; else if (iy0 >= gny) iy0 = gny - 1;

    unsigned long long local_colls = 0;

    for (int ox = -1; ox <= 1; ++ox) {
        int nx_c = ix0 + ox;
        int x_wrap = 0;
        if (nx_c < 0) {
            if (!periodic_xy) continue;
            nx_c += gnx;
            x_wrap = -1; // neighbor j is at +Lx, ghost is at xj - Lx
        } else if (nx_c >= gnx) {
            if (!periodic_xy) continue;
            nx_c -= gnx;
            x_wrap = +1; // neighbor j is at -Lx, ghost is at xj + Lx
        }

        // For shearing periodic x-wraps, center y search around shifted coordinate
        int iy_center = iy0;
        int oy_lo = -1, oy_hi = 1;
        if (x_wrap != 0) {
            // ghost yj_img = yj - x_wrap * shear_dy => yj near yi + x_wrap * shear_dy
            double y_search = yi + (double)x_wrap * shear_dy;
            y_search = y_search - Ly * floor((y_search - gy0) / Ly);
            iy_center = (int)floor((y_search - gy0) * g_inv_dy);
            oy_lo = -1;
            oy_hi = 2;
        }

        for (int oy = oy_lo; oy <= oy_hi; ++oy) {
            int ny_c = iy_center + oy;
            if (ny_c < 0 || ny_c >= gny) {
                if (!periodic_xy) continue;
                ny_c = ((ny_c % gny) + gny) % gny;
            }
            int cid = ny_c * gnx + nx_c;
            int st = cell_start[cid];
            int en = cell_end[cid];

            for (int k = st; k < en; ++k) {
                int j = sorted_idx[k];
                // Process every unordered pair (i, j) strictly once for exact momentum conservation
                if (j <= i) continue;

                double dx = xi - (px[j] + (double)x_wrap * Lx);
                double dy = yi - (py[j] - (double)x_wrap * shear_dy);
                if (periodic_xy) {
                    dy = wrap_delta(dy, Ly);
                }
                double dz = zi - pz[j];
                double r_sum = ri + (double)rad[j];
                double r2 = dx * dx + dy * dy + dz * dz;

                double rvx = vxi - vx[j];
                double rvy = vyi - (vy[j] - (double)x_wrap * shear_dvy);
                double rvz = vzi - vz[j];

                bool collided = false;
                double nx_u = 0.0, ny_u = 0.0, nz_u = 0.0;
                double vn = 0.0;
                double overlap = 0.0;
                double dt_rem = 0.0;

                if (r2 < r_sum * r_sum) {
                    double dist = sqrt(r2);
                    if (dist > 1e-12) {
                        double inv_d = 1.0 / dist;
                        nx_u = dx * inv_d;
                        ny_u = dy * inv_d;
                        nz_u = dz * inv_d;
                    } else {
                        nx_u = 1.0; ny_u = 0.0; nz_u = 0.0;
                    }
                    vn = rvx * nx_u + rvy * ny_u + rvz * nz_u;
                    overlap = r_sum - dist;
                    collided = true;
                } else if (dt > 0.0) {
                    // Quadratic time-of-impact check within [0, dt] prevents fast-particle tunneling
                    double rv = dx * rvx + dy * rvy + dz * rvz;
                    if (rv < 0.0) {
                        double v2 = rvx * rvx + rvy * rvy + rvz * rvz;
                        double c = r2 - r_sum * r_sum;
                        double disc = rv * rv - v2 * c;
                        if (disc >= 0.0 && v2 > 1e-24) {
                            double tc = (-rv - sqrt(disc)) / v2;
                            if (tc >= 0.0 && tc <= dt) {
                                double cx = dx + rvx * tc;
                                double cy = dy + rvy * tc;
                                double cz = dz + rvz * tc;
                                double inv_r = 1.0 / r_sum;
                                nx_u = cx * inv_r;
                                ny_u = cy * inv_r;
                                nz_u = cz * inv_r;
                                vn = rvx * nx_u + rvy * ny_u + rvz * nz_u;
                                dt_rem = dt - tc;
                                collided = (vn < 0.0);
                            }
                        }
                    }
                }

                if (!collided) continue;

                double mj = (double)mass[j];
                double inv_mj = 1.0 / mj;
                double inv_m_sum = inv_mi + inv_mj;

                double dvi_x = 0.0, dvi_y = 0.0, dvi_z = 0.0;
                double dvj_x = 0.0, dvj_y = 0.0, dvj_z = 0.0;
                double J = 0.0;

                if (vn < 0.0) {
                    double eps = bridges_restitution(-vn, bridges_vc, use_bridges, fixed_eps);
                    J = -(1.0 + eps) * vn / inv_m_sum;
                    dvi_x =  J * inv_mi * nx_u;
                    dvi_y =  J * inv_mi * ny_u;
                    dvi_z =  J * inv_mi * nz_u;
                    dvj_x = -J * inv_mj * nx_u;
                    dvj_y = -J * inv_mj * ny_u;
                    dvj_z = -J * inv_mj * nz_u;

                    atomicAdd(&dvx[i], dvi_x);
                    atomicAdd(&dvy[i], dvi_y);
                    atomicAdd(&dvz[i], dvi_z);
                    atomicAdd(&dvx[j], dvj_x);
                    atomicAdd(&dvy[j], dvj_y);
                    atomicAdd(&dvz[j], dvj_z);
                    atomicAdd(&hit_count[i], 1);
                    atomicAdd(&hit_count[j], 1);
                    local_colls++;

                    if (dt_rem > 0.0) {
                        atomicAdd(&dpx[i], dvi_x * dt_rem);
                        atomicAdd(&dpy[i], dvi_y * dt_rem);
                        atomicAdd(&dpz[i], dvi_z * dt_rem);
                        atomicAdd(&dpx[j], dvj_x * dt_rem);
                        atomicAdd(&dpy[j], dvj_y * dt_rem);
                        atomicAdd(&dpz[j], dvj_z * dt_rem);
                    }

                    if (diag.enabled) {
                        double xm = xi - 0.5 * dx;
                        double ym = yi - 0.5 * dy;
                        int bx = (int)floor((xm - diag.x0) * diag.inv_dx);
                        int by = (int)floor((ym - diag.y0) * diag.inv_dy);
                        if (bx >= 0 && bx < diag.nx && by >= 0 && by < diag.ny) {
                            int b = by * diag.nx + bx;
                            double flux_val = (J * ny_u) * dx; // J_y * (x_i - x_j)
                            double dEz = 0.5 * mi * ((vzi + dvi_z) * (vzi + dvi_z) - vzi * vzi)
                                       + 0.5 * mj * ((vz[j] + dvj_z) * (vz[j] + dvj_z) - vz[j] * vz[j]);
                            double dEt = -0.5 * (1.0 - eps * eps) * vn * vn / inv_m_sum;
                            atomicAdd(&diag.coll_count[b], 1.0);
                            atomicAdd(&diag.coll_flux[b],  flux_val);
                            atomicAdd(&diag.coll_dEz[b],   dEz);
                            atomicAdd(&diag.coll_dEtot[b], dEt);
                        }
                    }
                }

                if (overlap > 0.0) {
                    // Conservative center-of-mass-preserving overlap separation
                    double sep = pos_relax * overlap / inv_m_sum;
                    atomicAdd(&dpx[i],  sep * inv_mi * nx_u);
                    atomicAdd(&dpy[i],  sep * inv_mi * ny_u);
                    atomicAdd(&dpz[i],  sep * inv_mi * nz_u);
                    atomicAdd(&dpx[j], -sep * inv_mj * nx_u);
                    atomicAdd(&dpy[j], -sep * inv_mj * ny_u);
                    atomicAdd(&dpz[j], -sep * inv_mj * nz_u);
                }
            }
        }
    }

    if (local_colls > 0) {
        atomicAdd(total_colls, local_colls);
    }
}

__global__ void k_apply_collision_deltas(
    int n,
    double* __restrict__ px, double* __restrict__ py, double* __restrict__ pz,
    double* __restrict__ vx, double* __restrict__ vy, double* __restrict__ vz,
    const uint8_t* __restrict__ active,
    double* __restrict__ dvx, double* __restrict__ dvy, double* __restrict__ dvz,
    double* __restrict__ dpx, double* __restrict__ dpy, double* __restrict__ dpz,
    int* __restrict__ hit_count)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n || !active[i]) return;
    int hc = hit_count[i];
    if (hc > 0) {
        // Exact Jacobi sum for single hits; damp slightly only if >2 simultaneous hits occur in one pass
        double v_scale = (hc <= 2) ? 1.0 : (1.5 / (double)hc);
        vx[i] += dvx[i] * v_scale;
        vy[i] += dvy[i] * v_scale;
        vz[i] += dvz[i] * v_scale;
        dvx[i] = dvy[i] = dvz[i] = 0.0;
        hit_count[i] = 0;
    }
    double dx = dpx[i], dy = dpy[i], dz = dpz[i];
    if (dx != 0.0 || dy != 0.0 || dz != 0.0) {
        px[i] += dx;
        py[i] += dy;
        pz[i] += dz;
        dpx[i] = dpy[i] = dpz[i] = 0.0;
    }
}

inline void resolve_collisions(
    ParticleArrays& p, int n_slots,
    const SpatialGrid2D& grid, CollisionWorkspace& cw,
    bool periodic_xy, double Lx, double Ly, double shear_dy, double shear_dvy,
    double dt, bool use_bridges, double fixed_eps, double bridges_vc,
    int n_passes, CollisionDiagGrid diag)
{
    if (n_slots <= 0) return;
    int blk = 256;
    int grd = (n_slots + blk - 1) / blk;
    for (int pass = 0; pass < n_passes; ++pass) {
        double pass_dt = (pass == 0) ? dt : 0.0;
        double relax   = (pass == n_passes - 1) ? 0.6 : 0.5;
        hipLaunchKernelGGL(k_resolve_collisions_pass, dim3(grd), dim3(blk), 0, 0,
            n_slots, p.x, p.y, p.z, p.vx, p.vy, p.vz, p.rad, p.mass, p.active,
            grid.cell_start, grid.cell_end, grid.sorted_idx,
            grid.nx, grid.ny, grid.x0, grid.y0, grid.inv_dx, grid.inv_dy,
            periodic_xy, Lx, Ly, shear_dy, shear_dvy,
            pass_dt, use_bridges, fixed_eps, bridges_vc, relax,
            cw.dvx, cw.dvy, cw.dvz, cw.dpx, cw.dpy, cw.dpz,
            cw.hit_count, cw.d_total_colls, diag);
        hipLaunchKernelGGL(k_apply_collision_deltas, dim3(grd), dim3(blk), 0, 0,
            n_slots, p.x, p.y, p.z, p.vx, p.vy, p.vz, p.active,
            cw.dvx, cw.dvy, cw.dvz, cw.dpx, cw.dpy, cw.dpz, cw.hit_count);
    }
}
