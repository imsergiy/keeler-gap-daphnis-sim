#pragma once

#include "sim_types.hpp"
#include "spatial_grid.hpp"
#include "collisions.hpp"
#include <vector>
#include <fstream>
#include <cmath>

// Lean 2D (x, y) Eulerian diagnostic grids (only fields consumed by analysis) + GPU 3D ray tracer
struct DiagnosticFields {
    int nx = 0, ny = 0;
    double x0 = 0.0, y0 = 0.0, dx = 1.0, dy = 1.0;
    int n_samples = 0;

    double* d_count     = nullptr;
    double* d_mass      = nullptr;
    double* d_area      = nullptr; // sum pi*R^2 -> tau_dyn
    double* d_vx        = nullptr;
    double* d_vy        = nullptr;
    double* d_vxvy      = nullptr;
    double* d_coll_flux = nullptr;
    double* d_coll_dEz  = nullptr;
    double  coll_dt_total = 0.0;

    void allocate(int gnx, int gny, double min_x, double max_x, double min_y, double max_y) {
        nx = gnx; ny = gny;
        x0 = min_x; y0 = min_y;
        dx = (max_x - min_x) / nx;
        dy = (max_y - min_y) / ny;
        size_t sz = (size_t)nx * ny * sizeof(double);
        auto alloc_z = [&](double*& ptr) {
            HIP_CHECK(hipMalloc(&ptr, sz));
            HIP_CHECK(hipMemset(ptr, 0, sz));
        };
        alloc_z(d_count); alloc_z(d_mass); alloc_z(d_area);
        alloc_z(d_vx); alloc_z(d_vy); alloc_z(d_vxvy);
        alloc_z(d_coll_flux); alloc_z(d_coll_dEz);
    }

    CollisionDiagGrid coll_grid(bool enabled) const {
        CollisionDiagGrid cg;
        cg.enabled = enabled;
        cg.nx = nx; cg.ny = ny;
        cg.x0 = x0; cg.y0 = y0;
        cg.inv_dx = 1.0 / dx; cg.inv_dy = 1.0 / dy;
        cg.coll_flux = d_coll_flux;
        cg.coll_dEz  = d_coll_dEz;
        return cg;
    }

    void free_all() {
        if (!d_count) return;
        HIP_CHECK(hipFree(d_count)); HIP_CHECK(hipFree(d_mass)); HIP_CHECK(hipFree(d_area));
        HIP_CHECK(hipFree(d_vx)); HIP_CHECK(hipFree(d_vy)); HIP_CHECK(hipFree(d_vxvy));
        HIP_CHECK(hipFree(d_coll_flux)); HIP_CHECK(hipFree(d_coll_dEz));
        d_count = nullptr;
    }
};

__global__ void k_accumulate_diag(
    int n,
    const double* __restrict__ px, const double* __restrict__ py,
    const double* __restrict__ vx, const double* __restrict__ vy,
    const float* __restrict__ rad, const float* __restrict__ mass,
    const uint8_t* __restrict__ active,
    int nx, int ny, double x0, double y0, double inv_dx, double inv_dy,
    double* count, double* d_mass, double* area,
    double* d_vx, double* d_vy, double* d_vxvy)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n || !active[i]) return;

    int bx = (int)floor((px[i] - x0) * inv_dx);
    int by = (int)floor((py[i] - y0) * inv_dy);
    if (bx < 0 || bx >= nx || by < 0 || by >= ny) return;
    int b = by * nx + bx;

    double vxi = vx[i], vyi = vy[i];
    double ri = (double)rad[i];
    atomicAdd(&count[b],  1.0);
    atomicAdd(&d_mass[b], (double)mass[i]);
    atomicAdd(&area[b],   M_PI * ri * ri);
    atomicAdd(&d_vx[b],   vxi);
    atomicAdd(&d_vy[b],   vyi);
    atomicAdd(&d_vxvy[b], vxi * vyi);
}

inline void sample_diagnostics(DiagnosticFields& df, const ParticleArrays& p, int n_slots) {
    if (n_slots <= 0) return;
    int blk = 256;
    int grd = (n_slots + blk - 1) / blk;
    hipLaunchKernelGGL(k_accumulate_diag, dim3(grd), dim3(blk), 0, 0,
        n_slots, p.x, p.y, p.vx, p.vy, p.rad, p.mass, p.active,
        df.nx, df.ny, df.x0, df.y0, 1.0 / df.dx, 1.0 / df.dy,
        df.d_count, df.d_mass, df.d_area, df.d_vx, df.d_vy, df.d_vxvy);
    df.n_samples++;
}

// ============================================================================
// 3D Particle-Level Ray-Tracer for Photometric Optical Depth, I/F & Shadows
// ============================================================================
__device__ inline bool trace_first_sphere(
    double ox, double oy, double oz,
    double dx, double dy, double dz,
    double t_max, int ignore_idx,
    const double* __restrict__ px, const double* __restrict__ py, const double* __restrict__ pz,
    const float* __restrict__ rad, const uint8_t* __restrict__ active,
    const int* __restrict__ cell_start, const int* __restrict__ cell_end,
    const int* __restrict__ sorted_idx,
    int gnx, int gny, double gx0, double gy0, double gdx, double gdy,
    double& best_t, int& best_idx, double& hit_nx, double& hit_ny, double& hit_nz)
{
    best_t = t_max;
    best_idx = -1;

    double xmin = gx0, xmax = gx0 + gnx * gdx;
    double ymin = gy0, ymax = gy0 + gny * gdy;
    double t0 = 0.0, t1 = t_max;

    auto clip_slab = [&](double o, double d, double lo, double hi) -> bool {
        if (fabs(d) < 1e-12) return (o >= lo && o <= hi);
        double inv_d = 1.0 / d;
        double a = (lo - o) * inv_d, b = (hi - o) * inv_d;
        if (a > b) { double tmp = a; a = b; b = tmp; }
        if (a > t0) t0 = a;
        if (b < t1) t1 = b;
        return t0 <= t1;
    };
    if (!clip_slab(ox, dx, xmin, xmax)) return false;
    if (!clip_slab(oy, dy, ymin, ymax)) return false;

    double sx = ox + dx * t0;
    double sy = oy + dy * t0;
    int ix = (int)floor((sx - gx0) / gdx);
    int iy = (int)floor((sy - gy0) / gdy);
    if (ix < 0) ix = 0; else if (ix >= gnx) ix = gnx - 1;
    if (iy < 0) iy = 0; else if (iy >= gny) iy = gny - 1;

    int step_x = (dx >= 0.0) ? 1 : -1;
    int step_y = (dy >= 0.0) ? 1 : -1;
    double next_bx = gx0 + (ix + (step_x > 0 ? 1 : 0)) * gdx;
    double next_by = gy0 + (iy + (step_y > 0 ? 1 : 0)) * gdy;
    double tmax_x = (fabs(dx) > 1e-12) ? ((next_bx - ox) / dx) : 1e30;
    double tmax_y = (fabs(dy) > 1e-12) ? ((next_by - oy) / dy) : 1e30;
    double tdelta_x = (fabs(dx) > 1e-12) ? fabs(gdx / dx) : 1e30;
    double tdelta_y = (fabs(dy) > 1e-12) ? fabs(gdy / dy) : 1e30;

    double t_curr = t0;
    int max_steps = gnx + gny + 16;
    for (int iter = 0; iter < max_steps && t_curr <= best_t && t_curr <= t1; ++iter) {
        for (int ox_c = -1; ox_c <= 1; ++ox_c) {
            int cx = ix + ox_c;
            if (cx < 0 || cx >= gnx) continue;
            for (int oy_c = -1; oy_c <= 1; ++oy_c) {
                int cy = iy + oy_c;
                if (cy < 0 || cy >= gny) continue;
                int cid = cy * gnx + cx;
                for (int k = cell_start[cid]; k < cell_end[cid]; ++k) {
                    int j = sorted_idx[k];
                    if (j == ignore_idx || !active[j]) continue;
                    double rx = ox - px[j], ry = oy - py[j], rz = oz - pz[j];
                    double rj = (double)rad[j];
                    double b = rx * dx + ry * dy + rz * dz;
                    double c = rx * rx + ry * ry + rz * rz - rj * rj;
                    double disc = b * b - c;
                    if (disc >= 0.0) {
                        double t_hit = -b - sqrt(disc);
                        if (t_hit > 1e-6 && t_hit < best_t) {
                            best_t = t_hit;
                            best_idx = j;
                            double inv_r = 1.0 / rj;
                            hit_nx = (rx + dx * t_hit) * inv_r;
                            hit_ny = (ry + dy * t_hit) * inv_r;
                            hit_nz = (rz + dz * t_hit) * inv_r;
                        }
                    }
                }
            }
        }
        double t_next = fmin(tmax_x, tmax_y);
        if (best_idx >= 0 && best_t <= t_next) break;
        if (tmax_x < tmax_y) {
            t_curr = tmax_x; tmax_x += tdelta_x; ix += step_x;
            if (ix < 0 || ix >= gnx) break;
        } else {
            t_curr = tmax_y; tmax_y += tdelta_y; iy += step_y;
            if (iy < 0 || iy >= gny) break;
        }
    }
    return (best_idx >= 0);
}

__device__ inline bool trace_any_shadow(
    double ox, double oy, double oz,
    double dx, double dy, double dz,
    double z_escape, int ignore_idx,
    const double* __restrict__ px, const double* __restrict__ py, const double* __restrict__ pz,
    const float* __restrict__ rad, const uint8_t* __restrict__ active,
    const int* __restrict__ cell_start, const int* __restrict__ cell_end,
    const int* __restrict__ sorted_idx,
    int gnx, int gny, double gx0, double gy0, double gdx, double gdy,
    double xd_moon, double yd_moon, double zd_moon, double r_moon)
{
    if (r_moon > 0.0) {
        double rx = ox - xd_moon, ry = oy - yd_moon, rz = oz - zd_moon;
        double b = rx * dx + ry * dy + rz * dz;
        double c = rx * rx + ry * ry + rz * rz - r_moon * r_moon;
        double disc = b * b - c;
        if (disc >= 0.0 && (-b - sqrt(disc)) > 1e-3) return true;
    }

    double t_max = (dz > 1e-12) ? ((z_escape - oz) / dz) : 1e30;
    if (t_max <= 0.0) return false;

    double xmin = gx0, xmax = gx0 + gnx * gdx;
    double ymin = gy0, ymax = gy0 + gny * gdy;
    double t0 = 0.0, t1 = t_max;
    auto clip_slab = [&](double o, double d, double lo, double hi) -> bool {
        if (fabs(d) < 1e-12) return (o >= lo && o <= hi);
        double inv_d = 1.0 / d;
        double a = (lo - o) * inv_d, b = (hi - o) * inv_d;
        if (a > b) { double tmp = a; a = b; b = tmp; }
        if (a > t0) t0 = a;
        if (b < t1) t1 = b;
        return t0 <= t1;
    };
    if (!clip_slab(ox, dx, xmin, xmax)) return false;
    if (!clip_slab(oy, dy, ymin, ymax)) return false;

    int ix = (int)floor((ox - gx0) / gdx);
    int iy = (int)floor((oy - gy0) / gdy);
    if (ix < 0) ix = 0; else if (ix >= gnx) ix = gnx - 1;
    if (iy < 0) iy = 0; else if (iy >= gny) iy = gny - 1;

    int step_x = (dx >= 0.0) ? 1 : -1;
    int step_y = (dy >= 0.0) ? 1 : -1;
    double next_bx = gx0 + (ix + (step_x > 0 ? 1 : 0)) * gdx;
    double next_by = gy0 + (iy + (step_y > 0 ? 1 : 0)) * gdy;
    double tmax_x = (fabs(dx) > 1e-12) ? ((next_bx - ox) / dx) : 1e30;
    double tmax_y = (fabs(dy) > 1e-12) ? ((next_by - oy) / dy) : 1e30;
    double tdelta_x = (fabs(dx) > 1e-12) ? fabs(gdx / dx) : 1e30;
    double tdelta_y = (fabs(dy) > 1e-12) ? fabs(gdy / dy) : 1e30;

    double t_curr = 0.0;
    int max_steps = gnx + gny + 16;
    for (int iter = 0; iter < max_steps && t_curr <= t1; ++iter) {
        int ox_lo = (iter == 0) ? -1 : 0;
        int ox_hi = (iter == 0) ?  1 : 0;
        for (int ox_c = ox_lo; ox_c <= ox_hi; ++ox_c) {
            int cx = ix + ox_c;
            if (cx < 0 || cx >= gnx) continue;
            for (int oy_c = -1; oy_c <= 1; ++oy_c) {
                int cy = iy + oy_c;
                if (cy < 0 || cy >= gny) continue;
                int cid = cy * gnx + cx;
                for (int k = cell_start[cid]; k < cell_end[cid]; ++k) {
                    int j = sorted_idx[k];
                    if (j == ignore_idx || !active[j]) continue;
                    double rx = ox - px[j], ry = oy - py[j], rz = oz - pz[j];
                    double rj = (double)rad[j];
                    double b = rx * dx + ry * dy + rz * dz;
                    double c = rx * rx + ry * ry + rz * rz - rj * rj;
                    double disc = b * b - c;
                    if (disc >= 0.0) {
                        double th = -b - sqrt(disc);
                        if (th > 1e-6 && th < t_max) return true;
                    }
                }
            }
        }
        if (tmax_x < tmax_y) {
            t_curr = tmax_x; tmax_x += tdelta_x; ix += step_x;
            if (ix < 0 || ix >= gnx) break;
        } else {
            t_curr = tmax_y; tmax_y += tdelta_y; iy += step_y;
            if (iy < 0 || iy >= gny) break;
        }
    }
    return false;
}

__global__ void k_raytrace_image(
    int img_nx, int img_ny, int spp,
    double x_lo, double x_hi, double y_lo, double y_hi, double z_top,
    double cam_dx, double cam_dy, double cam_dz,
    double sun_dx, double sun_dy, double sun_dz,
    double xd_moon, double yd_moon, double zd_moon, double r_moon,
    const double* __restrict__ px, const double* __restrict__ py, const double* __restrict__ pz,
    const float* __restrict__ rad, const uint8_t* __restrict__ active,
    const int* __restrict__ cell_start, const int* __restrict__ cell_end,
    const int* __restrict__ sorted_idx,
    int gnx, int gny, double gx0, double gy0, double gdx, double gdy,
    float* __restrict__ out_if,
    float* __restrict__ out_trans,
    float* __restrict__ out_lit)
{
    int u = blockIdx.x * blockDim.x + threadIdx.x;
    int v = blockIdx.y * blockDim.y + threadIdx.y;
    if (u >= img_nx || v >= img_ny) return;

    double px_w = (x_hi - x_lo) / img_nx;
    double py_w = (y_hi - y_lo) / img_ny;

    double sum_if = 0.0, sum_trans = 0.0, sum_lit = 0.0, sum_hits = 0.0;
    double t_plane = -z_top / cam_dz;

    // Deterministic Murmur3-finalizer jitter over subpixel grid
    int grid_s = (int)ceil(sqrt((double)spp));
    for (int s = 0; s < spp; ++s) {
        uint32_t h = (uint32_t)(u * 73856093u ^ v * 19349663u ^ s * 83492791u);
        h ^= h >> 16; h *= 0x7feb352du; h ^= h >> 15; h *= 0x846ca68bu; h ^= h >> 16;
        int sx_i = s % grid_s, sy_i = (s / grid_s) % grid_s;
        double jx = (sx_i + ((double)(h & 0xFFFFu) / 65536.0)) / grid_s;
        double jy = (sy_i + ((double)((h >> 16) & 0xFFFFu) / 65536.0)) / grid_s;

        double gx = x_lo + (u + jx) * px_w;
        double gy = y_lo + (v + jy) * py_w;
        double ox = gx - cam_dx * t_plane;
        double oy = gy - cam_dy * t_plane;
        double oz = z_top;

        double best_t = 0.0, hnx = 0.0, hny = 0.0, hnz = 0.0;
        int hit_i = -1;
        bool hit = trace_first_sphere(
            ox, oy, oz, cam_dx, cam_dy, cam_dz, 2.0 * t_plane, -1,
            px, py, pz, rad, active, cell_start, cell_end, sorted_idx,
            gnx, gny, gx0, gy0, gdx, gdy, best_t, hit_i, hnx, hny, hnz);

        if (!hit) {
            sum_trans += 1.0;
            continue;
        }
        sum_hits += 1.0;
        double hx = ox + cam_dx * best_t;
        double hy = oy + cam_dy * best_t;
        double hz = oz + cam_dz * best_t;

        double mu_i = hnx * sun_dx + hny * sun_dy + hnz * sun_dz;
        double mu_e = -(hnx * cam_dx + hny * cam_dy + hnz * cam_dz);
        if (mu_i > 0.0 && mu_e > 0.0) {
            double eps_off = 1e-3 * (double)rad[hit_i];
            bool shadowed = trace_any_shadow(
                hx + eps_off * hnx, hy + eps_off * hny, hz + eps_off * hnz,
                sun_dx, sun_dy, sun_dz, z_top, hit_i,
                px, py, pz, rad, active, cell_start, cell_end, sorted_idx,
                gnx, gny, gx0, gy0, gdx, gdy, xd_moon, yd_moon, zd_moon, r_moon);
            if (!shadowed) {
                sum_lit += 1.0;
                sum_if += mu_i / (mu_i + mu_e);
            }
        }
    }

    int idx = v * img_nx + u;
    out_if[idx]    = (float)(sum_if / spp);
    out_trans[idx] = (float)(sum_trans / spp);
    out_lit[idx]   = (sum_hits > 0.0) ? (float)(sum_lit / sum_hits) : 0.0f;
}

inline void render_raytraced_view(
    const std::string& filename,
    int img_nx, int img_ny, int spp,
    double x_lo, double x_hi, double y_lo, double y_hi, double z_top,
    double sun_elev_deg, double sun_azim_deg,
    double cam_elev_deg, double cam_azim_deg,
    double xd_moon, double yd_moon, double zd_moon, double r_moon,
    const ParticleArrays& p, const SpatialGrid2D& grid)
{
    double s_el = sun_elev_deg * M_PI / 180.0;
    double s_az = sun_azim_deg * M_PI / 180.0;
    double sun_dx = std::cos(s_el) * std::cos(s_az);
    double sun_dy = std::cos(s_el) * std::sin(s_az);
    double sun_dz = std::sin(s_el);

    double c_el = cam_elev_deg * M_PI / 180.0;
    double c_az = cam_azim_deg * M_PI / 180.0;
    double cam_dx = -std::cos(c_el) * std::cos(c_az);
    double cam_dy = -std::cos(c_el) * std::sin(c_az);
    double cam_dz = -std::sin(c_el);

    size_t npix = (size_t)img_nx * img_ny;
    float *d_if, *d_tr, *d_lit;
    HIP_CHECK(hipMalloc(&d_if,  npix * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_tr,  npix * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_lit, npix * sizeof(float)));

    dim3 blk(16, 16);
    dim3 grd((img_nx + 15) / 16, (img_ny + 15) / 16);
    hipLaunchKernelGGL(k_raytrace_image, grd, blk, 0, 0,
        img_nx, img_ny, spp, x_lo, x_hi, y_lo, y_hi, z_top,
        cam_dx, cam_dy, cam_dz, sun_dx, sun_dy, sun_dz,
        xd_moon, yd_moon, zd_moon, r_moon,
        p.x, p.y, p.z, p.rad, p.active,
        grid.cell_start, grid.cell_end, grid.sorted_idx,
        grid.nx, grid.ny, grid.x0, grid.y0, grid.dx, grid.dy,
        d_if, d_tr, d_lit);
    HIP_CHECK(hipDeviceSynchronize());

    std::vector<float> h_buf(npix * 3);
    HIP_CHECK(hipMemcpy(h_buf.data() + 0 * npix, d_if,  npix * sizeof(float), hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(h_buf.data() + 1 * npix, d_tr,  npix * sizeof(float), hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(h_buf.data() + 2 * npix, d_lit, npix * sizeof(float), hipMemcpyDeviceToHost));

    std::ofstream out(filename, std::ios::binary);
    int32_t hdr[2] = {img_nx, img_ny};
    double bounds[4] = {x_lo, x_hi, y_lo, y_hi};
    out.write((const char*)hdr, sizeof(hdr));
    out.write((const char*)bounds, sizeof(bounds));
    out.write((const char*)h_buf.data(), h_buf.size() * sizeof(float));

    HIP_CHECK(hipFree(d_if));
    HIP_CHECK(hipFree(d_tr));
    HIP_CHECK(hipFree(d_lit));
}

inline void save_diagnostic_fields(const std::string& filename, const DiagnosticFields& df) {
    size_t n = (size_t)df.nx * df.ny;
    const double* ptrs[] = {
        df.d_count, df.d_mass, df.d_area,
        df.d_vx, df.d_vy, df.d_vxvy,
        df.d_coll_flux, df.d_coll_dEz
    };
    const int n_fields = (int)(sizeof(ptrs) / sizeof(ptrs[0]));
    std::vector<double> tmp(n);
    std::ofstream out(filename, std::ios::binary);
    int32_t hdr[4] = {df.nx, df.ny, n_fields, df.n_samples};
    double meta[5] = {df.x0, df.x0 + df.nx * df.dx, df.y0, df.y0 + df.ny * df.dy, df.coll_dt_total};
    out.write((const char*)hdr, sizeof(hdr));
    out.write((const char*)meta, sizeof(meta));
    for (int f = 0; f < n_fields; ++f) {
        HIP_CHECK(hipMemcpy(tmp.data(), ptrs[f], n * sizeof(double), hipMemcpyDeviceToHost));
        out.write((const char*)tmp.data(), n * sizeof(double));
    }
}
