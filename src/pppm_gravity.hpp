#pragma once

#include "sim_types.hpp"
#include "spatial_grid.hpp"
#include <vector>

__global__ void k_build_open_green(
    int px, int py, int pz, double hx, double hy, double hz, double sigma,
    float* __restrict__ green_real)
{
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)px * py * pz;
    if (idx >= total) return;
    int iz = (int)(idx % pz);
    size_t t = idx / pz;
    int iy = (int)(t % py);
    int ix = (int)(t / py);
    int dx_i = (ix <= px / 2) ? ix : (ix - px);
    int dy_i = (iy <= py / 2) ? iy : (iy - py);
    int dz_i = (iz <= pz / 2) ? iz : (iz - pz);
    double dx = dx_i * hx, dy = dy_i * hy, dz = dz_i * hz;
    double r = sqrt(dx * dx + dy * dy + dz * dz);
    double val = (r > 1e-12)
        ? (-G_CONST * erf(r / (1.4142135623730951 * sigma)) / r)
        : (-G_CONST * sqrt(2.0 / M_PI) / sigma);
    green_real[idx] = (float)(val / (double)total);
}

__global__ void k_deconvolve_cic(int px, int py, int pz, hipfftComplex* __restrict__ gk) {
    int nkz = pz / 2 + 1;
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)px * py * nkz;
    if (idx >= total) return;
    int iz = (int)(idx % nkz);
    size_t t = idx / nkz;
    int iy = (int)(t % py);
    int ix = (int)(t / py);
    int kx_i = (ix <= px / 2) ? ix : (ix - px);
    int ky_i = (iy <= py / 2) ? iy : (iy - py);
    auto sinc2 = [](double u) -> double {
        if (fabs(u) < 1e-8) return 1.0;
        double s = sin(u) / u;
        return s * s;
    };
    double w2 = sinc2(M_PI * kx_i / px) * sinc2(M_PI * ky_i / py) * sinc2(M_PI * iz / pz);
    w2 = w2 * w2;
    float deconv = (float)(w2 / (w2 * w2 + 1e-3));
    gk[idx].x *= deconv;
    gk[idx].y *= deconv;
}

// Exact 3D open-boundary PPPM self-gravity solver:
//   a_total = a_LR(rho_active - rho_slab_active) + a_LR(rho_slab_full) + a_SR(rho_active)
// where G(r) = G_LR(r) + G_SR(r) = erf(r/(sqrt(2)*sigma))/r + erfc(r/(sqrt(2)*sigma))/r.
struct PPPMGravity {
    // Active grid dimensions (zero-padded by 2x in each dim for open-boundary convolution)
    int nx = 0, ny = 0, nz = 0;
    int px = 0, py = 0, pz = 0; // padded FFT dims = 2*nx, 2*ny, 2*nz
    double x0 = 0.0, y0 = 0.0, z0 = 0.0;
    double hx = 1.0, hy = 1.0, hz = 1.0;
    double sigma = 1.0;
    double r_cut = 1.0;
    bool periodic_xy = false;

    hipfftHandle plan_fwd = 0;
    hipfftHandle plan_inv = 0;

    float*         d_grid     = nullptr; // size px * py * pz (density in, potential out)
    float*         d_slab_ref = nullptr; // size nx * ny * nz (unperturbed active slab mass)
    hipfftComplex* d_grid_k   = nullptr; // size px * py * (pz/2 + 1)
    hipfftComplex* d_green_k  = nullptr; // precomputed FFT of G_LR(r)
    float4*        d_pos_m    = nullptr; // packed (x-x0, y-y0, z, mass) for coalesced SR gravity reads
    int            pos_m_cap  = 0;

    // Precomputed 2D lookup table (x, z) for analytic semi-infinite slab LR force
    bool   use_slab_bg = false;
    int    slab_nx = 128, slab_nz = 64;
    double slab_xmin = 0.0, slab_xmax = 0.0, slab_zmax = 0.0;
    float* d_slab_ax = nullptr;
    float* d_slab_az = nullptr;

    void init(
        int active_nx, int active_ny, int active_nz,
        double min_x, double min_y, double min_z,
        double cell_hx, double cell_hy, double cell_hz,
        double split_sigma, double sr_rcut,
        bool is_periodic_xy,
        double bg_sigma_mass, double bg_ring_xmin, double bg_ring_xmax,
        double bg_ring_ymin = -1e30, double bg_ring_ymax = 1e30)
    {
        nx = active_nx; ny = active_ny; nz = active_nz;
        hx = cell_hx;   hy = cell_hy;   hz = cell_hz;
        x0 = min_x;     y0 = min_y;     z0 = min_z;
        sigma = split_sigma;
        r_cut = sr_rcut;
        periodic_xy = is_periodic_xy;

        // Open boundary uses 2x zero-padding in non-periodic dimensions; periodic uses 1x in x,y and 2x in z
        px = periodic_xy ? nx : (2 * nx);
        py = periodic_xy ? ny : (2 * ny);
        pz = 2 * nz;

        size_t n_real = (size_t)px * py * pz;
        size_t n_cplx = (size_t)px * py * (pz / 2 + 1);
        size_t n_act  = (size_t)nx * ny * nz;

        HIP_CHECK(hipMalloc(&d_grid,    n_real * sizeof(float)));
        HIP_CHECK(hipMalloc(&d_grid_k,  n_cplx * sizeof(hipfftComplex)));
        HIP_CHECK(hipMalloc(&d_green_k, n_cplx * sizeof(hipfftComplex)));

        HIPFFT_CHECK(hipfftPlan3d(&plan_fwd, px, py, pz, HIPFFT_R2C));
        HIPFFT_CHECK(hipfftPlan3d(&plan_inv, px, py, pz, HIPFFT_C2R));

        // Build exact long-range Green's function + Hockney-Eastwood CIC deconvolution directly on GPU (~2 ms)
        int blk = 256;
        hipLaunchKernelGGL(k_build_open_green, dim3((unsigned)((n_real + blk - 1) / blk)), dim3(blk), 0, 0,
            px, py, pz, hx, hy, hz, sigma, d_grid);
        HIPFFT_CHECK(hipfftExecR2C(plan_fwd, d_grid, d_green_k));
        hipLaunchKernelGGL(k_deconvolve_cic, dim3((unsigned)((n_cplx + blk - 1) / blk)), dim3(blk), 0, 0,
            px, py, pz, d_green_k);
        HIP_CHECK(hipDeviceSynchronize());

        // For open-boundary streaming runs, subtract active unperturbed slab from FFT and add exact infinite-slab LR table
        use_slab_bg = (!periodic_xy && bg_sigma_mass > 0.0);
        if (use_slab_bg) {
            HIP_CHECK(hipMalloc(&d_slab_ref, n_act * sizeof(float)));
            std::vector<float> h_ref(n_act, 0.0f);
            // Deposit uniform sheet mass (bg_sigma_mass * hx * hy) on z=0 into active CIC cells for x in [bg_ring_xmin, bg_ring_xmax]
            double fz = (0.0 - z0) / hz;
            int iz0 = (int)std::floor(fz);
            double wz1 = fz - iz0;
            double wz0 = 1.0 - wz1;
            for (int ix = 0; ix < nx; ++ix) {
                double xc = x0 + ix * hx;
                double lo = std::max(xc - 0.5 * hx, bg_ring_xmin);
                double hi = std::min(xc + 0.5 * hx, bg_ring_xmax);
                double frac_x = std::max(0.0, (hi - lo) / hx);
                if (frac_x <= 0.0) continue;
                for (int iy = 0; iy < ny; ++iy) {
                    double yc = y0 + iy * hy;
                    double ylo = std::max(yc - 0.5 * hy, bg_ring_ymin);
                    double yhi = std::min(yc + 0.5 * hy, bg_ring_ymax);
                    double frac_y = std::max(0.0, (yhi - ylo) / hy);
                    if (frac_y <= 0.0) continue;
                    double cell_mass = bg_sigma_mass * hx * hy * frac_x * frac_y;
                    if (iz0 >= 0 && iz0 < nz)
                        h_ref[((size_t)ix * ny + iy) * nz + iz0] += (float)(cell_mass * wz0);
                    if (iz0 + 1 >= 0 && iz0 + 1 < nz)
                        h_ref[((size_t)ix * ny + iy) * nz + (iz0 + 1)] += (float)(cell_mass * wz1);
                }
            }
            HIP_CHECK(hipMemcpy(d_slab_ref, h_ref.data(), n_act * sizeof(float), hipMemcpyHostToDevice));

            // Precompute 2D lookup table of exact LR gravity from semi-infinite uniform sheet x' in [-L_ext, bg_ring_xmax], y' in (-inf, inf), z'=0
            // Integrate analytically/numerically: int_{-inf}^{inf} dy' F_LR(sqrt(u^2+y'^2+z^2))/sqrt(...)
            slab_xmin = x0;
            slab_xmax = x0 + nx * hx;
            slab_zmax = std::max(std::abs(z0), std::abs(z0 + nz * hz)) * 1.5;

            std::vector<float> h_sax(slab_nx * slab_nz, 0.0f);
            std::vector<float> h_saz(slab_nx * slab_nz, 0.0f);

            // Use 1D quadrature over u = x - x' where F_LR(r)/r integrated over y' is:
            // I(rho) = int_{-inf}^{inf} [erf(sqrt(rho^2+y^2)/(sqrt(2)*s))/(rho^2+y^2)^(3/2)
            //          - sqrt(2/pi)/(s*(rho^2+y^2)) * exp(-(rho^2+y^2)/(2*s^2))] dy
            // Note: exact limit as rho -> inf is 2 / rho^2 (infinite wire), and finite at rho -> 0!
            double inv_s2 = 1.0 / (std::sqrt(2.0) * sigma);
            auto wire_kernel = [&](double rho2) -> double {
                double rho = std::sqrt(rho2);
                if (rho > 8.0 * sigma) return 2.0 / rho2;
                // Adaptive substitution y = sqrt(rho2 + s^2) * sinh(t)
                double sum = 0.0;
                int nt = 80;
                double tmax = 5.5;
                double dt = tmax / nt;
                double scale_y = std::sqrt(rho2 + sigma * sigma);
                double c_exp = std::sqrt(2.0 / M_PI) / sigma;
                for (int k = 0; k < nt; ++k) {
                    double t = (k + 0.5) * dt;
                    double y = scale_y * std::sinh(t);
                    double dy_dt = scale_y * std::cosh(t);
                    double r2 = rho2 + y * y;
                    double r = std::sqrt(r2);
                    double term = (r > 1e-12)
                        ? (std::erf(r * inv_s2) / (r2 * r) - c_exp * std::exp(-0.5 * r2 / (sigma * sigma)) / r2)
                        : (std::sqrt(2.0 / M_PI) / (3.0 * sigma * sigma * sigma));
                    sum += 2.0 * term * dy_dt * dt;
                }
                return sum;
            };

            // Precompute wire_kernel on a fine 1D radial grid in rho for speed
            const int n_rho = 2000;
            const double rho_max = 10.0 * sigma;
            std::vector<double> wk_tab(n_rho + 1);
            for (int k = 0; k <= n_rho; ++k) {
                double r = rho_max * k / n_rho;
                wk_tab[k] = wire_kernel(r * r);
            }
            auto eval_wk = [&](double rho2) -> double {
                double r = std::sqrt(rho2);
                if (r >= rho_max) return 2.0 / rho2;
                double pos = r / rho_max * n_rho;
                int idx = (int)pos;
                if (idx >= n_rho) return wk_tab[n_rho];
                double f = pos - idx;
                return wk_tab[idx] * (1.0 - f) + wk_tab[idx + 1] * f;
            };

            // Sheet spans x' in [bg_ring_xmax - L_ext, bg_ring_xmax], with L_ext = 20 * (bg_ring_xmax - bg_ring_xmin)
            // Subtract mean interior radial force at x_ref = bg_ring_xmin so background circular frequency stays matched to Omega
            double ring_w = bg_ring_xmax - bg_ring_xmin;
            double L_ext  = 20.0 * ring_w;
            auto compute_slab_force = [&](double x, double z, double& ax_out, double& az_out) {
                // Split x' integration finely near x' = x and logarithmically far away
                double xp_lo = bg_ring_xmax - L_ext;
                double xp_hi = bg_ring_xmax;
                double ax_s = 0.0, az_s = 0.0;
                // Subdivide u = x - x' using sinh stretching around u = 0
                auto integrate_seg = [&](double a, double b, int npts) {
                    if (b <= a) return;
                    double ds = (b - a) / npts;
                    for (int k = 0; k < npts; ++k) {
                        double xp = a + (k + 0.5) * ds;
                        double u = x - xp;
                        double wk = eval_wk(u * u + z * z);
                        ax_s += u * wk * ds;
                        az_s += z * wk * ds;
                    }
                };
                double near_w = 8.0 * sigma;
                double s1 = std::max(xp_lo, std::min(xp_hi, x - near_w));
                double s2 = std::max(xp_lo, std::min(xp_hi, x + near_w));
                // Far left (log-spaced)
                if (s1 > xp_lo) {
                    int nl = 120;
                    double t0 = std::log(std::max(1.0, x - s1));
                    double t1 = std::log(std::max(2.0, x - xp_lo));
                    double dt_l = (t1 - t0) / nl;
                    for (int k = 0; k < nl; ++k) {
                        double u = std::exp(t0 + (k + 0.5) * dt_l);
                        double du = u * dt_l;
                        double wk = eval_wk(u * u + z * z);
                        ax_s += u * wk * du;
                        az_s += z * wk * du;
                    }
                }
                integrate_seg(s1, s2, 160);
                // Far right
                if (xp_hi > s2) {
                    int nr = 80;
                    double t0 = std::log(std::max(1.0, s2 - x));
                    double t1 = std::log(std::max(2.0, xp_hi - x));
                    double dt_r = (t1 - t0) / nr;
                    for (int k = 0; k < nr; ++k) {
                        double neg_u = std::exp(t0 + (k + 0.5) * dt_r);
                        double du = neg_u * dt_r;
                        double wk = eval_wk(neg_u * neg_u + z * z);
                        ax_s -= neg_u * wk * du;
                        az_s += z * wk * du;
                    }
                }
                ax_out = -G_CONST * bg_sigma_mass * ax_s;
                az_out = -G_CONST * bg_sigma_mass * az_s;
            };

            double ax_ref = 0.0, az_ref = 0.0;
            compute_slab_force(bg_ring_xmin + 0.25 * ring_w, 0.0, ax_ref, az_ref);

            for (int ix = 0; ix < slab_nx; ++ix) {
                double x = slab_xmin + (slab_xmax - slab_xmin) * ix / (slab_nx - 1);
                for (int iz = 0; iz < slab_nz; ++iz) {
                    double z = slab_zmax * iz / (slab_nz - 1); // nonnegative; az is odd in z, ax is even in z
                    double ax_v, az_v;
                    compute_slab_force(x, z, ax_v, az_v);
                    h_sax[ix * slab_nz + iz] = (float)(ax_v - ax_ref);
                    h_saz[ix * slab_nz + iz] = (float)(az_v);
                }
            }
            HIP_CHECK(hipMalloc(&d_slab_ax, slab_nx * slab_nz * sizeof(float)));
            HIP_CHECK(hipMalloc(&d_slab_az, slab_nx * slab_nz * sizeof(float)));
            HIP_CHECK(hipMemcpy(d_slab_ax, h_sax.data(), slab_nx * slab_nz * sizeof(float), hipMemcpyHostToDevice));
            HIP_CHECK(hipMemcpy(d_slab_az, h_saz.data(), slab_nx * slab_nz * sizeof(float), hipMemcpyHostToDevice));
        }
    }

    void free_all() {
        if (!d_grid) return;
        HIPFFT_CHECK(hipfftDestroy(plan_fwd));
        HIPFFT_CHECK(hipfftDestroy(plan_inv));
        HIP_CHECK(hipFree(d_grid));
        HIP_CHECK(hipFree(d_grid_k));
        HIP_CHECK(hipFree(d_green_k));
        if (d_slab_ref) HIP_CHECK(hipFree(d_slab_ref));
        if (d_slab_ax)  HIP_CHECK(hipFree(d_slab_ax));
        if (d_slab_az)  HIP_CHECK(hipFree(d_slab_az));
        if (d_pos_m)    HIP_CHECK(hipFree(d_pos_m));
        d_grid = nullptr;
        d_slab_ref = d_slab_ax = d_slab_az = nullptr;
        d_pos_m = nullptr; pos_m_cap = 0;
    }
};

__global__ void k_cic_deposit(
    int n, const double* __restrict__ px, const double* __restrict__ py, const double* __restrict__ pz,
    const float* __restrict__ mass, const uint8_t* __restrict__ active,
    double x0, double y0, double z0, double inv_hx, double inv_hy, double inv_hz,
    int nx, int ny, int nz, int py_pad, int pz_pad, bool periodic_xy,
    float* __restrict__ grid)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n || !active[i]) return;

    double fx = (px[i] - x0) * inv_hx;
    double fy = (py[i] - y0) * inv_hy;
    double fz = (pz[i] - z0) * inv_hz;

    int ix = (int)floor(fx);
    int iy = (int)floor(fy);
    int iz = (int)floor(fz);
    float wx1 = (float)(fx - ix), wx0 = 1.0f - wx1;
    float wy1 = (float)(fy - iy), wy0 = 1.0f - wy1;
    float wz1 = (float)(fz - iz), wz0 = 1.0f - wz1;
    float m = mass[i];

    // Clamp particles outside z grid onto boundary layer so no mass is lost
    if (iz < 0) { iz = 0; wz0 = 1.0f; wz1 = 0.0f; }
    else if (iz >= nz - 1) { iz = nz - 2; wz0 = 0.0f; wz1 = 1.0f; }

    if (!periodic_xy) {
        if (ix < 0 || ix >= nx - 1 || iy < 0 || iy >= ny - 1) return;
    }

    for (int dx = 0; dx <= 1; ++dx) {
        int gx = ix + dx;
        if (periodic_xy) gx = ((gx % nx) + nx) % nx;
        float wx = dx ? wx1 : wx0;
        for (int dy = 0; dy <= 1; ++dy) {
            int gy = iy + dy;
            if (periodic_xy) gy = ((gy % ny) + ny) % ny;
            float wxy = m * wx * (dy ? wy1 : wy0);
            size_t base = ((size_t)gx * py_pad + gy) * pz_pad;
            atomicAdd(&grid[base + iz],     wxy * wz0);
            atomicAdd(&grid[base + iz + 1], wxy * wz1);
        }
    }
}

__global__ void k_subtract_slab_ref(
    int nx, int ny, int nz, int py_pad, int pz_pad,
    const float* __restrict__ slab_ref, float* __restrict__ grid)
{
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)nx * ny * nz;
    if (idx >= total) return;
    int iz = (int)(idx % nz);
    size_t t = idx / nz;
    int iy = (int)(t % ny);
    int ix = (int)(t / ny);
    grid[((size_t)ix * py_pad + iy) * pz_pad + iz] -= slab_ref[idx];
}

__global__ void k_complex_mul(size_t n_cplx, hipfftComplex* __restrict__ a, const hipfftComplex* __restrict__ b) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_cplx) return;
    hipfftComplex va = a[i];
    hipfftComplex vb = b[i];
    hipfftComplex res;
    res.x = va.x * vb.x - va.y * vb.y;
    res.y = va.x * vb.y + va.y * vb.x;
    a[i] = res;
}

__device__ inline float pot_at(
    const float* __restrict__ phi, int ix, int iy, int iz,
    int nx, int ny, int nz, int px_pad, int py_pad, int pz_pad, bool periodic_xy)
{
    if (periodic_xy) {
        ix = ((ix % nx) + nx) % nx;
        iy = ((iy % ny) + ny) % ny;
    } else {
        // Wrap through padded FFT array so cx-1, cx-2 near 0 read exact open-boundary negative-offset potential
        ix = ((ix % px_pad) + px_pad) % px_pad;
        iy = ((iy % py_pad) + py_pad) % py_pad;
    }
    iz = ((iz % pz_pad) + pz_pad) % pz_pad;
    return phi[((size_t)ix * py_pad + iy) * pz_pad + iz];
}

__global__ void k_cic_interp_accel(
    int n, const double* __restrict__ px, const double* __restrict__ py, const double* __restrict__ pz,
    const uint8_t* __restrict__ active,
    const float* __restrict__ phi,
    double x0, double y0, double z0, double inv_hx, double inv_hy, double inv_hz,
    int nx, int ny, int nz, int px_pad, int py_pad, int pz_pad, bool periodic_xy,
    bool use_slab_bg, const float* __restrict__ slab_ax, const float* __restrict__ slab_az,
    int slab_nx, int slab_nz, double slab_xmin, double slab_xmax, double slab_zmax,
    double* __restrict__ ax, double* __restrict__ ay, double* __restrict__ az)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n || !active[i]) return;

    double xi = px[i], yi = py[i], zi = pz[i];
    double fx = (xi - x0) * inv_hx;
    double fy = (yi - y0) * inv_hy;
    double fz = (zi - z0) * inv_hz;

    int ix = (int)floor(fx);
    int iy = (int)floor(fy);
    int iz = (int)floor(fz);
    double wx1 = fx - ix, wx0 = 1.0 - wx1;
    double wy1 = fy - iy, wy0 = 1.0 - wy1;
    double wz1 = fz - iz, wz0 = 1.0 - wz1;

    if (iz < 0) { iz = 0; wz0 = 1.0; wz1 = 0.0; }
    else if (iz >= nz - 1) { iz = nz - 2; wz0 = 0.0; wz1 = 1.0; }

    double gx_acc = 0.0, gy_acc = 0.0, gz_acc = 0.0;
    bool in_xy = periodic_xy || (ix >= 0 && ix < nx - 1 && iy >= 0 && iy < ny - 1);

    if (in_xy) {
        // 4th-order central difference reduces crossover force error from ~5% to <0.5%
        double ihx12 = -inv_hx / 12.0;
        double ihy12 = -inv_hy / 12.0;
        double ihz12 = -inv_hz / 12.0;
        for (int dx = 0; dx <= 1; ++dx) {
            int cx = ix + dx;
            double wx = dx ? wx1 : wx0;
            for (int dy = 0; dy <= 1; ++dy) {
                int cy = iy + dy;
                double wxy = wx * (dy ? wy1 : wy0);
                for (int dz = 0; dz <= 1; ++dz) {
                    int cz = iz + dz;
                    double w = wxy * (dz ? wz1 : wz0);
                    double fx_n = (pot_at(phi, cx - 2, cy, cz, nx, ny, nz, px_pad, py_pad, pz_pad, periodic_xy)
                           - 8.0 * pot_at(phi, cx - 1, cy, cz, nx, ny, nz, px_pad, py_pad, pz_pad, periodic_xy)
                           + 8.0 * pot_at(phi, cx + 1, cy, cz, nx, ny, nz, px_pad, py_pad, pz_pad, periodic_xy)
                                 - pot_at(phi, cx + 2, cy, cz, nx, ny, nz, px_pad, py_pad, pz_pad, periodic_xy)) * ihx12;
                    double fy_n = (pot_at(phi, cx, cy - 2, cz, nx, ny, nz, px_pad, py_pad, pz_pad, periodic_xy)
                           - 8.0 * pot_at(phi, cx, cy - 1, cz, nx, ny, nz, px_pad, py_pad, pz_pad, periodic_xy)
                           + 8.0 * pot_at(phi, cx, cy + 1, cz, nx, ny, nz, px_pad, py_pad, pz_pad, periodic_xy)
                                 - pot_at(phi, cx, cy + 2, cz, nx, ny, nz, px_pad, py_pad, pz_pad, periodic_xy)) * ihy12;
                    double fz_n = (pot_at(phi, cx, cy, cz - 2, nx, ny, nz, px_pad, py_pad, pz_pad, periodic_xy)
                           - 8.0 * pot_at(phi, cx, cy, cz - 1, nx, ny, nz, px_pad, py_pad, pz_pad, periodic_xy)
                           + 8.0 * pot_at(phi, cx, cy, cz + 1, nx, ny, nz, px_pad, py_pad, pz_pad, periodic_xy)
                                 - pot_at(phi, cx, cy, cz + 2, nx, ny, nz, px_pad, py_pad, pz_pad, periodic_xy)) * ihz12;
                    gx_acc += w * fx_n;
                    gy_acc += w * fy_n;
                    gz_acc += w * fz_n;
                }
            }
        }
    }

    if (use_slab_bg) {
        double sx = (xi - slab_xmin) / (slab_xmax - slab_xmin) * (slab_nx - 1);
        if (sx < 0.0) sx = 0.0; else if (sx > slab_nx - 1.0001) sx = slab_nx - 1.0001;
        double sz_abs = fabs(zi);
        double sz = sz_abs / slab_zmax * (slab_nz - 1);
        if (sz > slab_nz - 1.0001) sz = slab_nz - 1.0001;
        int ixs = (int)sx, izs = (int)sz;
        double tx = sx - ixs, tz = sz - izs;
        auto bilerp = [&](const float* tab) -> double {
            double v00 = tab[ixs * slab_nz + izs];
            double v10 = tab[(ixs + 1) * slab_nz + izs];
            double v01 = tab[ixs * slab_nz + (izs + 1)];
            double v11 = tab[(ixs + 1) * slab_nz + (izs + 1)];
            return (1.0 - tx) * ((1.0 - tz) * v00 + tz * v01) + tx * ((1.0 - tz) * v10 + tz * v11);
        };
        gx_acc += bilerp(slab_ax);
        double az_s = bilerp(slab_az);
        gz_acc += (zi >= 0.0) ? az_s : -az_s;
    }

    ax[i] += gx_acc;
    ay[i] += gy_acc;
    az[i] += gz_acc;
}

// Pack particle (x-x0, y-y0, z, mass) in cell-sorted order so k_pp_short_range streams contiguous float4s
__global__ void k_pack_sorted_pos_m(
    int n_alive, const int* __restrict__ sorted_idx,
    const double* __restrict__ px, const double* __restrict__ py, const double* __restrict__ pz,
    const float* __restrict__ mass,
    double gx0, double gy0,
    float4* __restrict__ out_pm)
{
    int s = blockIdx.x * blockDim.x + threadIdx.x;
    if (s >= n_alive) return;
    int idx = sorted_idx[s];
    out_pm[s] = make_float4((float)(px[idx] - gx0), (float)(py[idx] - gy0), (float)pz[idx], mass[idx]);
}

// Short-range exact pairwise PP correction streaming contiguous sorted float4 buffers
__global__ void k_pp_short_range_sorted(
    int n_alive,
    const int* __restrict__ sorted_idx,
    const float4* __restrict__ sorted_pm,
    const int* __restrict__ cell_start, const int* __restrict__ cell_end,
    int gnx, int gny, float g_inv_dx, float g_inv_dy,
    int span_x, int span_y,
    bool periodic_xy, float Lx, float Ly, float shear_dy,
    float sigma, float r_cut, float r_soft_min,
    double* __restrict__ ax, double* __restrict__ ay, double* __restrict__ az)
{
    int s = blockIdx.x * blockDim.x + threadIdx.x;
    if (s >= n_alive) return;

    float4 pmi = sorted_pm[s];
    float xi = pmi.x, yi = pmi.y, zi = pmi.z;
    int orig_i = sorted_idx[s];
    float r_min2 = r_soft_min * r_soft_min;

    int ix0 = (int)floorf(xi * g_inv_dx);
    int iy0 = (int)floorf(yi * g_inv_dy);
    if (ix0 < 0) ix0 = 0; else if (ix0 >= gnx) ix0 = gnx - 1;
    if (iy0 < 0) iy0 = 0; else if (iy0 >= gny) iy0 = gny - 1;

    float r_cut2 = r_cut * r_cut;
    float inv_s  = 1.0f / sigma;
    float inv_s2 = 0.70710678f * inv_s;
    float c_exp  = 0.7978845608f; // sqrt(2/pi)
    float g_const = (float)G_CONST;
    float g_dx = 1.0f / g_inv_dx;
    float g_dy = 1.0f / g_inv_dy;
    float ax_loc = 0.0f, ay_loc = 0.0f, az_loc = 0.0f;

    for (int ox = -span_x; ox <= span_x; ++ox) {
        float min_dx = (abs(ox) > 1) ? ((abs(ox) - 1) * g_dx) : 0.0f;
        if (min_dx * min_dx >= r_cut2) continue;
        int nx_c = ix0 + ox;
        int x_wrap = 0;
        if (nx_c < 0) {
            if (!periodic_xy) continue;
            nx_c += gnx;
            x_wrap = -1;
        } else if (nx_c >= gnx) {
            if (!periodic_xy) continue;
            nx_c -= gnx;
            x_wrap = +1;
        }

        int iy_center = iy0;
        int oy_lo = -span_y, oy_hi = span_y;
        if (x_wrap != 0) {
            float y_search = yi + (float)x_wrap * shear_dy;
            y_search = y_search - Ly * floorf(y_search / Ly);
            iy_center = (int)floorf(y_search * g_inv_dy);
            oy_hi = span_y + 1;
        }

        for (int oy = oy_lo; oy <= oy_hi; ++oy) {
            if (x_wrap == 0) {
                float min_dy = (abs(oy) > 1) ? ((abs(oy) - 1) * g_dy) : 0.0f;
                if (min_dx * min_dx + min_dy * min_dy >= r_cut2) continue;
            }
            int ny_c = iy_center + oy;
            if (ny_c < 0 || ny_c >= gny) {
                if (!periodic_xy) continue;
                ny_c = ((ny_c % gny) + gny) % gny;
            }
            int cid = ny_c * gnx + nx_c;
            int st = cell_start[cid];
            int en = cell_end[cid];

            for (int k = st; k < en; ++k) {
                if (k == s) continue;
                float4 pmj = sorted_pm[k];
                float dx = xi - (pmj.x + (float)x_wrap * Lx);
                float dy = yi - (pmj.y - (float)x_wrap * shear_dy);
                if (periodic_xy) {
                    if (dy >  0.5f * Ly) dy -= Ly;
                    if (dy < -0.5f * Ly) dy += Ly;
                }
                float dz = zi - pmj.z;
                float r2 = dx * dx + dy * dy + dz * dz;
                if (r2 >= r_cut2) continue;

                float r2_eff = fmaxf(r2, r_min2);
                float inv_r = rsqrtf(r2_eff);
                float r = r2_eff * inv_r;
                float u = r * inv_s;
                // Fast accurate erfc(u/sqrt(2)) + sqrt(2/pi)*u*exp(-u^2/2)
                float sr = erfcf(r * inv_s2) + c_exp * u * expf(-0.5f * u * u);
                float coeff = -g_const * pmj.w * sr * inv_r * inv_r * inv_r;

                ax_loc += coeff * dx;
                ay_loc += coeff * dy;
                az_loc += coeff * dz;
            }
        }
    }

    ax[orig_i] += (double)ax_loc;
    ay[orig_i] += (double)ay_loc;
    az[orig_i] += (double)az_loc;
}

// Short-range PP dispatch shared by open-boundary PPPM and sheared-periodic box
inline void compute_sr_sorted(
    PPPMGravity& pm, ParticleArrays& p, int n_alive,
    const SpatialGrid2D& grid, double Lx, double Ly, double shear_dy, double r_soft_min)
{
    if (n_alive <= 0) return;
    if (n_alive > pm.pos_m_cap) {
        if (pm.d_pos_m) HIP_CHECK(hipFree(pm.d_pos_m));
        pm.pos_m_cap = (int)(n_alive * 1.15) + 4096;
        HIP_CHECK(hipMalloc(&pm.d_pos_m, pm.pos_m_cap * sizeof(float4)));
    }
    int blk = 256;
    int grd = (n_alive + blk - 1) / blk;
    hipLaunchKernelGGL(k_pack_sorted_pos_m, dim3(grd), dim3(blk), 0, 0,
        n_alive, grid.sorted_idx, p.x, p.y, p.z, p.mass, grid.x0, grid.y0, pm.d_pos_m);

    int span_x = (int)std::ceil(pm.r_cut / grid.dx);
    int span_y = (int)std::ceil(pm.r_cut / grid.dy);
    if (pm.periodic_xy) {
        span_x = std::min(grid.nx / 2 - 1, span_x);
        span_y = std::min(grid.ny / 2 - 1, span_y);
    }
    hipLaunchKernelGGL(k_pp_short_range_sorted, dim3(grd), dim3(blk), 0, 0,
        n_alive, grid.sorted_idx, pm.d_pos_m,
        grid.cell_start, grid.cell_end,
        grid.nx, grid.ny, (float)grid.inv_dx, (float)grid.inv_dy,
        span_x, span_y, pm.periodic_xy, (float)Lx, (float)Ly, (float)shear_dy,
        (float)pm.sigma, (float)pm.r_cut, (float)r_soft_min,
        p.ax, p.ay, p.az);
}

inline void compute_pppm_gravity(
    PPPMGravity& pm, ParticleArrays& p, int n_slots,
    const SpatialGrid2D& grid,
    double Lx, double Ly, double shear_dy, double r_soft_min = 1.6)
{
    if (n_slots <= 0) return;
    int blk = 256;
    int grd_p = (n_slots + blk - 1) / blk;

    // 1. Long-range PM via 3D FFT
    size_t n_real = (size_t)pm.px * pm.py * pm.pz;
    size_t n_cplx = (size_t)pm.px * pm.py * (pm.pz / 2 + 1);
    HIP_CHECK(hipMemset(pm.d_grid, 0, n_real * sizeof(float)));

    hipLaunchKernelGGL(k_cic_deposit, dim3(grd_p), dim3(blk), 0, 0,
        n_slots, p.x, p.y, p.z, p.mass, p.active,
        pm.x0, pm.y0, pm.z0, 1.0 / pm.hx, 1.0 / pm.hy, 1.0 / pm.hz,
        pm.nx, pm.ny, pm.nz, pm.py, pm.pz, pm.periodic_xy, pm.d_grid);

    if (pm.use_slab_bg) {
        size_t n_act = (size_t)pm.nx * pm.ny * pm.nz;
        hipLaunchKernelGGL(k_subtract_slab_ref, dim3((unsigned)((n_act + blk - 1) / blk)), dim3(blk), 0, 0,
            pm.nx, pm.ny, pm.nz, pm.py, pm.pz, pm.d_slab_ref, pm.d_grid);
    }

    HIPFFT_CHECK(hipfftExecR2C(pm.plan_fwd, pm.d_grid, pm.d_grid_k));
    hipLaunchKernelGGL(k_complex_mul, dim3((unsigned)((n_cplx + blk - 1) / blk)), dim3(blk), 0, 0,
        n_cplx, pm.d_grid_k, pm.d_green_k);
    HIPFFT_CHECK(hipfftExecC2R(pm.plan_inv, pm.d_grid_k, pm.d_grid));

    hipLaunchKernelGGL(k_cic_interp_accel, dim3(grd_p), dim3(blk), 0, 0,
        n_slots, p.x, p.y, p.z, p.active, pm.d_grid,
        pm.x0, pm.y0, pm.z0, 1.0 / pm.hx, 1.0 / pm.hy, 1.0 / pm.hz,
        pm.nx, pm.ny, pm.nz, pm.px, pm.py, pm.pz, pm.periodic_xy,
        pm.use_slab_bg, pm.d_slab_ax, pm.d_slab_az,
        pm.slab_nx, pm.slab_nz, pm.slab_xmin, pm.slab_xmax, pm.slab_zmax,
        p.ax, p.ay, p.az);

    // 2. Short-range exact pairwise PP correction using contiguous sorted float4 array
    int n_alive = 0;
    HIP_CHECK(hipMemcpy(&n_alive, grid.cell_end + (grid.n_cells - 1), sizeof(int), hipMemcpyDeviceToHost));
    compute_sr_sorted(pm, p, n_alive, grid, Lx, Ly, shear_dy, r_soft_min);
}
