#pragma once

#include <hip/hip_runtime.h>
#include <hipfft/hipfft.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <string>

#define HIP_CHECK(cmd) do { \
    hipError_t e = (cmd); \
    if (e != hipSuccess) { \
        fprintf(stderr, "HIP error %s:%d: %s\n", __FILE__, __LINE__, hipGetErrorString(e)); \
        std::exit(1); \
    } \
} while (0)

#define HIPFFT_CHECK(cmd) do { \
    hipfftResult r = (cmd); \
    if (r != HIPFFT_SUCCESS) { \
        fprintf(stderr, "hipFFT error %s:%d: code %d\n", __FILE__, __LINE__, (int)r); \
        std::exit(1); \
    } \
} while (0)

// Physical constants (SI units)
constexpr double G_CONST       = 6.67430e-11;
constexpr double A0_KEELER     = 1.365055e8;        // 136,505.5 km
constexpr double OMEGA_KEELER  = 1.2241e-4;         // rad/s (includes Saturn J2; T = 51,329 s)
constexpr double T_ORBIT       = 2.0 * M_PI / OMEGA_KEELER;
constexpr double MASS_DAPHNIS  = 7.7e13;            // kg (Weiss et al. 2009)
constexpr double RADIUS_DAPHNIS = 3900.0;           // m
constexpr double INCL_DAPHNIS_RAD = 0.0036 * M_PI / 180.0;
constexpr double ZD_DAPHNIS    = A0_KEELER * INCL_DAPHNIS_RAD; // ~8577 m
constexpr double ECC_DAPHNIS   = 3.31e-5;
constexpr double AE_DAPHNIS    = A0_KEELER * ECC_DAPHNIS;      // ~4518 m
constexpr double BRIDGES_VC    = 7.7e-5;            // m/s (0.0077 cm/s, Bridges et al. 1984)

struct SimConfig {
    std::string run_name = "baseline";
    std::string out_dir  = "results";

    // Macroscopic scale factor (1.0 = unscaled Tier A b=21 km; ~0.0714 = Tier B b=1.5 km)
    double scale = 1.0;

    // Geometry in Hill coordinates centered on Daphnis (inner edge: x < 0, flow in +y)
    double b_edge      = 21000.0;   // Unperturbed gap half-width (m)
    double ring_width  = 9000.0;    // Active radial ring width (m)
    double gap_margin  = 4000.0;    // Empty gap space tracked inside -b_edge (m)
    double y_min       = -84000.0;  // Upstream inlet (-4 b_edge, paired with exact -40b->y_min inflow table)
    double y_max       = 1040000.0; // Downstream outlet (m, ~5.25 orbits)
    double z_box_half  = 2200.0;    // Vertical PM half-height (m)

    // Daphnis parameters
    double m_daphnis   = MASS_DAPHNIS;
    double r_daphnis   = RADIUS_DAPHNIS;
    double z_daphnis   = ZD_DAPHNIS;   // Vertical amplitude (0 if coplanar)
    double ae_daphnis  = 0.0;          // Radial epicycle amplitude a0*e_d (0 if circular)
    double z_phase     = 0.0;          // Initial vertical orbital phase of Daphnis

    // Ring particle properties
    double tau          = 0.50;    // Dynamical normal optical depth
    double r_min        = 25.0;    // Particle radius (or min radius if q_size > 0)
    double r_max        = 25.0;    // Max radius if q_size > 0
    double q_size       = 0.0;     // 0 = monodisperse, 3.0 = dn/dR ~ R^-3
    double rho_p        = 0.0;     // Particle internal density (kg/m^3); if <=0, derived from sigma_target
    double sigma_target = 350.0;   // Surface density (kg/m^2, 35 g/cm^2) used when rho_p <= 0

    // Physics switches
    bool self_gravity   = true;
    bool use_bridges    = true;
    double fixed_eps    = 0.5;
    double bridges_vc   = BRIDGES_VC;

    // Integration parameters
    double n_orbits        = 6.0;
    int    steps_per_orbit = 600;
    int    eq_orbits       = 8;     // Pre-equilibration orbits for shearing box
    int    coll_passes     = 2;     // Hard-sphere collision passes per step
    int    sort_interval   = 16;    // Reorder SoA particle memory every N steps
    int    sg_stride       = 4;     // r-RESPA self-gravity cadence (every N collision steps, dt_sg << 1/Omega)

    // PPPM gravity grid parameters (active cells; FFT pads by 2x)
    int    pm_nx = 64;
    int    pm_ny = 4096;
    int    pm_nz = 16;
    double pm_sigma_cells = 1.25;
    double sr_rcut_sigmas = 2.8;

    // Diagnostic output parameters
    int    diag_nx = 160;
    int    diag_ny = 1080;
    int    ray_nx  = 256;
    int    ray_ny  = 2048;
    int    ray_spp = 32;
    double sun_elev_mod_deg = 15.0; // PIA08319 moderate solar elevation
    double cam_elev_mod_deg = 20.0;
    double sun_elev_eq_deg  = 1.2;  // Equinox grazing solar elevation (PIA11654/11664)
    double cam_elev_eq_deg  = 30.0;
    uint64_t seed = 42;

    double r_split_threshold() const {
        if (q_size <= 0.0 || r_max <= r_min * 1.0001) return r_max * 1.01;
        return std::sqrt(r_min * r_max);
    }

    double x_ring_min() const { return -(b_edge + ring_width); }
    double x_ring_max() const { return -b_edge; }
    double x_dom_min()  const { return -(b_edge + ring_width + 0.1 * ring_width); }
    double x_dom_max()  const { return -(b_edge - gap_margin); }

    double r_eff() const {
        if (q_size <= 0.0 || r_max <= r_min * 1.0001) return r_min;
        if (std::abs(q_size - 3.0) < 1e-6) {
            return (r_max - r_min) / std::log(r_max / r_min);
        }
        double n3 = (std::pow(r_max, 4.0 - q_size) - std::pow(r_min, 4.0 - q_size)) / (4.0 - q_size);
        double n2 = (std::pow(r_max, 3.0 - q_size) - std::pow(r_min, 3.0 - q_size)) / (3.0 - q_size);
        return n3 / n2;
    }

    double effective_rho_p() const {
        if (rho_p > 0.0) return rho_p;
        return 3.0 * sigma_target / (4.0 * r_eff() * tau);
    }

    double effective_sigma() const {
        return (4.0 / 3.0) * effective_rho_p() * r_eff() * tau;
    }

    double lambda_cr() const {
        return 4.0 * M_PI * M_PI * G_CONST * effective_sigma() / (OMEGA_KEELER * OMEGA_KEELER);
    }
};

struct ParticleArrays {
    int cap = 0;
    int n   = 0;

    double* x  = nullptr;
    double* y  = nullptr;
    double* z  = nullptr;
    double* vx = nullptr;
    double* vy = nullptr;
    double* vz = nullptr;
    double* ax = nullptr;
    double* ay = nullptr;
    double* az = nullptr;
    float*  rad  = nullptr;
    float*  mass = nullptr;
    uint8_t* active = nullptr;

    void allocate(int capacity) {
        cap = capacity;
        n = 0;
        HIP_CHECK(hipMalloc(&x,  cap * sizeof(double)));
        HIP_CHECK(hipMalloc(&y,  cap * sizeof(double)));
        HIP_CHECK(hipMalloc(&z,  cap * sizeof(double)));
        HIP_CHECK(hipMalloc(&vx, cap * sizeof(double)));
        HIP_CHECK(hipMalloc(&vy, cap * sizeof(double)));
        HIP_CHECK(hipMalloc(&vz, cap * sizeof(double)));
        HIP_CHECK(hipMalloc(&ax, cap * sizeof(double)));
        HIP_CHECK(hipMalloc(&ay, cap * sizeof(double)));
        HIP_CHECK(hipMalloc(&az, cap * sizeof(double)));
        HIP_CHECK(hipMalloc(&rad,  cap * sizeof(float)));
        HIP_CHECK(hipMalloc(&mass, cap * sizeof(float)));
        HIP_CHECK(hipMalloc(&active, cap * sizeof(uint8_t)));
        HIP_CHECK(hipMemset(active, 0, cap * sizeof(uint8_t)));
        HIP_CHECK(hipMemset(ax, 0, cap * sizeof(double)));
        HIP_CHECK(hipMemset(ay, 0, cap * sizeof(double)));
        HIP_CHECK(hipMemset(az, 0, cap * sizeof(double)));
    }

    void free_all() {
        if (!x) return;
        HIP_CHECK(hipFree(x));  HIP_CHECK(hipFree(y));  HIP_CHECK(hipFree(z));
        HIP_CHECK(hipFree(vx)); HIP_CHECK(hipFree(vy)); HIP_CHECK(hipFree(vz));
        HIP_CHECK(hipFree(ax)); HIP_CHECK(hipFree(ay)); HIP_CHECK(hipFree(az));
        HIP_CHECK(hipFree(rad)); HIP_CHECK(hipFree(mass)); HIP_CHECK(hipFree(active));
        x = nullptr;
        cap = n = 0;
    }
};

// Exact Bridges et al. (1984) frosty-ice restitution law:
// eps(v_n) = min(1, 0.32 * (v_n / 1 cm/s)^-0.234) = min(1, (v_n / 0.0077 cm/s)^-0.234)
__host__ __device__ inline double bridges_restitution(double vn_abs, double vc, bool use_bridges, double fixed_eps) {
    if (!use_bridges) return fixed_eps;
    if (vn_abs <= vc) return 1.0;
    double eps = pow(vn_abs / vc, -0.234);
    if (eps > 1.0) eps = 1.0;
    if (eps < 0.05) eps = 0.05;
    return eps;
}

// Rein & Tremaine (2011) Symplectic Epicycle Integrator (SEI) exact analytical Hill drift
__host__ __device__ inline void sei_hill_drift(
    double& x, double& y, double& z,
    double& vx, double& vy, double& vz,
    double omega, double dt, double cos_wt, double sin_wt)
{
    double inv_w = 1.0 / omega;
    double X  = 4.0 * x + 2.0 * vy * inv_w;
    double Y0 = y - 2.0 * vx * inv_w;
    double ex = x - X;
    double ev = vx * inv_w;

    double ex_new = ex * cos_wt + ev * sin_wt;
    double ev_new = -ex * sin_wt + ev * cos_wt;

    double z_new  = z * cos_wt + (vz * inv_w) * sin_wt;
    double vz_new = -omega * z * sin_wt + vz * cos_wt;

    x  = X + ex_new;
    vx = omega * ev_new;
    vy = -1.5 * omega * X - 2.0 * omega * ex_new;
    y  = Y0 - 1.5 * omega * X * dt + 2.0 * ev_new;
    z  = z_new;
    vz = vz_new;
}

// Daphnis position in its mean-orbit Hill frame
__host__ __device__ inline void daphnis_position(
    double t, double omega, double ae_d, double z_d, double z_phase,
    double& xd, double& yd, double& zd)
{
    double wt = omega * t;
    xd = -ae_d * cos(wt);
    yd = 2.0 * ae_d * sin(wt);
    zd = z_d * sin(wt + z_phase);
}

// Helper for sampling particle radius from monodisperse or dn/dR ~ R^-3 power law
inline double sample_particle_radius(double u, double r_min, double r_max, double q_size) {
    if (q_size <= 0.0 || r_max <= r_min * 1.0001) return r_min;
    // CDF for p(R) ~ R^-q on [r_min, r_max]: R = (r_min^(1-q) + u*(r_max^(1-q) - r_min^(1-q)))^(1/(1-q))
    double p = 1.0 - q_size;
    double a = std::pow(r_min, p);
    double b = std::pow(r_max, p);
    return std::pow(a + u * (b - a), 1.0 / p);
}
