#pragma once

#include "sim_types.hpp"
#include <algorithm>

// Fast GPU 2D (x, y) spatial hash grid using pure HIP counting sort (zero Thrust compile overhead).
struct SpatialGrid2D {
    int nx = 0, ny = 0, n_cells = 0;
    double x0 = 0.0, y0 = 0.0, inv_dx = 1.0, inv_dy = 1.0;
    double dx = 1.0, dy = 1.0;
    int max_particles = 0;

    int* cell_id     = nullptr;
    int* cell_count  = nullptr;
    int* cell_start  = nullptr;
    int* cell_end    = nullptr;
    int* cell_cursor = nullptr;
    int* sorted_idx  = nullptr;

    // Two-level block scan workspace
    int  n_scan_blocks = 0;
    int* block_sums    = nullptr;
    int* block_offsets = nullptr;
    int* h_block_sums  = nullptr;

    void allocate(int grid_nx, int grid_ny, double min_x, double min_y, double cell_dx, double cell_dy, int max_n) {
        nx = grid_nx;
        ny = grid_ny;
        n_cells = nx * ny;
        x0 = min_x;
        y0 = min_y;
        dx = cell_dx;
        dy = cell_dy;
        inv_dx = 1.0 / dx;
        inv_dy = 1.0 / dy;
        max_particles = max_n;

        HIP_CHECK(hipMalloc(&cell_id,     max_n * sizeof(int)));
        HIP_CHECK(hipMalloc(&sorted_idx,  max_n * sizeof(int)));
        HIP_CHECK(hipMalloc(&cell_count,  n_cells * sizeof(int)));
        HIP_CHECK(hipMalloc(&cell_start,  n_cells * sizeof(int)));
        HIP_CHECK(hipMalloc(&cell_end,    n_cells * sizeof(int)));
        HIP_CHECK(hipMalloc(&cell_cursor, n_cells * sizeof(int)));

        n_scan_blocks = (n_cells + 511) / 512;
        HIP_CHECK(hipMalloc(&block_sums,    n_scan_blocks * sizeof(int)));
        HIP_CHECK(hipMalloc(&block_offsets, n_scan_blocks * sizeof(int)));
        h_block_sums = new int[n_scan_blocks];
    }

    void free_all() {
        if (!cell_id) return;
        HIP_CHECK(hipFree(cell_id));
        HIP_CHECK(hipFree(sorted_idx));
        HIP_CHECK(hipFree(cell_count));
        HIP_CHECK(hipFree(cell_start));
        HIP_CHECK(hipFree(cell_end));
        HIP_CHECK(hipFree(cell_cursor));
        HIP_CHECK(hipFree(block_sums));
        HIP_CHECK(hipFree(block_offsets));
        delete[] h_block_sums;
        cell_id = nullptr;
    }
};

__global__ void k_assign_cells(
    int n, const double* __restrict__ px, const double* __restrict__ py,
    const uint8_t* __restrict__ active,
    double x0, double y0, double inv_dx, double inv_dy, int nx, int ny,
    int* __restrict__ cell_id, int* __restrict__ cell_count)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    if (!active[i]) {
        cell_id[i] = -1;
        return;
    }
    int ix = (int)floor((px[i] - x0) * inv_dx);
    int iy = (int)floor((py[i] - y0) * inv_dy);
    if (ix < 0) ix = 0; else if (ix >= nx) ix = nx - 1;
    if (iy < 0) iy = 0; else if (iy >= ny) iy = ny - 1;
    int cid = iy * nx + ix;
    cell_id[i] = cid;
    atomicAdd(&cell_count[cid], 1);
}

// Exclusive scan within each 512-element block (256 threads, 2 elements/thread)
__global__ void k_scan_blocks(int n, const int* __restrict__ in, int* __restrict__ out, int* __restrict__ block_sums) {
    __shared__ int sdata[512];
    int tid = threadIdx.x;
    int base = blockIdx.x * 512;
    int i0 = base + 2 * tid;
    int i1 = i0 + 1;
    sdata[2 * tid]     = (i0 < n) ? in[i0] : 0;
    sdata[2 * tid + 1] = (i1 < n) ? in[i1] : 0;

    int offset = 1;
    for (int d = 256; d > 0; d >>= 1) {
        __syncthreads();
        if (tid < d) {
            int ai = offset * (2 * tid + 1) - 1;
            int bi = offset * (2 * tid + 2) - 1;
            sdata[bi] += sdata[ai];
        }
        offset <<= 1;
    }
    if (tid == 0) {
        block_sums[blockIdx.x] = sdata[511];
        sdata[511] = 0;
    }
    for (int d = 1; d < 512; d <<= 1) {
        offset >>= 1;
        __syncthreads();
        if (tid < d) {
            int ai = offset * (2 * tid + 1) - 1;
            int bi = offset * (2 * tid + 2) - 1;
            int t = sdata[ai];
            sdata[ai] = sdata[bi];
            sdata[bi] += t;
        }
    }
    __syncthreads();
    if (i0 < n) out[i0] = sdata[2 * tid];
    if (i1 < n) out[i1] = sdata[2 * tid + 1];
}

__global__ void k_add_block_offsets(
    int n, const int* __restrict__ counts, int* __restrict__ starts,
    int* __restrict__ ends, int* __restrict__ cursors,
    const int* __restrict__ block_offsets)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int b = i >> 9; // / 512
    int st = starts[i] + block_offsets[b];
    starts[i]  = st;
    cursors[i] = st;
    ends[i]    = st + counts[i];
}

__global__ void k_scatter_sorted(
    int n, const int* __restrict__ cell_id,
    int* __restrict__ cell_cursor, int* __restrict__ sorted_idx)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int cid = cell_id[i];
    if (cid >= 0) {
        int pos = atomicAdd(&cell_cursor[cid], 1);
        sorted_idx[pos] = i;
    }
}

inline void build_spatial_grid(SpatialGrid2D& g, const ParticleArrays& p, int n_active_slots) {
    HIP_CHECK(hipMemset(g.cell_count, 0, g.n_cells * sizeof(int)));
    int blk = 256;
    if (n_active_slots > 0) {
        hipLaunchKernelGGL(k_assign_cells, dim3((n_active_slots + blk - 1) / blk), dim3(blk), 0, 0,
            n_active_slots, p.x, p.y, p.active, g.x0, g.y0, g.inv_dx, g.inv_dy, g.nx, g.ny,
            g.cell_id, g.cell_count);
    }
    hipLaunchKernelGGL(k_scan_blocks, dim3(g.n_scan_blocks), dim3(256), 0, 0,
        g.n_cells, g.cell_count, g.cell_start, g.block_sums);

    // Block count is small (<= ~10,000), so host prefix sum is < 0.05 ms and avoids a 3rd kernel
    HIP_CHECK(hipMemcpy(g.h_block_sums, g.block_sums, g.n_scan_blocks * sizeof(int), hipMemcpyDeviceToHost));
    int acc = 0;
    for (int b = 0; b < g.n_scan_blocks; ++b) {
        int c = g.h_block_sums[b];
        g.h_block_sums[b] = acc;
        acc += c;
    }
    HIP_CHECK(hipMemcpy(g.block_offsets, g.h_block_sums, g.n_scan_blocks * sizeof(int), hipMemcpyHostToDevice));

    hipLaunchKernelGGL(k_add_block_offsets, dim3((g.n_cells + blk - 1) / blk), dim3(blk), 0, 0,
        g.n_cells, g.cell_count, g.cell_start, g.cell_end, g.cell_cursor, g.block_offsets);

    if (n_active_slots > 0) {
        hipLaunchKernelGGL(k_scatter_sorted, dim3((n_active_slots + blk - 1) / blk), dim3(blk), 0, 0,
            n_active_slots, g.cell_id, g.cell_cursor, g.sorted_idx);
    }
}
