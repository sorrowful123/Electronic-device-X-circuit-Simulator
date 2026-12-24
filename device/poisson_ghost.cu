// A row belongs to one thread. Read only from the previous potential array.
// Compile twice with GHOST=0 (direct loads) and GHOST=1 (one halo on each side).
extern "C" __global__ void charge_defect(
    const double* g, const double* q, const double* phi, double* out, int rows)
{
    const int t = threadIdx.x;
    const int start = blockIdx.x * blockDim.x;
    const int i = start + t;                  // interior row i owns vertex i+1
    const long long batch = blockIdx.y;
    const double* p = phi + batch * (rows + 2);
#if GHOST
    extern __shared__ double tile[];
    const int count = min((int)blockDim.x, rows - start);
    if (t < count) tile[t+1] = p[i+1];
    if (t == 0) {
        tile[0] = p[start];
        tile[count+1] = p[start+count+1];
    }
    // Inactive lanes of a short final block must reach this barrier too.
    __syncthreads();
    if (i >= rows) return;
    const double* v = tile + t;
#else
    if (i >= rows) return;
    const double* v = p + i;
#endif
    const double left = g[i] * (v[0] - v[1]);
    const double right = g[i+1] * (v[1] - v[2]);
    const long long row = batch * rows + i;
    out[row] = q[row] - (right - left);
}
