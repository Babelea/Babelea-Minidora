#include <cmath>
#include <cstring>
#include <algorithm>
#include <omp.h>

extern "C" {

// Fused PNRLM4 Forward Scan (HD=32, RK=4)
// u: [B, C, NH, 32], a: [NH, 32], U: [NH, 4, 32], W: [NH, 4, 32]
// H_out, C_out: [B, C, NH, 32]
void pnrlm4_scan_fwd(
    const float* __restrict__ u,
    const float* __restrict__ a,
    const float* __restrict__ U,
    const float* __restrict__ W,
    float* __restrict__ H_out,
    float* __restrict__ C_out,
    int B, int C, int NH
) {
    const int stride_t = NH * 32;
    #pragma omp parallel for schedule(static)
    for (int bh = 0; bh < B * NH; ++bh) {
        int b = bh / NH;
        int nh = bh % NH;

        alignas(64) float h[32] = {0.0f};
        const float* a_p = a + nh * 32;
        const float* U0 = U + (nh * 4 + 0) * 32;
        const float* U1 = U + (nh * 4 + 1) * 32;
        const float* U2 = U + (nh * 4 + 2) * 32;
        const float* U3 = U + (nh * 4 + 3) * 32;
        const float* W0 = W + (nh * 4 + 0) * 32;
        const float* W1 = W + (nh * 4 + 1) * 32;
        const float* W2 = W + (nh * 4 + 2) * 32;
        const float* W3 = W + (nh * 4 + 3) * 32;

        int base = (b * C * NH + nh) * 32;
        for (int t = 0; t < C; ++t) {
            float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f;
            #pragma omp simd reduction(+:q0,q1,q2,q3)
            for (int d = 0; d < 32; ++d) {
                float hd = h[d];
                q0 += hd * U0[d];
                q1 += hd * U1[d];
                q2 += hd * U2[d];
                q3 += hd * U3[d];
            }
            q0 *= 0.8f; q1 *= 0.8f; q2 *= 0.8f; q3 *= 0.8f;

            int idx = base + t * stride_t;
            const float* u_t = u + idx;
            float* H_t = H_out + idx;
            float* C_t = C_out + idx;

            for (int d = 0; d < 32; ++d) {
                float ht = u_t[d] + q0 * W0[d] + q1 * W1[d] + q2 * W2[d] + q3 * W3[d];
                float c = std::tanh(ht);
                float hn = a_p[d] * h[d] + (1.0f - a_p[d]) * c;
                h[d] = hn;
                H_t[d] = hn;
                C_t[d] = c;
            }
        }
    }
}

// Fused PNRLM4 Backward BPTT Scan (HD=32, RK=4)
void pnrlm4_scan_bwd(
    const float* __restrict__ dH,
    const float* __restrict__ a,
    const float* __restrict__ U,
    const float* __restrict__ W,
    const float* __restrict__ H_out,
    const float* __restrict__ C_out,
    float* __restrict__ du,
    float* __restrict__ da_out,
    float* __restrict__ dU_out,
    float* __restrict__ dW_out,
    int B, int C, int NH
) {
    std::memset(da_out, 0, sizeof(float) * NH * 32);
    std::memset(dU_out, 0, sizeof(float) * NH * 4 * 32);
    std::memset(dW_out, 0, sizeof(float) * NH * 4 * 32);

    const int stride_t = NH * 32;

    #pragma omp parallel
    {
        alignas(64) float da_loc[4 * 32] = {0.0f};
        alignas(64) float dU_loc[4 * 4 * 32] = {0.0f};
        alignas(64) float dW_loc[4 * 4 * 32] = {0.0f};

        #pragma omp for schedule(static)
        for (int bh = 0; bh < B * NH; ++bh) {
            int b = bh / NH;
            int nh = bh % NH;

            const float* a_p = a + nh * 32;
            const float* U0 = U + (nh * 4 + 0) * 32;
            const float* U1 = U + (nh * 4 + 1) * 32;
            const float* U2 = U + (nh * 4 + 2) * 32;
            const float* U3 = U + (nh * 4 + 3) * 32;
            const float* W0 = W + (nh * 4 + 0) * 32;
            const float* W1 = W + (nh * 4 + 1) * 32;
            const float* W2 = W + (nh * 4 + 2) * 32;
            const float* W3 = W + (nh * 4 + 3) * 32;

            float* da_h = da_loc + nh * 32;
            float* dU0 = dU_loc + (nh * 4 + 0) * 32;
            float* dU1 = dU_loc + (nh * 4 + 1) * 32;
            float* dU2 = dU_loc + (nh * 4 + 2) * 32;
            float* dU3 = dU_loc + (nh * 4 + 3) * 32;
            float* dW0 = dW_loc + (nh * 4 + 0) * 32;
            float* dW1 = dW_loc + (nh * 4 + 1) * 32;
            float* dW2 = dW_loc + (nh * 4 + 2) * 32;
            float* dW3 = dW_loc + (nh * 4 + 3) * 32;

            alignas(64) float dh_next[32] = {0.0f};
            alignas(64) float dht[32];
            alignas(64) float dh[32];
            alignas(64) float hp[32];

            int base = (b * C * NH + nh) * 32;
            for (int t = C - 1; t >= 0; --t) {
                int idx = base + t * stride_t;
                const float* dH_t = dH + idx;
                const float* C_t = C_out + idx;
                float* du_t = du + idx;

                if (t > 0) {
                    std::memcpy(hp, H_out + idx - stride_t, sizeof(float) * 32);
                } else {
                    std::memset(hp, 0, sizeof(float) * 32);
                }

                float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f;
                float dq0 = 0.0f, dq1 = 0.0f, dq2 = 0.0f, dq3 = 0.0f;

                #pragma omp simd reduction(+:q0,q1,q2,q3,dq0,dq1,dq2,dq3)
                for (int d = 0; d < 32; ++d) {
                    float dhd = dH_t[d] + dh_next[d];
                    dh[d] = dhd;
                    float c = C_t[d];
                    float hpd = hp[d];
                    da_h[d] += dhd * (hpd - c);
                    float d_ht = dhd * (1.0f - a_p[d]) * (1.0f - c * c);
                    dht[d] = d_ht;
                    du_t[d] = d_ht;

                    q0 += hpd * U0[d];
                    q1 += hpd * U1[d];
                    q2 += hpd * U2[d];
                    q3 += hpd * U3[d];

                    dq0 += d_ht * W0[d];
                    dq1 += d_ht * W1[d];
                    dq2 += d_ht * W2[d];
                    dq3 += d_ht * W3[d];
                }
                q0 *= 0.8f; q1 *= 0.8f; q2 *= 0.8f; q3 *= 0.8f;
                float s0 = 0.8f * dq0, s1 = 0.8f * dq1, s2 = 0.8f * dq2, s3 = 0.8f * dq3;

                #pragma omp simd
                for (int d = 0; d < 32; ++d) {
                    float d_ht = dht[d];
                    float hpd = hp[d];
                    dW0[d] += d_ht * q0;
                    dW1[d] += d_ht * q1;
                    dW2[d] += d_ht * q2;
                    dW3[d] += d_ht * q3;

                    dU0[d] += s0 * hpd;
                    dU1[d] += s1 * hpd;
                    dU2[d] += s2 * hpd;
                    dU3[d] += s3 * hpd;

                    dh_next[d] = dh[d] * a_p[d] + (s0 * U0[d] + s1 * U1[d] + s2 * U2[d] + s3 * U3[d]);
                }
            }
        }

        #pragma omp critical
        {
            for (int i = 0; i < NH * 32; ++i) da_out[i] += da_loc[i];
            for (int i = 0; i < NH * 4 * 32; ++i) {
                dU_out[i] += dU_loc[i];
                dW_out[i] += dW_loc[i];
            }
        }
    }
}

// Fused Softmax + CrossEntropy + Gradient (in-place into dlogits)
// Returns total masked loss; caller divides by valid_count.
float softmax_ce_bwd(
    const float* __restrict__ logits,
    const int* __restrict__ targets,
    const float* __restrict__ mask,
    float* __restrict__ dlogits,
    float inv_denom,
    int M, int V
) {
    float total_loss = 0.0f;
    #pragma omp parallel for reduction(+:total_loss) schedule(static)
    for (int m = 0; m < M; ++m) {
        const float* row = logits + m * V;
        float* drow = dlogits + m * V;
        float w = mask[m];
        if (w <= 0.0f) {
            std::memset(drow, 0, sizeof(float) * V);
            continue;
        }
        float mx = row[0];
        for (int v = 1; v < V; ++v) {
            if (row[v] > mx) mx = row[v];
        }
        float sum = 0.0f;
        for (int v = 0; v < V; ++v) {
            float e = std::exp(row[v] - mx);
            drow[v] = e;
            sum += e;
        }
        float inv_s = 1.0f / sum;
        int t = targets[m];
        float p_t = drow[t] * inv_s;
        total_loss += -std::log(std::max(p_t, 1e-12f)) * w;
        float scale = w * inv_denom;
        for (int v = 0; v < V; ++v) {
            drow[v] = (drow[v] * inv_s) * scale;
        }
        drow[t] -= scale;
    }
    return total_loss;
}

} // extern "C"
