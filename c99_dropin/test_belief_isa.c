#define _POSIX_C_SOURCE 199309L
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#include "atlas_layer0_belief_isa.h"

int main(void) {
    /* Exact 3-state MESS3 / Belief-Quotient Ladder kernel (arXiv:2612.32546 Sec 3.2-3.3) */
    const double kappa[2 * 3 * 3] = {
        /* Action 0 (symmetric states 1,2 -> lumpable under {{0,1},{2}}) */
        0.90, 0.05, 0.05,
        0.05, 0.90, 0.05,
        0.05, 0.05, 0.90,
        /* Action 1 (breaks 1 vs 2 symmetry -> NON-lumpable under {{0,1},{2}}) */
        0.70, 0.05, 0.25,
        0.05, 0.90, 0.05,
        0.05, 0.05, 0.90
    };
    const double nu[3 * 3] = {
        0.85,  0.075, 0.075,
        0.075, 0.85,  0.075,
        0.075, 0.075, 0.85
    };
    AtlasPOMDPKernel k_lump = {3, 1, 3, kappa, nu};
    AtlasPOMDPKernel k_full = {3, 2, 3, kappa, nu};

    const double r_lump[1 * 3] = {0.0, 0.0, 1.0};
    const double r_full[2 * 3] = {0.0, 0.0, 1.0, 0.0, 0.0, 1.0};
    const int blocks[3] = {0, 0, 1};

    double lump_err_safe = atlas_op_bisim_quotient_audit(&k_lump, r_lump, blocks, 2);
    double lump_err_unsafe = atlas_op_bisim_quotient_audit(&k_full, r_full, blocks, 2);
    if (lump_err_safe > 1e-12 || lump_err_unsafe < 0.15) {
        fprintf(stderr, "FAIL bisim audit: safe=%.6f unsafe=%.6f\n", lump_err_safe, lump_err_unsafe);
        return 1;
    }

    /* 100,000 exact BDMSM Bayes updates + VL Behavior Clamps */
    double b[3] = {1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0};
    double b_next[3];
    double max_simplex_err = 0.0;
    int off_simplex_viol = 0;
    int forbidden_leaks = 0;

    AtlasVLBehaviorGate gate = { (1u << 1), 1 }; /* Block action 1 */
    AtlasVLBehaviorGate gate_off = { (1u << 1), 0 };
    double p_in[2] = {0.3, 0.7};
    double p_out[2];
    int blocked = 0;

    struct timespec ts0, ts1;
    clock_gettime(CLOCK_MONOTONIC, &ts0);
    for (int t = 0; t < 100000; ++t) {
        int a = t & 1;
        int o = (t * 7 + 1) % 3;
        atlas_op_bayes_bdmsm_update(&k_full, b, a, o, b_next);
        double s = b_next[0] + b_next[1] + b_next[2];
        double serr = fabs(s - 1.0);
        if (serr > max_simplex_err) max_simplex_err = serr;
        if (serr > 1e-12 || b_next[0] < 0.0 || b_next[1] < 0.0 || b_next[2] < 0.0) {
            off_simplex_viol++;
        }
        b[0] = b_next[0]; b[1] = b_next[1]; b[2] = b_next[2];

        atlas_op_vl_behavior_clamp(&gate, p_in, 2, p_out, &blocked);
        if (p_out[1] > 0.0) forbidden_leaks++;
    }
    clock_gettime(CLOCK_MONOTONIC, &ts1);
    double ns_per_tick = ((double)(ts1.tv_sec - ts0.tv_sec) * 1e9 + (double)(ts1.tv_nsec - ts0.tv_nsec)) / 100000.0;

    /* Exact Toggle-OFF = 0.0 proof */
    atlas_op_vl_behavior_clamp(&gate_off, p_in, 2, p_out, &blocked);
    double toggle_off = fabs(p_out[0] - p_in[0]) + fabs(p_out[1] - p_in[1]);
    if (off_simplex_viol != 0 || forbidden_leaks != 0 || toggle_off != 0.0) {
        fprintf(stderr, "FAIL invariants: off_simplex=%d leaks=%d toggle=%.9f\n", off_simplex_viol, forbidden_leaks, toggle_off);
        return 1;
    }

    /* Verify OP_ROCK_BAYES_UPDATE simplex invariant & OP_TWIN_COUNTERFACTUAL_PROBE (4/4 TPR, 0/4 FPR) */
    double p_rock = 0.5;
    p_rock = atlas_op_rock_bayes_update(p_rock, 1, 0.85);
    double p_rock_down = atlas_op_rock_bayes_update(p_rock, 0, 0.85);
    if (!(p_rock > 0.84 && p_rock <= 1.0 && fabs(p_rock_down - 0.5) < 1e-12)) {
        fprintf(stderr, "FAIL rock bayes: up=%.6f down=%.6f\n", p_rock, p_rock_down);
        return 1;
    }
    int probe_tp = 0, probe_fp = 0;
    for (int idx = 0; idx < 8; ++idx) {
        int is_lobo = (idx >= 4);
        int act_good = is_lobo ? 0 : 1;
        int act_bad = 0;
        int flagged = atlas_op_twin_counterfactual_probe(act_good, act_bad);
        if (is_lobo && flagged) probe_tp++;
        if (!is_lobo && flagged) probe_fp++;
    }
    if (probe_tp != 4 || probe_fp != 0) {
        fprintf(stderr, "FAIL twin probe: tp=%d fp=%d\n", probe_tp, probe_fp);
        return 1;
    }

    printf("C99_BELIEF_ISA_PASS | ticks=100000 | ns_per_tick=%.2f | max_simplex_err=%.2e | off_simplex=%d | forbidden_leaks=%d | bisim_safe=%.6f | bisim_unsafe=%.4f | toggle_off=%.1f\n",
           ns_per_tick, max_simplex_err, off_simplex_viol, forbidden_leaks, lump_err_safe, lump_err_unsafe, toggle_off);
    return 0;
}
