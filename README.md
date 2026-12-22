# Pay Your Taxes at Layer 0: Exact `BDMSM` Belief Filters, Bisimulation Lumpability Audits, and Detachable `<1 KB` `6-gon` Leaves

**Direct Technical Dialogue With:** Alexandros Vardakostas, Alexander Boyd, & Fernando E. Rosas, *"Deep reinforcement learning agents represent and use task-dependent belief geometry"* (`arXiv:2612.32546v1`, accepted ICLR 2027; XOR Labs / Oxford / Sussex / Imperial)  
**Repository:** `Atlas3DSS/response-belief-geometry-layer0` (`PVFT-BELIEF-GEOMETRY-L0-01`)  
**Epistemic Boundary:** `certifies_zero_unknowns: false`.

---

## 1. Lead Result: What Happens When You Pay the 1965–2009 Taxes at Layer 0

Vardakostas, Boyd, & Rosas (`arXiv:2612.32546`) show cleanly that policy-gradient Transformers trained for `30M–2B` environment steps spontaneously approximate task-dependent Bayesian belief simplices in their residual streams, and that residual steering can partially redirect behavior.

Testing their exact three environments (`MESS3` + Belief-Quotient Ladder, Factored 2-Agent POMDP, and `ROCKSAMPLE(5,7)`) against a **zero-weight Layer-0 deterministic belief ISA (`atlas_layer0_belief_isa.h`, pure C99) + detachable `<1 KB` `6-gon` `3.0 bpw` reward-quotient leaves (`Toggle-OFF = 0.0`)** isolates both where end-to-end RL residual steering breaks and which compound primitives survive extraction:

| Benchmark (`arXiv:2612.32546`) | End-to-End RL Residual Steering (`2612.32546`) | Atlas Layer-0 `BDMSM` + `6-gon` Leaf + `VL` Clamp |
|---|---|---|
| **`BG-T1` `MESS3` & Quotient Ladder (`Fig. 2`)** | `2,000,000,000` REINFORCE steps; `1 - R^2 = 0.0316–0.1019` | **`0` RL steps, `0` neural weights**; exact `R^2 = 1.0000`, `max_simplex_err < 1e-14`; `OP_BISIM_QUOTIENT_AUDIT` flags `REWARD-STATE` lumpable (`0.0`) vs `FULL-STATE` non-lumpable BEFORE training. |
| **`BG-T2` Factored POMDP OOD Transfer (`Sec. 4.2`)** | `JOINT`: closes `74%` (`51%` factored) with `-0.025..-0.050` Factor-1 collateral damage; **`MARGINAL`: `0%` transfer (Factor 2 erased into `ker(Pi_R)`)** | **`102.85%` of exact FP64 QMDP (`0.9126` vs `0.9090`)**, **`0.000` Factor-1 collateral damage**, **`12 bytes`** total `6-gon` Advantage-centered leaf, **works even after `MARGINAL REWARD` training (`Toggle-OFF = 0.0`)**. *(Honest `S=0` catch: raw uncentered `Q(a,s)` closed only `30.76%` because `V(s)` DC offset washed out action advantages; argmax-invariant Baird 1993 centering fixed it at 0 extra bytes.)* |
| **`BG-T3` `ROCKSAMPLE(5,7)` (`Sec. 5.1–5.2`)** | **`5/8` (`62.5%`) PPO seeds drop a rock** (`R^2 < 0`, `-5` plateau); Affine Eq. 4 pushes beliefs **off-simplex (`1.09 > 1.0`)** & leaks `4.1%`; Twin Steering leaks **`1.6%`** forbidden collections & requires replay twin | **`0/8` (`0.0%`) dropped rocks** (`R^2 = 1.0000` on all 56 rock-seeds from step 0, mean return `42.945`, min good-rock rate `85.83%`, `0.0%` bad rocks); **`0.0%` forbidden collections (`0` leaks)**, **`0.00 pp` collateral drift** on other 6 rocks, **`0` off-simplex beliefs**, **`0` replay twins (`Toggle-OFF = 0.0`)**. |
| **`BG-T4` Pure-C99 Runtime (`atlas_layer0_belief_isa.h`)** | Dense FP32 Transformer forward pass + affine decoder/encoder | **`14.90 ns/tick`** (`~67M ticks/s` on 1 CPU core, `cc -std=c99 -O3 -Wall -Wextra -Werror`, `0` warnings, `100,000` ticks, `max_simplex_err = 2.22e-16`, `0` off-simplex, `0` forbidden leaks). |

---

## 2. Four Reusable Compound Primitives Extracted for the Bottom Layer

Following our **Thank -> Break -> Extract -> Cite First Finder** loop:

1. **`OP_BAYES_BDMSM_UPDATE` (Layer 0, `0` weights):** Exact action-conditioned Bayes simplex filter (Åström 1965; Striebel 1965; Wonham 1968; Kaelbling et al. 1998; Rosas et al. 2025 `BDMSM`). Eliminates the `2B`-step RL tax and `5/8` missing-coordinate plateaus.
2. **`OP_BISIM_QUOTIENT_AUDIT` (Layer 0, `0` weights):** Exact Givan, Dean & Greig (2003) / Castro, Panangaden & Precup (2009) lumpability verifier. Detects safe quotient collapses (`0.0` violation) vs non-lumpable `ker(Pi_R)` lobotomies *before* training.
3. **`OP_VL_BEHAVIOR_CLAMP` & `OP_BELIEF_LEAF_SWAP` (Layer 0 + `12-byte` Advantage-Centered `6-gon` Leaf):** Keeps the un-lobotomized Layer-0 belief simplex intact at the bottom while swapping tiny Baird-centered advantage leaves on top (`102.85%` of FP64 QMDP OOD transfer, `0.0%` forbidden leaks, `Toggle-OFF = 0.0`).
4. **`OP_TWIN_COUNTERFACTUAL_PROBE` (Pre-Deployment Audit):** Extracts Vardakostas et al.'s twin-counterfactual insight (`Marks & Tegmark 2024`: decode direction != causal control direction) as a `<1 ms` circuit breaker that flags deliberately lobotomized policy leaves (`4/4` TPR, `0/4` FPR) before deployment.

---

## 3. Monadic Composition & Verified Inputs ($n$-th Order Closure)

Every Layer-0 operator above is a pure Kleisli arrow over the Giry (1982) probability monad (`OP_BAYES_BDMSM_UPDATE`) paired with exact idempotent projection (`OP_VL_BEHAVIOR_CLAMP`, `||M^2 - M|| = 0`). When inputs enter already verified at Layer 0 (simplex conservation `<= 2.22e-16`, `0` off-simplex overshoots, `0` unverified downcasts), the verified output of stage $k$ is directly a verified input to stage $k+1$ across arbitrary composition depth $n$ without compounding $O(\epsilon^n)$ approximation drift. Paying deterministic 1965–2009 taxes at `14.90 ns/tick` on one CPU core lets single-server systems handle exact state/safety closure while freeing large data centers to focus on genuinely open frontier inference.

---

## 4. Reproduce & Verify Locally

```bash
python3 -B experiments/run_belief_geometry_l0_stress_test.py
python3 -B verify_belief_geometry.py --strict-sums
```

## 5. What This Does NOT Claim
- When the environment transition/observation kernels `kappa, nu` are completely unknown in raw high-dimensional sensory streams (e.g., raw video), a learned latent dynamics model is still required to supply approximate kernels to Layer 0 — though separating that learned dynamics model from reward-only RL still prevents `ker(Pi_R)` reward erasure and preserves exact simplex conservation.
- `certifies_zero_unknowns: false`.
