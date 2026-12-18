# R6-A · Local dynamical surrogate on Pilot-20

This stage tests two native optimizers across all physical layers. It uses the 20 archived Pilot IDs only. There is no calibration, shortlist, fitted blend, external generation or reference-layer fallback. Archived controls, including Strong-Fixed and ROS-Unit-AllL, enter after the LDS picks freeze. No GPU results are implied by the CPU checks.

## Local model

At each teacher-forced prediction, retain the target first and the K−1 largest other logits. At a KL position retain the K largest logits. Break ties by token ID. Write B for the remaining vocabulary and define

\[
 b=\log\sum_{v\in B}e^{f_v},\qquad
 J_b=\sum_{v\in B}e^{f_v-b}J_v,\qquad
 h(z)=[f_A,b]+[J_A;J_b]z,\qquad q(z)=\mathrm{softmax}(h(z)).
\]

All derivatives are at the unedited model. At zero, \(q_b e^{f_v-b}=p_v\) for v in B. Thus \(J^T(q-e_0)\) equals the full NLL gradient. Both directions of KL have zero gradient at equality. This argument requires the same base distribution. The native KL reference comes from a separate cached forward, which can differ slightly under low precision. After step zero, tail conditional probabilities remain fixed under the collapsed model. To reduce K offline, merge the removed logits and old tail by logsumexp, average their Jacobians with the corresponding conditional softmax weights, and sum their reference masses.

ROME injects at the MLP output projection. AlphaEdit injects at the block residual output. Each context and the KL prompt have independent subject-last leaves for extraction. One backward per class and answer offset suffices across all layers and prompts. The KL prompt shares offset zero. A request of maximum answer length m costs **8m training row backwards per editor** for seven active tokens and one tail. The general extractor defaults to eight active tokens.

In bf16, summing individually rounded rows is numerically different from rounding the joint gradient. The collector spends **one additional shared backward per editor** for the first Adam gradient, evaluating the identity above with the native fused full-vocabulary NLL and initial KL at zero. No subsequent update uses a model backward. The first Pilot case also runs a separate native all-layer reference. The runtime gate requires relative Frobenius error below 1e−4 for the gradient used by Adam. The report separately exposes the raw row error and pass flag. The fused check measures implementation parity, not independent evidence that bf16 row recombination is accurate. K=4 reuses the same origin gradient.

## Native dynamics and deployment

For step index s starting at zero, minimize

\[
 \mathrm{mean}_{p}\,\mathrm{mean}_{i\in p}[-\log q_{pi,0}]
 + I_s\left(\lambda\,D_{KL}(q_{KL}(z)\Vert p_{\mathrm{cache}})
 +\eta\|z\|_2/\|v_{\mathrm{init}}\|_2^2\right).
\]

PyTorch uses the second log distribution as the target in both editors. ROME sets \(I_0=0\), all other terms use one. The norm penalty is unsquared and explicit. Read hyperparameters from each frozen scan identity. Use fp32 torch Adam with native learning rate, bias correction, betas (0.9, 0.999) and epsilon 1e−8. After each update project onto the ball of radius clamp_norm_factor times the initial bare activation norm. Norm floors are 1e−6 for ROME and 1e−12 for AlphaEdit. Test the native loss threshold before each update after the first. AlphaEdit reserves its final configured iteration for a loss read. Carry stopped states forward. The terminal state is capped at 20 completed updates, so stop and t20 coincide.

At deployment the two adapters use \(\Delta W=z d^T\) with the native normalized ROME key divided by its bare dot or the AlphaEdit projected key divided by its regularized dot. One shared batch differentiates each base worst-token margin against its strongest rival. The first minimum wins ties. Project with \(m_0+\sum_u (k_u^T d)(g_u^T z)\) over **all** input positions. A uses archived Phase 9 positives and retained base-answer contrasts. B uses bare, gp1, gp2 and four archived substitution prompts scored for retention of the unedited top token against its runner-up. Probe construction never uses the requested answer. Positive scoring uses that answer. The batched margins can differ from Phase 9's per-probe derivatives through rounding.

Bg8 uses 24 unlabeled final predictions. A one-time eight-backward local logit model maps the subject-site shift \(\psi_{bg}z\) to a top-seven-plus-tail distribution. Average its KL to the unedited distribution. This is a local background estimate, distinct from the all-token margin forecast. The CPU K=4 ablation keeps this deployment model fixed.

## Falsification rules

Use Phase 9 sigmoid probabilities, cross-kind pair utility \(0.8(p+q)-0.6pq\), and harmonic mean of efficacy, expected generalization utility and mean retention (floor 1e−4). EU ranks this H_exp directly. Bg multiplies it by exp(−mean background KL). KL additionally multiplies by exp(−mean positive Sub4 margin drop). These output-only rules need no dual or radius at scoring time. Rad ranks H_exp times \([\min\phi_{PREFIX}-0.5]_+/\sigma\), using archived shrunk within-entity W or total raw Bg8 plus Sub4 second moments. Adj applies R5 physical adjacency to the product. Ties use the first valid physical layer. Swapped exchanges whole editor policies, including deployment. The non-LA contrast drops Llama/AlphaEdit.

Gen and binary Gen>0 use mean positive probability G for Eff=1 and Loc≥0.5. Loc uses L_soft for Eff=1. H uses H_exp everywhere. Count unequal pairs within request, ties half, subtract per-layer means before conditioning for adjusted AUC, and average cells equally. True k3/k5 comparisons are confined to stride four. The archived adjusted Gen / Gen>0 checks are 0.52561 / 0.45422 at k1 and 0.61904 / 0.65933 at k5. Global and within-relation tests use 10,000 joint subject permutations with seeds 42 and 43. Within-relation singletons are fixed. The paired swap contrast uses two-sided sign flips. These exploratory comparisons have no multiplicity adjustment.

## Scope across nine editors

The core needs a coordinate vector, a differentiable local output map, a loss and an update rule. For dense FT or a linearized UnKE block let \(J\) stack the logit rows with respect to all trainable coordinates. With \(u=J\delta\), \(G=JJ^T\), step size a and quadratic penalty \(\lambda\|\delta\|^2/2\), SGD from zero obeys

\[
 u_{s+1}=(1-a\lambda)u_s-aG\nabla_h L(f_0+u_s).
\]

This follows by multiplying the primal update by J. Deployment uses the cross Gram \(J_{probe}J^T\) with the same dual coefficients. For LoRA the same identity holds in fixed tangent coordinates for the factors. Finite products require the cross term and native factor updates. A fixed Gram alone cannot reproduce general coordinatewise Adam, changing support, nonlinear block updates or a moving tangent. Keep those states or recompute their maps explicitly. KN requires its sparse support. MEMIT, PMET and NSE require their coupled solve and stacked sites. Only the ROME and AlphaEdit deployment adapters here assume rank one. The synthetic Gram test verifies dense linearized SGD. Seven additional native adapters remain untested.

## Launch from the repository root

Run `bash scripts/run_phase12_r6_pilot20.sh` or use the equivalent commands below. Each model runs in a separate process. The CPU report runs only after all three succeed. Outputs live under `results/phase12_method_v4/r6/pilot20/`. Per-request timing includes stride truth and the first-case audit, excludes setup and cache I/O. JSON also records setup, backward counts and peak allocated MiB.

```bash
(
    set -e
    export PYTHONPATH=src
    py=/home/shuhanliu/miniconda3/envs/EasyEdit/bin/python
    models=(gpt-j-6b llama3.1 qwen3-8B)
    pids=()
    for i in 0 1 2; do
        CUDA_VISIBLE_DEVICES=$((4+i)) "$py" -m locweak.method_v12.r6_runner --model "${models[i]}" --resume &
        pids+=("$!")
    done
    failed=0
    for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
    (( failed == 0 )) || exit 1
    CUDA_VISIBLE_DEVICES='' "$py" -m locweak.method_v12.r6_evaluate
)
```

Optional CPU-only replay writes separate `report_r6_k4.json` and `.md` files.

```bash
PYTHONPATH=src CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=4 /home/shuhanliu/miniconda3/envs/EasyEdit/bin/python -m locweak.method_v12.r6_evaluate --k 4
```
