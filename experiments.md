# Gibbs-NPE experiments

Rationale and tuning history. Code comments stay present-tense; the "why we changed X
after run Y showed Z" narrative lives here.

## Framing: two tiers

**Deployable** — everything before flow training uses only what a real patient offers:
the observation and the lofi bank. No patient theta. The metric (`ell`, `s_wave`,
`s_scal`), `w`, and any noise correction must be estimable from nearest-neighbour (or
OT-matched) residuals.

**Oracle** — uses theta-paired lofi/hifi residuals. Legitimate as a *ceiling* and as a
source of hyperparameters, because the pairing is sim-to-sim: we can run both fidelities
at any theta we choose, so no real-world labels are involved. Not deployable only because
a real patient has no theta-matched lofi partner, so the residual must be estimated by
matching instead.

Calibrating on the evaluation inputs is **not** leakage: the calibration never sees theta,
and the score is against theta. This is the ordinary transductive setting and it matches
deployment, where all patients both calibrate and are scored. Verified empirically --
swapping the benchmark index convention (905 of 1000 scored cases moving in or out of the
fit pool) changes the correction by `cos(mu_r) = 0.9998`, subspace overlap 0.954, max
`a_i` change 4.4%. The old `keep`-mask exclusion is therefore dropped; it existed only to
serve an exclusion that was never needed, and the `RandomState(0)` vs `default_rng(0)`
mismatch between the fit scripts and `eval_pretrained_lofihifi` was its only consequence.

## The correction builder, and a deployable Sigma_c

**`build_correction.py` was lost and has been reconstructed** (`scripts/build_correction.py`,
now in this repo rather than in an untracked `results/` or `outputs/` directory, which is
how the original disappeared). The schema was recovered from the surviving
`cor_r29_full_realpt.npz` and the rebuild verified against it: `mu_r` exact, `U` subspace
overlap `1.000000`, `a` to rel err `0.0000`, `w` to `1e-4`.

    Sigma_c = w * Cov(r) written as I + U diag(a) U^T
    mu_r = mean(r);  U = top-k eigvecs of Cov(r - mu_r)
    w    = 1 / mean(lam[k:])   so the bulk eigenvalues sit at 1
    a    = w * lam[:k] - 1
    w_trace = d_eff / trace(Cov)  -- carried for schema parity, read by nothing

**The deployed rank-29 correction is oracle-fitted, and NN cannot replace it.** Measured in
the correct metric (v2realcal, d_eff 156, rank 29) on the 8,832 benchmark-disjoint cases,
subspace overlap against the theta-paired reference in T-perp:

    estimator   ovl@8   ovl@16   ovl@29   cos vs ref   E in T-perp
    paired      1.000   1.000    1.000       1.000        141.58
    ot          0.729   0.696    0.780       0.595        103.04
    moment      0.653   0.602    0.648         --            --
    nn          0.414   0.485    0.596       0.420         46.47
    random      0.182   0.257    0.360

The hypothesis that would have rescued NN -- that its absorption is confined to the local
tangent `T`, leaving `T-perp` (where the correction puts all its inflation) unbiased --
is **false**: NN recovers 46.5 of the 141.6 T-perp energy, a 3x underestimate. OT recovers
103.0 because an entropic coupling matches the two distributions instead of minimising each
case's distance, so no case can be over-fitted to its closest bank member.

**What transfers and what does not.** The MEAN is recoverable without theta almost exactly
-- `||mu_r||^2` 8.617 (OT) against 8.718 (paired), ~1%. Only the covariance DIRECTIONS
degrade. The oracle buys the shape of the residual, essentially nothing of its systematic
offset.

**Confound when comparing an OT arm to a paired arm.** OT recovers ~57% of the paired
residual energy, so its self-consistent `w` comes out at 3.320 against 2.504. The two arms
therefore carry different noise strengths at the same nominal tempering; read the
comparison with that in mind rather than as a clean one-variable swap.

## Negative levers (do not re-try)

**Oracle metric-shape refit.** Refitting `ell`/`s_wave`/`s_scal` on exact theta-paired
residuals moves the participation ratio only 26.5/156 -> 28.1/140. The residual stays
strongly anisotropic in the best member of the Matern family fitted on the truth, so the
family cannot express the discrepancy's structure. This is the ceiling on what any
matching improvement can buy for whitening, and it retroactively motivates the low-rank
`Sigma_c`: that correction does work the metric provably cannot.

**Limited capacity as the explanation for Route A's conservatism.** An arm using Route A's
exact mixture head (133,640 density params) on our CNN encoder sharpens past both Route A
(width95 0.729) and the 3.79M-param bounded NSF (0.727) by epoch 25, peaks at ep150
(CRPS skill +0.2325) and then degrades for 650 epochs to +0.156 with IS skill -1.004 and
224/1500 degenerate posteriors -- i.e. to roughly vanilla NPE's calibration. Route A's
width does not come from its size.

**Recentring the w window.** `wpaired` keeps `Sigma_c = I` and moves the window onto the
theta-paired w (0.713), window [0.071, 7.13]. Result is indistinguishable from the
baseline (CRPS +0.179 vs +0.192, IS -0.337 vs -0.328, cov 0.871 vs 0.875). The *location*
of w is not a lever. Window *placement relative to the useful w* still is -- see below.

**The measurement model, for this dataset.** `make_datasets.py` generated every set with
`measurement_model: "off"`, which looked like a serious realism gap. Measured instead:
white noise in the real beats is 0.002-0.017 mmHg (2nd-difference MAD) against signal RMS
0.77-20.4 mmHg, i.e. 0.1-0.3%; two independent estimators disagree 3-6x, so what little is
in the spectral tail is residual smooth structure, not noise. `calibrate_lowpass` puts the
real harmonic roll-off close to *unfiltered* hifi (mean log-spectral distance 0.667
unfiltered vs 0.537 at the best grid point), and the best filter makes Pvp eight times
worse while helping the other three, with one shared catheter across channels. Every real
MAP/SBP/DBP is an integer. The real beats are clean, rounded, clinician-processed traces.
Adding the layer would move hifi away from them. `offset_cath` is additionally
unidentifiable (confounded with the true population means and with structural bias) and is
absorbed by `mu_r` anyway.

Consequence: `PR = 26/156` is **not** a benchmark artefact. The anisotropy is genuine
structural discrepancy, so the `I` in `Sigma_c = I + sum a_i u_i u_i^T` is genuinely
misspecified.

**Per-bin w at inference: the likelihood gain does not reach the posterior.** The
conditional noise model's dominant term is the per-bin SCALE (held-out log-lik +16.1 nats,
against +1.2 for the per-bin offset). The scale needs no retraining: training draws
log w over the window independent of theta and conditions on it, so the Bayes-optimal
conditional is the Gibbs posterior at whatever w is supplied, and plugging in w_b at
evaluation IS the x-dependent-scale noise model's target. Tested on four already-trained
arms, same weights and cases, only w changed (w_i = W_PER_SET[level] * s_b, anchored so
the harmonic mean reproduces the calibrated scalar -- harmonic because 1/w_global =
mean_b(1/w_b)):

| arm | CRPS | IS | cov |
|---|---|---|---|
| lr29full ep400 | +0.220 -> +0.230 | -0.104 -> -0.099 | 0.905 -> 0.905 |
| v2realcal ep400 | +0.192 -> +0.198 | -0.328 -> -0.343 | 0.876 -> 0.874 |
| bnsf400 real-pt | +0.214 -> +0.228 | +0.019 -> +0.003 | 0.925 -> 0.923 |
| bnsf800 real-pt | +0.220 -> +0.232 | -0.001 -> -0.022 | 0.923 -> 0.921 |

About +0.01 CRPS for about -0.02 IS, coverage flat -- the same sharpness-for-calibration
trade seen everywhere else, not a win. On hifi_v2strong it is worse (bnsf800 IS
-0.285 -> -0.353). The clamping caveat did materialise (34.6% / 41.9% of cases clamped on
the real-pt arms, whose window floors at 0.755) but the UNCLAMPED v2realcal arms show the
same pattern, so clamping is not hiding a win; nor is the flow failing to respond to w
(width moved 0.727 -> 0.709, coverage held). A 16-nat improvement in how well the noise
model describes the residual distribution is close to orthogonal to posterior quality.

Since the scale is the big term and it is obtainable free, and the offset term is 13x
smaller on the same measure, this argues against a bin-specific training run. The
`--correction` loader supports a per-bin offset (bin read off the observation, Sigma_c
global) and `--mu-scale-range` amortizes the offset MAGNITUDE over c ~ U[lo,hi] with
`mu = c * mu_hat_b`, both committed but used by no run. Revive only with a reason the
scale result does not already cover.

**Training dynamics: the hifi/lofi trajectory is invariant to learning rate, architecture
and capacity.** Hypothesis was that 980k sims at lr 1e-4 with 3.79M flow params forces an
over-long schedule, and that a higher lr with adaptive decay would land somewhere better
by epoch 400-800. Tested by plotting hifi CRPS against lofi CRPS parametrically along each
arm's epoch ladder, which removes "how far along" from the comparison:

| arm (lr, arch) | lofi | hifi |
|---|---|---|
| MDN ep100 (1e-3, mixture, 133k) | 0.359 | +0.225 |
| lr29full ep400 (1e-4, NSF, 3.79M) | 0.395 | +0.220 |
| MDN ep400 | 0.401 | +0.202 |
| MDN ep800 | **0.415** | **+0.168** |
| wpaired ep400 (1e-4, NSF) | **0.415** | **+0.179** |
| lr29full ep800 | 0.432 | +0.160 |
| wpaired ep800 | 0.442 | +0.129 |

At lofi 0.415 the MDN gives +0.168 and wpaired +0.179 -- within 0.011 on a 0.10 range,
across a 10x learning-rate difference, a different flow family and 28x fewer density
parameters. The arms walk one curve at different speeds; the MDN reaching ep800's position
by ep150 and then continuing down it is the same fact. So lr buys ITERATION SPEED, not
quality, and a higher lr with cosine decay is worth having for that reason alone -- every
question this session was gated on 13-19 hour runs.

What does move the curve is the metric's calibration source: the real-patient arms sit
about +0.06 higher in hifi at matched lofi (bnsf800 at lofi 0.427 reaches +0.220 where the
v2realcal family reaches about +0.160). That remains the only lever that shifts the curve
rather than sliding along it.

## Positive findings

**Low-rank `Sigma_c` works, full beats projected.** `lr29full` (rank 29, unprojected)
against its matched baseline -- same frozen v2realcal metric, same architecture, only
`Sigma_c` differs -- improves all three hifi-realistic metrics at once: CRPS skill
+0.192 -> +0.220, IS skill -0.328 -> -0.104, cov95 0.875 -> 0.905. `lr29proj` (projected)
gets +0.185 / -0.229 / 0.888. Fit on theta-paired residuals, so the deployable version
needs the same fit from NN or OT residuals.

**What controls hifi degradation is the metric's calibration source, not the flow and not
`Sigma_c`.** Delta(ep400 -> ep800) on hifi realistic, swept over six w values spanning both
families' windows:

| family | Delta CRPS | Delta IS | Delta cov |
|---|---|---|---|
| real-patient-calibrated (MAF and NSF alike) | +0.008 .. -0.004 | -0.002 .. -0.080 | ~0.000 .. -0.013 |
| v2realcal (incl. `lr29*`, `wpaired`) | -0.050 .. -0.076 | -0.359 .. -0.460 | -0.042 .. -0.058 |

The real-patient family is flat-to-improving on hifi while improving on lofi -- the
non-degradation property -- at **every** w in its window, so this is not an artefact of
evaluating near the window edge (the hypothesis the sweep was built to test, and refuted).
MAF (305k flow params) and NSF (3.79M) have near-identical slopes within each family and
wildly different slopes across them, so it is a property of the training target.

**Open anomaly.** The metric calibrated on *real patients* does not degrade on *hifi sims*,
while the metric calibrated on the hifi stand-ins does. That inverts "calibrate on what you
target" and is unexplained. Cheap discriminator: the two metrics' fitted parameters
(real-pt `ell=26.13, k_t=44, d_eff=180, w_hat=7.554`, window [0.755, 75.5]; v2realcal
`ell=30.86, k_t=38, d_eff=156, w_hat=1.863`, window [0.186, 18.63]) -- a larger `ell` would
suggest smoother whitening simply generalises better. Definitive test is a window-swap 2x2
(each metric under the other's window), two runs.

**The useful w is below the real-patient window's floor.** Within that family, IS skill and
coverage improve monotonically as w falls, and the best values sit at the lowest w testable
(w=0.8, at the 0.755 floor): CRPS +0.207, IS **+0.035**, cov **0.928** -- the first arm to
beat Route A (+0.199 / +0.009 / 0.881) on all three at once. The optimum is still falling at
the floor, so it is clipped rather than found.

**The discrepancy is strongly heteroscedastic in the operating point.** This is the largest
misspecification measured. Exact theta-paired residual, tercile contrast in `E||r||^2_M`
against per-observable permutation nulls (n=8832, d_eff=156, global w=0.713):

| stratifier | max/min | z | R^2 | implied w by tercile |
|---|---|---|---|---|
| `Prv max` (observable) | **7.50** | 95.0 | 0.061 | 2.75 / 0.89 / 0.37 |
| `Pap max` (observable) | 6.98 | 87.7 | 0.062 | 2.54 / 0.93 / 0.37 |
| `Pap mean` (observable) | 6.21 | 77.7 | 0.046 | 2.35 / 0.88 / 0.38 |
| `Rap` (theta) | 2.70 | 25.0 | -- | 1.21 / 0.87 / 0.45 |

Three things matter here. The **observable beats the hidden parameter** (7.50x vs 2.70x),
so an x-conditional noise model is not a compromise but an improvement, and needs no theta.
The shape rotates too, not just the scale: principal-subspace overlap between extreme
terciles falls below the finite-sample floor (two random halves of the same population) for
`Rap`, `Eap`, `Emax_LV`, though not for `Ras` or `Cas`. And the mean offset varies more than
itself -- between-tercile `||d mu||^2 = 17.0` against global `||mu_r||^2 = 8.72`.

Independent confirmation from per-case w: `sd(log w) = 1.584` against a chi^2 sampling floor
of 0.113, i.e. ~14x the variation pure sampling noise would give, 5th/95th percentiles 0.178
and 32.8.

`R^2` stays 0.02-0.13 across 20+ candidate observables (and 0.103 from all 24 theta with
quadratics), so the signal is **regime-level only**. Per-patient fits of `mu` and `Sigma`
are ruled out for a more basic reason: one observation gives one residual vector, so
`Sigma_i` is undefined and `mu_i = r_i` explains the whole residual as bias and collapses
the posterior. Pool at regime level; `s_b` must come from pooled `||r||^2` within a bin, not
from averaging per-case w, since `w_i` is heavily right-skewed (pooled 0.697 vs per-case
median 3.69).

**The w-conditioning is under-weighted, and it is a gain deficiency rather than a support
limit.** Measured on wpaired ep800 -- the only arm whose window ([0.0713, 7.13]) reaches
low w unclamped, and Sigma_c = I so the uncorrected Laplace curve applies directly -- over
a w grid matched between the two:

| w | Laplace width95 | flow width95 | flow/true |
|---|---|---|---|
| 0.08 | 0.918 | 0.695 | 0.757 |
| 0.60 | 0.792 | 0.647 | 0.817 |
| 1.033 | 0.755 | 0.634 | 0.839 |
| 7.0 | 0.617 | 0.596 | 0.966 |

True compression 1.488x, flow 1.167x; the shortfall grows smoothly from 3% at w=7 to 24%
at w=0.08. Two observations rule out a representational ceiling: the flow's width does not
plateau (it keeps widening to w=0.08), and the prior reference width is 0.950 while the
flow sits at 0.695, so a quarter of the range is unused. A bounded-spline support limit
would show saturation pressed against 0.950.

So the conditioner under-uses w. log w is a SCALAR, so a wider embedding is the wrong fix
-- 16 dims is already over-complete for a 1-D input. The plausible mechanism is routing:
w occupies 16 of 144 conditioning dims against 128 encoder features carrying nearly all
the variance, so the flow reaches most of its likelihood reduction without it. Hence
`--w-cond film`, a multiplicative gate that cannot be routed around. The rank-29
correction barely moves the Laplace target (1.472x vs 1.488x), so none of this depends on
the correction question.

## Conditional noise model: the design, and why

Target the x-conditional Gibbs posterior
`q(theta|x) ~ pi(theta) exp(-w(x)/2 ||phi(x) - phi(f(theta))||^2_{Sigma_c(x)^-1})`.
Everything varying with x is constant in theta and absorbed into the normaliser, so this
**is** exactly a Gibbs posterior. Conditioning the noise on `f(theta)` instead -- the only
thing one can actually sample from -- introduces a `|Sigma_c(f(theta))|^(-1/2)` factor that
multiplies the prior, which (a) breaks the Gibbs form, since the log-det enters with a `1/w`
relative weight so varying w is no longer pure tempering, and (b) down-weights
high-discrepancy regimes precisely because we admitted the simulator is worse there.
Determinant-normalising `Sigma_c` removes the term: *shape* in `Sigma_c(x)`, *scale* in
`w_eff`, Gibbs structure intact.

Per-bin table, cut on `Prv max` terciles: `(s_b, mu_b, {a_i, u_i}_b)` per bin, eigenvalues
kept above the Marchenko-Pastur edge `(1+sqrt(d/n_b))^2`, determinant-normalised, shrunk
toward the global estimate by one cross-validated weight. Shrinkage is load-bearing: three
bins of ~1000 against `d_eff` 156-180 will fit noise, and the resolvable rank falls as bins
narrow.

Training needs **no architecture change**: look the bin up from the sim's own observables,
set `w_eff = w * s_b`, condition the existing scalar conditioner on `log w_eff`. The flow
never sees `mu_b` or `Sigma_c^(b)` -- they are implicit in the data it trains on.

**Why end-to-end learning of the noise cannot work on the NLL.** For any fixed noise the
best achievable loss is `H(theta | x~)`; adding noise destroys information about theta and
so *raises* that floor. The optimum over learnable noise parameters is exactly zero noise.
More fundamentally the lofi sims contain no information about the sim-to-real gap, so no
objective computed on them can identify the noise model. Pinning the scale (fixed-trace
`Sigma_c`) removes the trivial collapse but not the misalignment: NLL then pushes noise into
the Jacobian's near-null space, where it costs least -- anti-conservative.

A data-grounded second term is required. Its gradient must reach **only** the noise
parameters (detached from NLL), otherwise the tug-of-war returns with `lambda` silently
setting the calibration. MMD or energy distance is preferable to a critic at this sample
size and avoids the adversarial instability this project has already hit with `G_rs`.

**Matching marginals is weaker than matching conditionals**, and the risk is not capacity:
unpaired matching cannot separate simulator discrepancy from a shift in the theta
population along directions where `f` is locally invertible -- the same theta-tangent
subspace NN matching projects out. That confound is structural for real patients, whose
theta are not drawn from our box prior, and absent for the hifi stand-ins, which are sims.
Within the constrained "offset plus low-rank Gaussian" class the gross
transport/scrambling failure is unavailable anyway: only the deterministic `mu(x)` can
relocate samples, and the stochastic part can only spread.

**OT instead of NN for matching: tested, no benefit.** The reasoning was that NN lets
every residual sit at its individual minimum and lets observations collapse onto shared
bank sims, so a mass-balanced coupling should be less biased; minimum-cost optimality
(Brenier: gradient of a convex function) also cannot permute arbitrarily, unlike a learned
map. Implemented as an injective min-cost bipartite matching on each observation's top-50
candidate graph (the m=1 capacity-constrained transport problem, which keeps the bank
large, unlike balanced OT against a bank subsampled to n_obs). Measured against the
theta-paired truth, 4000 observations, 250k bank:

| residual | E\|\|r\|\|^2 | vs truth | implied w | cos to truth | Pap contrast |
|---|---|---|---|---|---|
| truth | 220.37 | 1.000 | 0.708 | 1.000 | 6.220 |
| NN | 93.20 | 0.423 | 1.674 | 0.396 | 7.652 |
| OT | 93.43 | 0.424 | 1.670 | 0.396 | 7.646 |

Identical on every measure. The diagnostic explains it: only 129 of 4000 observations
shared a bank sim under NN, so with the bank ~60x the observation count the injectivity
constraint is essentially never binding and the joint optimum equals the individual
optima. Mass balance only helps when observations *compete* for the same bank points.

The corrected understanding: the 2.36x magnitude underestimate is **not** caused by
collisions, it is the projection -- minimum-cost matching still minimises, just jointly --
so every matching-by-proximity scheme inherits it, balanced or not. Do not revisit OT for
residual estimation.

What this does establish is the size of the oracle/deployable gap, which matters more than
the magnitude bias alone: `cos to truth = 0.396` means the matched residual points only
~40% along the true discrepancy, so a noise model fitted from it estimates a substantially
rotated object. Matching also inflates the heteroscedasticity contrast by ~23%
(6.22 -> 7.65 on `Pap mean` at matched sample size). Any deployable conditional noise model
carries all three distortions and there is currently no known way to remove them.

**Catheter-filter magnitude, for the record.** Applying `catheter_filter` post-hoc to the
existing hifi beats, the filter term is 30-80% of the structural RMS per channel depending
on `(fn, zeta)` and HR -- not negligible. But `calibrate_lowpass` puts the real spectra
closest to *unfiltered* hifi, so a perturbation that size would move the benchmark away
from the reals. Both results agree: do not add the layer.

## The Laplace width diagnostic: rho, and what it does and does not measure

> **Superseded in part.** This section's conclusion -- that the arms which degrade
> on hifi have overshot the Gibbs target -- did not survive a direct comparison
> against the gold SMC and against SBC. See *The overshoot reading does not
> survive* below. What stands is the ordering rho induces and its correlation with
> hifi IS; what falls is the interpretation of rho < 1 as over-sharpening.


Every score we had measures the flow against data. None of them answers whether the flow
has reached the Gibbs posterior it was *trained* to target, and that distinction carries
the whole interpretation of the hifi degradation:

- **(a)** the flow overshoots past the target -- the target is fine, the fit is not;
- **(b)** the target is itself too sharp for hifi -- the fit is fine, the target is not.

(a) and (b) have identical signatures in validation NLL, in lofi score, and in anything
else computed against the target, which is why "no likelihood-based rule can detect the
turn" (see *Non-findings*). Linearising the target breaks the tie. Near `theta_true`,

    A(w) = w J^T Sigma_c^-1 J + 12 I,    J = d phi(f(theta)) / d u,    width95 = 3.92 sd

with `12 = 1/Var(U[0,1])`, the box prior moment-matched. This uses the **lofi** simulator
-- the one the Gibbs target is defined with -- and the validation sims' own `theta`, so it
needs no labels and no hifi model. `J` costs `2 x n_params` solves per case: 2,880 calls
for 60 cases, 0 failed, under a minute on 48 workers, cached once. Per-epoch cost after
that is one flow sampling pass. `J` is metric-dependent, so a cache is valid only for the
metric that built it, and `train_gibbs_npe.py` refuses a mismatched one.

**Two measurement errors, both found after reporting a conclusion.** (1) The first pass
compared flow widths from 1,000 **hifi** cases against a Laplace built on 60 **lofi**
cases, and read hypothesis (a) off ratios 0.918 / 0.831 / 0.758.
`scripts/laplace_ladder.py` re-measures on the cache's own cases. (2) The re-measurement
was then summarised with a *mean* of per-parameter ratios on the informative subset, which
read "the arms bracket the target" and was reported as hypothesis (b). That summary is
dominated by two parameters. `scripts/laplace_estimators.py` prices all of it.

**Estimator sensitivity at `w = 1.033`, real-patient metric, target `width95` 0.7725.**
RoM = ratio of means, MoR = mean of per-parameter ratios, inf = the 13/24 parameters whose
target width is under 0.8x the matched prior.

| arm | RoM all | MoR all | RoM inf | MoR inf | **median inf** | hifi IS |
|---|---|---|---|---|---|---|
| bnsf800, Lipschitz 2.0 | 0.967 | 1.107 | 1.055 | 1.277 | **0.928** | -0.022 |
| bnsf800, no ceiling | 0.872 | 0.954 | 0.890 | 1.033 | **0.811** | -0.232 |
| bnsf1600, no ceiling | 0.795 | 0.851 | 0.766 | 0.880 | **0.682** | -0.819 |

**What is robust: the ordering.** Every estimator ranks the arms the same way, monotone
with hifi IS. That was never in doubt and is what makes the ratio useful as an instrument.

**What is not robust: where 1.0 falls** -- which is the entire (a)-vs-(b) question. Three
estimators put `lip800` above the target and two put it below. The "above" readings all
come from mean-of-ratios being inflated by **AVD (4.25) and Tmax_a (1.92)**, while the
other eleven informative parameters sit at 0.817-0.953. Per-parameter ratios are bounded
below by 0 and unbounded above, so a mean lets those two dominate. **Use the median**;
`train_gibbs_npe.py` now logs `ratio_inf_median` as the headline and keeps the mean
alongside.

**Anchored on the gold SMC: (a).** The gold campaign
(`smc_nestedsim_v5_gold`, 16 lofi_test cases at `w = 7.5539`) targets the exact same Gibbs
posterior, so it validates the Laplace's absolute level and supplies the calibration
constant that the estimator question could not settle.
`scripts/laplace_vs_gold_smc.py`, with a case-matched cache built via
`laplace_width.py --indices`:

- **The Laplace level is accurate to ~2%.** Pooled over the 9 cases with >= 20 final
  lineages: SMC 0.7010 against Laplace 0.7143, ratio of means 0.981; per case 0.87-1.07.
  The "worth 10-20%" caveat carried until now was too pessimistic.
- **The exact Gibbs posterior scores `median inf` 0.915** (9 clean cases) **to 0.937**
  (all 16). The Laplace overstates informative-parameter widths by ~8%, so **0.92, not
  1.0, is where a model that has reached the target sits.**

Matched comparison -- same 16 cases, same `w = 7.5539`, same estimator:

| model | `median inf` | hifi IS |
|---|---|---|
| **SMC, the exact Gibbs posterior** | **0.915 - 0.937** | -- |
| bnsf800, Lipschitz 2.0 | **0.943** | -0.022 |
| bnsf800, no ceiling | 0.839 | -0.232 |
| bnsf1600, no ceiling | 0.779 | -0.819 |

`lip800` is indistinguishable from the exact posterior; the other two are ~10% and ~16%
sharper, and hifi IS degrades monotonically with that excess sharpness. **The Gibbs target
is sound and the degradation is flows overshooting past it** -- hypothesis (a). The
Lipschitz ceiling is what holds `lip800` at the target.

Two limits on that. The SMC anchor is at `w = 7.5539` while the headline flow sweep was at
`w = 1.033`, and the ratio is `w`-dependent. And **no arm sits above the target**, so
"deliberately wider than Gibbs would be better still" is untested.

**The gold SMC also settles the estimator question outright.** Mean-of-ratios assigns the
*exact sampler* 2.13 (9 clean cases) to 3.01 (all 16), with cases 11 and 16 at 10.6 and
10.8. A statistic that scores ground truth at 3x cannot be used. Median only.

**Queued: SMC on hifi-realistic observations** (16 matched cases, `w = 1.033`,
`scripts/run_hifi_smc_parallel.sh`, behind the in-flight trainings). All of the above
establishes flow fidelity *on lofi*; the degradation lives on hifi, and `lip800` matching
the target's width on lofi does not imply its hifi posterior equals the Gibbs posterior on
hifi observations, which are off-manifold for a lofi-trained flow. The run forks the next
step: if the exact Gibbs posterior scores near `lip800`'s -0.022 on hifi, the target is the
binding constraint and further work on flow fidelity is wasted; if it scores much better,
there is headroom a better-fit flow can take. Note `hifi_v2_test` and `lofi_test` are
paired on the same theta, so every case is comparable against its lofi gold counterpart.

**AVD and Tmax_a are a caveat on the instrument itself.** Both are timing parameters, both
have tight Laplace targets (0.196, 0.408), and the flows are 2-4x wider than the target on
them. Either the local linearisation is a poor model there -- plausible, since a timing
shift moves waveform features rather than scaling them, so `d phi / d u` is only locally
meaningful -- or the flows genuinely fail on those two. Not resolved.

**The flow is narrower than the prior even where the data says little.** On the 11
uninformative parameters the flows give 0.902 / 0.857 / 0.813 against a true uniform
`width95` of 0.95. Related: the moment-matched Gaussian prior (`width95` 1.1316) was
expected to overstate the target by ~19% on those parameters; measured, the overstatement
is only 5% (target 0.997 vs 0.95), because they are partially informed rather than free.

**The Lipschitz ceiling keeps the flow wide**, which is the mechanism behind the -0.21 IS
it was known to be worth. Tightening it (*lowering* `--sn-ceiling`) is the direction the
ratio ordering points.

**The flow under-responds to `w`.** `median inf` is not yet measured across `w`, but the
all-parameter ratio for the Lipschitz arm crosses 1 inside the window: 0.967 at `w` 1.033,
1.022 at 7.55, 1.199 at 75.5, while the target moves 0.7725 -> 0.4590 and the flow only
0.747 -> 0.550. A single-`w` ratio is therefore not a property of an arm.

**Epoch ladder: the Lipschitz arm approaches Gibbs exactness from ABOVE and has not
arrived.** `MED inf` at the SMC's own `w = 7.5539` on the 16 gold cases, pinned to single
training trajectories (`laplace_ladder.py --ckpt-ts`):

| epoch | 100 | 200 | 300 | 400 | 500 | 600 | 700 | 800 | *SMC* |
|---|---|---|---|---|---|---|---|---|---|
| MED inf | 1.072 | 1.028 | 0.992 | 0.965 | 0.961 | 0.956 | 0.948 | 0.943 | *0.915-0.937* |

ep100-400 are `bnsf400`, ep500-800 are `bnsf800`: separate runs, same metric and
configuration. They **join smoothly at 400 -> 500 (0.965 -> 0.961)**, which cross-validates
the statistic across independent runs rather than only within one. The trajectory is
monotone, crosses the Laplace's nominal 1.0 near ep290, and at ep800 sits just above the
exact band -- roughly 1-3% wider than exact, entering the band around ep920 on the late
slope of ~0.005 per 100 epochs. So the best-scoring arm has **not** overshot; the arms that
degrade (0.839, 0.779) have.

**`--ckpt-ts` exists because the first version of this ladder was spliced.** The bnsf800
run directory holds three timestamps: only `20261110-141344` is complete (`last_epoch` 800,
`status` complete); `142121` and `143008` are killed relaunches still marked `running`,
each carrying ep500-700 snapshots. `resolve_gibbs_ckpt` returns the LAST directory holding
a requested snapshot, so an un-pinned ladder read ep500/600/700 off a killed relaunch and
ep800 off the real run, reporting a "trend" across three different trajectories. The ep800
numbers elsewhere in this section are unaffected, since only `141344` has an ep800.

**Open: which ratio is optimal is still inferred, not measured.** Checkpoints now exist at
1.072, 1.028, 0.992 and 0.965 -- genuinely wider than exact -- but hifi evals exist only at
ep400 of `bnsf400`, so hifi IS against `MED inf` can only be read at four well-separated
arms rather than along the ladder. Three hifi evals (`bnsf400` ep100/200/300) would give an
eight-point IS-vs-ratio curve and settle whether the optimum sits at exactness or above it.

**Caveats.** A local linearisation at the validation sims' true `theta`; the gold SMC puts
its absolute error at ~2% pooled and ~7% per case, far better than the 10-20% feared, but
the operating point is an empirical 0.92 rather than a derived 1.0. It measures width
only: right width with the wrong centre scores 1.0 -- which is exactly what the queued
hifi SMC probes.

## Bugs fixed

**`export_hifi_theta.py` row order.** `load_real_beats` iterates
`sorted(data_dir.glob("*.h5"))` -- lexicographic on filenames, so `sim_1000.h5` precedes
`sim_200.h5`. The exporter sorted indices numerically, so every row of
`hifi_v2_real3k_theta.npz` labelled the wrong beat. Caught by an alignment guard:
`corr(mean Pap, Rap)` was -0.010 where the guaranteed-aligned paired set gives +0.280.
After the fix, +0.255. Nothing was trained on it; it was diagnostic only. Commit `e73afb5`.

**`resolve_gibbs_ckpt` resolving to incomplete checkpoints.** Some runs have later
timestamped dirs holding a metric but no `flow_net.pt` (relaunches that died during the sim
load). Now skips dirs without a flow.

**`check_noise_consistency` never ran on the frozen-metric path.** It was called only
where the metric is ESTIMATED, so every `--metric-dir` run skipped it -- the lr29proj,
lr29full and wpaired arms, and both real-patient-calibrated runs. A correction fitted in a
different metric's phi (wrong d_eff, wrong U shape) would have gone uncaught until the
injected noise was silently wrong. Now runs on both paths; it passes at 1.4% relative
error for the d_eff 180 refit. No evidence any earlier run was actually wrong, but none
of them was verified.

**The rank-29 correction could not be reused across metrics.** `cor_r29_full.npz` holds
`U` as (156, 29) in the v2realcal metric's phi; the real-patient metric has d_eff 180, so
it will not load at all. Refitting at d_eff 180 (theta_paired_gate then build_correction,
both with `--ck` pointing at the real-patient checkpoint) gives rank **32**,
`a_i` in [3.73, 53.51], `||mu_r||^2 = 7.578`, self-consistent w 3.928, and theta-subspace
energy 35.5% against 35.3% at d_eff 156 -- the refit agrees with the original geometry.
A correction is tied to the metric that defined its phi; it is not a portable artifact.

## Non-findings worth recording

Early stopping cannot rescue the degrading families. Simulated on the real validation
curve: patience 10 stops at ep359, patience 20 at ep760, patience 30+ never, and the best
validation is ep798. Those stops ride on noise (ep600-800 drift 1.49 nats against a
per-epoch step sd of 0.207; 332 of 799 steps go up). Validation NLL and lofi score are both
monotone while hifi degrades, so no likelihood-based rule can detect the turn. Validation
NLL is also **not comparable across arms**, since each trains against a different noise
model and so a different target density.

## The overshoot reading does not survive: what the gold SMC actually says

`rho` was introduced as flow width over *Laplace* width, with the exact posterior's
position on that scale inferred separately from an SMC-vs-Laplace comparison. Reading
`rho < 1` as over-sharpening therefore chains two steps through a linearisation already
known to disagree with the sampler by 2-4x on AVD and Tmax_a. Replacing that chain with a
direct flow-vs-SMC comparison, on the 16 gold cases and the bit-identical noised
observations the gold campaign conditioned on, changes the conclusion.

**The widths are much closer to exact than `rho` suggested.** Median flow/SMC over the
informative parameters: c2 ep800 1.062, nolip ep400 1.041, ep800 1.031, ep1600 0.982. On
the `rho` scale nolip ep1600 reads 0.809 against an inferred exact band of 0.915-0.937 --
nearly 20% sharp. Measured against the sampler it is 1.8% *wider* than exact at the
median. The absolute level of the Laplace target is not reliable enough to carry that
inference.

**No arm is over-dispersed or over-confident by SBC.** 500 noised lofi cases, flow samples
only, no sampler in the loop. Outer-two-decile rank mass (0.200 if calibrated): c2 ep800
0.194, nolip ep400 0.200, ep800 0.186, ep1600 0.198; rank sds 0.2843-0.2892 against
0.2887. A too-sharp posterior pushes theta_true into the tails and drives outer mass well
above 0.2. Nothing does. nolip ep1600's six BH-surviving KS failures are a ~0.2 sigma
*location* bias on Rap, Emax_RV, Eap and tau, with outer mass at nominal -- a different
defect from the one `rho` was being read as.

**What is real is a per-case width error that SBC cannot see.** SBC averages over cases, so
a flow that is too sharp on some and too wide on others gives a uniform rank histogram
while being wrong on every individual patient. The across-case spread (p90-p10) of the
per-case width ratio, against a gold seed-to-seed and budget-x2 floor of 0.03-0.05:

| epoch | c2 spread | c2 worst case | nolip spread | nolip worst case |
|---|---|---|---|---|
| 100 | 0.278 | 1.055 | 0.229 | 1.037 |
| 400 | 0.110 | 1.020 | 0.152 | 0.950 |
| 800 | 0.120 | 1.004 | 0.118 | 0.759 |
| 1600 | -- | -- | 0.275 | 0.642 |

Both lineages improve to ~0.11 by ep300-400; c2 holds there to ep800 and its worst case
never drops below 1.004, while nolip's worst case falls monotonically to 0.642. The
failure is one-sided -- nolip's p90 stays at 1.03-1.11 throughout, so it never becomes too
wide, only too sharp on specific cases. Neither arm reaches the sampler floor, so both
carry real conditional miscalibration; the ceiling buys stability in it, not absence of it.
c2's median plateaus at 1.066, i.e. it stalls 6.6% wide rather than converging.

The per-case pattern is **shared between the arms** (Spearman +0.632 on the per-case
ratios): cases 6, 13, 0 and 9 are nolip's four sharpest *and* c2's four least-wide. So it
is a reproducible property of those cases that capacity amplifies, not per-case noise.
Those four also have among the *best* ancestral diversity in the gold set (50, 59, 85, 41
lineages), which rules out reference noise as the explanation.

## The unresolved contradiction: the flow outscores the exact posterior

> **Resolved.** The cause is the conditioning variable, not the sampler. See
> *Resolution: the flow conditions on x, the Gibbs posterior is defined on phi*
> below. The eliminations recorded here all stand; the particle-count hypothesis
> this section queues was also tested and is negative.


On noised lofi at the matching w the Gibbs posterior is the exact Bayes posterior for the
process that generated the data, so as a proper scoring rule CRPS cannot be beaten by any
other forecaster in expectation. It is beaten. Scored against theta_true on the 16 gold
cases, with paired jackknife se:

| arm | CRPS skill | IS skill | dCRPS vs SMC |
|---|---|---|---|
| SMC (exact) | +0.342 | +0.267 | -- |
| c2 ep800 | +0.335 | +0.273 | -0.007 +/- 0.014 |
| nolip ep400 | +0.338 | +0.278 | -0.004 +/- 0.012 |
| nolip ep800 | +0.397 | +0.327 | +0.055 +/- 0.014 |
| nolip ep1600 | +0.446 | +0.352 | **+0.104 +/- 0.017** |

Two arms land exactly on the sampler and two beat it, so it is not a blanket offset.
Dropping the four anomalous cases *shrinks* the gap to +0.084 +/- 0.018, so it is not a
selection artifact either.

Eliminated as explanations, each by direct measurement:

- **estimator bias** -- weight ESS is 373/384, the (1 - sum w^2) correction moves SMC CRPS
  by 0.0002, and thinning the flow to 25-384 draws under the fair estimator leaves its
  score flat;
- **phi mismatch** -- the trainer's `phi_from_z` and the SMC's `phi_raw` agree to 8e-07
  relative on the same noised observation;
- **noise covariance** -- mean ||dphi||^2 is 23.871 against the target d_eff/w = 23.829
  (ratio 1.0018), every wave block and scalar within 8%;
- **annealing stopped short** -- `w_achieved / w_target` is exactly 1.0000 on all 32 gold
  and x2 runs, all flagged converged;
- **simulator drift** -- phi of the SMC's forward model at theta_true reproduces the stored
  clean observation to ||dphi||^2 = 0.0000 on five cases;
- **prior mismatch** -- training theta are uniform on the box in unit coordinates, 0 of 24
  parameters rejecting at p < 1e-3, so the flow's implicit prior matches the SMC's.

Two false alarms along the way, both measurement errors on our side and neither real:
feeding raw SV to `phi_raw` where the SMC's loader passes `log SV` (the artifact stores
raw, `load_obs_artifact` takes the log, and `make_noised_obs` perturbs SV multiplicatively
so the noise is additive in log space), and reading the resulting normalise/unnormalise
round trip as a unit mismatch.

**The one axis never tested is particle count.** The budget-doubling check varied sweeps
(n_mcmc 300 -> 600) with `n_particles` at 384 in *both* arms, and ancestral diversity that
collapses during early annealing cannot be rebuilt by more sweeps -- the gold runs end with
a median of 30 surviving lineages of 384. The single 1200-particle run used 50 sweeps and
its two seeds disagree by +/-0.05 in CRPS skill, so it carries no power.

Queued: `run_particle_ladder.sh`, n_particles 1536 at the gold n_mcmc 300, cases 0 and 13
(flow much sharper than SMC, 0.769 and 0.751, on the best-diversity cases) and 8 and 12
(controls where the two agree, 1.015 and 0.982), everything else copied from the gold
settings so N is the only moving part. If the SMC's CRPS climbs toward the flow's and its
posteriors widen on 0 and 13 but not on the controls, the gold set was particle-limited and
every flow-vs-SMC number here needs recomputing against the new reference -- including the
hifi anchor, which has no seed replicates or budget check of its own. If all four are flat,
the contradiction is conceptual rather than numerical and needs a different line of attack.

## Resolution: the flow conditions on x, the Gibbs posterior is defined on phi

The amortization claim -- train NPE on sims noised at w and the Bayes-optimal conditional
is exactly the Gibbs posterior -- holds only when the network's conditioning variable is
phi. `noisy_obs` draws `randn(B, NW*k + 4)` = 180 numbers and maps them into wave space
through `Bn`, so the injected noise lies entirely inside span(Q): projected onto an
orthonormal basis for that span, the off-subspace fraction of `x_noised - x_clean` is
**1.04e-13**. The remaining ~628 wave dimensions carry theta with no noise added at all
(off-subspace signal/noise sd ratio 1.7e5, and identical ridge fits on clean and noised
features). Every run in this project uses `--cond-mode encoder`, i.e. conditions on all
809 dimensions, so its Bayes-optimal conditional is `p(theta | x_tilde)` -- strictly
sharper than the phi-Gibbs posterior wherever the discarded complement is informative.
That is why the encoder arms outscore the exact sampler without either being buggy, and
why they still pass SBC: they are correctly calibrated for a different, sharper target.

Three independent confirmations:

- **The phi-conditioned arm never beats the SMC.** `phicond400` (bounded-nsf, sn-ceiling
  2.0, bit-identical metric to the baseline -- a one-flag A/B against `bnsf400`) scores
  dCRPS -0.086 +/- 0.028 at ep200 and -0.078 +/- 0.028 at ep400 against the gold SMC,
  approaching from below. At matched ep400 the encoder twin sits at -0.004 +/- 0.012 and
  nolip ep1600 at +0.104 +/- 0.017.
- **The information gap is 2.64 nats.** Train NLL at ep400: phicond 28.92, encoder c2
  26.28, nolip (ceiling 10) 23.81. Same noise model, same target density, same
  architecture and ceiling for the first two, so the 2.64 is the conditioning alone --
  comparable to the 2.47 that the ceiling itself costs.
- **Particle count was never the issue.** The ladder at N=1536 (gold sweeps, everything
  else held) on case 0 lifted surviving lineages 85 -> 351 and moved the posterior less
  than reseeding does: width ratio 1.029 against the seed replicate's 1.035, CRPS skill
  +0.127 against gold +0.134, s1 +0.136 and budget-x2 +0.126. The flow sits at 0.750 and
  +0.329. The remaining ladder cases were cancelled as redundant.

**phi-conditioning is not a robustness lever, at least on this metric.** Evaluated across
all three levels at per-level w, `phicond400` is worse than its encoder twin nearly
everywhere (ep400, CRPS skill: lofi +0.375 vs +0.403, hifi +0.190 vs +0.214, strong +0.128
vs +0.142). The only win is strong IS (-0.170 vs -0.206) and it does not replicate at
ep200. Crucially the gap is the same size on lofi and hifi (0.028 and 0.024), so the
discarded information **transfers** rather than being lofi-manifold structure that misleads
under misspecification -- which kills the hypothesis that high-capacity arms degrade on
hifi by over-reading a lofi-specific channel. That degradation is still unexplained.

**The metric barely changes which directions phi keeps.** Principal angles between the
baseline (ell 26.13, k_t 44, d_eff 180) and hifi-calibrated (ell 30.86, k_t 38, d_eff 156)
retained subspaces are at most 0.48 degrees, overlap 1.0000: the hifi subspace is contained
in the baseline's, just truncated 24 dimensions earlier. So a hifi-calibrated phi discards
everything the real-calibrated one does plus 24 more. What the metric does change is the
Mahalanobis geometry within the subspace, w_hat, and hence the training window.

**w-conditioning works but under-responds, worst at the window edges.** Sweeping w with the
Laplace target (whose w-dependence is exact given J, unlike its absolute level):
flow/target rises monotonically from 1.039 at w=1.03 to 1.280 at w=75 for phicond400, and
1.015 to 1.225 for the encoder twin -- the flow contracts 24% where the target contracts
38%. Both are best matched around w = 2-7.5. The hifi deployment w of 1.033 sits in the
bottom 6.8% of the baseline window, where phicond reads 1.127 on MED_inf. phicond is wider
than the encoder arm at every w, which is the expected signature of conditioning on less.

**Two infrastructure repairs.** `refine_w_hifi.py` carried a stale `assert d_eff == 180`
from when only one metric existed (d_eff is a variable everywhere downstream), and its
`calib_w_sets` artifacts are gone from disk on both machines -- a past cleanup propagated
through the two-way results sync. `w_truth_anchored.py` replaces it, reading the test
manifest directly and simulating at theta_true through the SMC's own forward path; on the
baseline metric it brackets the known W_PER_SET entries (1.1197 / 0.9704 against 1.033;
0.6052 / 0.5245 against 0.565). Note the residual distribution is strongly right-skewed
(mean 160.8, median 28.0 on hifi_v2), so the mean needs several hundred cases to stabilise.

Also worth recording: `W_PER_SET` is a single global table anchored under the *baseline*
metric, and `eval_pretrained_lofihifi.py` applies it to every arm regardless of the metric
that arm trained under. The v2realcal and v2strongcal evaluations were therefore tempered
at 1.033/0.565 when their own metrics imply different values -- a second confound on top of
the sn-ceiling one already noted.

### Queued: does capacity help phi-conditioning, and does the hifi metric?

phi-conditioning is information-bounded: given phi, the Gibbs posterior *is* the
Bayes-optimal conditional, so the SMC is a hard ceiling and extra capacity can only move
the flow toward it -- there is no mechanism to overshoot, unlike the encoder arms.
`phicond400` is visibly limited (train NLL still falling 0.38/100ep, 0.078 below the SMC,
closing at 0.008 per 200 epochs), so both new runs use sn-ceiling 10.

- **A** `exp-gibbs-phicond-c10_nestedsim-lofi_cvdannsbi-bnsf800` -- real metric via
  `--metric-dir`, ceiling 10. Against `phicond400` this isolates the ceiling.
- **B** `exp-gibbs-v2realcal-phicond-c10_nestedsim-lofi_cvdannsbi-bnsf800` -- hifi metric,
  ceiling 10. Against A this isolates the metric.

Both from scratch, `--cond-mode phi --n-sims 980000 --max-epochs 800`. The window follows
each metric ([0.755, 75.5] for A, [0.186, 18.63] for B) because that is how each would be
deployed; B therefore also moves its deployment w from the 7th percentile of the window to
the 40th, and given the edge behaviour above that alone could produce a win. A post-hoc
w-sweep on B separates the two at no training cost.

Still owed: an SMC under the hifi-calibrated metric. Every SMC run to date uses the
baseline metric, so B currently has no exact reference to be judged against.

## The two metrics define the same target once w is re-anchored

The hifi-calibrated metric was built on the premise that calibrating against the level you
are scored on gives a better Gibbs posterior. Run to convergence under both metrics on the
same hifi_v2_test observations, each at its own truth-anchored w, it does not:

```
paired on all 16 cases (the hifi-metric campaign finished 2026-12-01)
                                       CRPS     skill      IS95    skill   cov95   width
A  real-cal metric  d_eff 180, w 1.033  0.1252   +0.221    0.8523  +0.119   0.945  0.7630
B  hifi-cal metric  d_eff 156, w 0.6286 0.1285   +0.201    0.8725  +0.098   0.948  0.7794
paired difference (B - A)   dCRPS +0.00323 +/- 0.00126 (2.6 sig)   dIS +0.0202 +/- 0.0349
```

At the interim n=11 this read 1.4 sigma; the five cases that finished last (9, 11, 13, 16,
20) favour A in four of five and it firms to **2.6 sigma**. So the targets do NOT simply
coincide -- but the gap is the size the temperature difference alone predicts. Truth
anchoring hands A the sharper w (1.033 against 0.6286), and B reads +0.163 at 0.6286
against +0.181 at w=1, i.e. its own truth-anchored temperature costs it ~0.018 -- against
an observed skill gap of 0.221 - 0.201 = 0.020. At matched w (below) B is ahead. The
informative structural number is the **width ratio of 1.0215**: the metric changed substantially -- ell 26.13 -> 30.86, 44 modes -> 38,
d_eff 180 -> 156 -- and re-anchoring w from 1.033 to 0.6286 put the posterior back within
1.5%. That is the truth-anchored w calibration working as its definition requires, since
`E||r||^2_M = d_eff/w` ties w to M and both sides move together.

Why the metrics are so nearly equivalent is visible in their spectra. Both are
trace-normalised to the same total (200.92 via `c = d_eff/tr`), so `||r||^2_M` is in
comparable units across them, and both truncate at the same condition number (~1e4). They
differ in *scale* -- `mean_resid_sq_M` 23.83 against real patients vs 83.75 against
hifi_v2, a 3.5x larger residual -- and barely in orientation (max principal angle 0.48
degrees, recorded above). Scale is exactly what w absorbs.

**The 6 extra modes the baseline keeps are not a free lunch.** They hold **0.022% of the
trace but 825 of 1586 = 52% of sum(1/lambda)**: half of A's total likelihood weight sits in
directions carrying one four-thousandth of the metric's variance. They are the
worst-conditioned and most poorly estimated part of an empirically bootstrapped kernel, and
the Gibbs likelihood amplifies each by `1/lambda` of 60-170. "More retained modes" is as
likely to hurt as help.

**Truth-anchoring is what removed the matched metric's advantage.** The hifi metric's real
benefit is that its *own fitted* w_hat is less wrong on hifi data: 1.8626 against a
truth-anchored 0.6286 is 3.0x over-sharp, where the baseline's 7.5539 against 0.981 is
7.7x. Hand both arms the truth-anchored w and that 2.6x asymmetry is designed out of the
experiment. The end-to-end comparison at each wing's own w_hat was specified
(`run_hifi_smc_fittedw.sh`) but not run.

**Importance reweighting cannot substitute for re-running.** The particles carry `r2_final`,
so `w_new = w_old * exp(-dw/2 * r2)` is exact -- but degenerate at these dw. Measured ESS
out of 384: arm A (1.033 -> 7.5539) **1.0 to 8.0**, median 2.3; arm B (0.6286 -> 1.8626)
1.5 to 97, median 19. A single jump has no mechanism to move particles, only to discard
them, and the targets differ by 7.3x and 3.0x in `E[r2] = d_eff/w`.

**Case 4 is misspecified, not under-sampled.** Its `r2` floor is 130 against every other
case's 0.7-19, and logZ -103 against -7 to -37. Any arm whose target implies
`E[r2] = d_eff/w` below 130 is asking for something the lofi simulator cannot produce for
that observation. It should be excluded from fitted-w comparisons on principle.

## The temperature, not the metric: matched-w comparison

Evaluating each arm at its own w convention makes the lofi axis meaningless. lofi_test
observations are clean `f(theta)`, so there is no misspecification to anchor against and
the convention is each metric's own w_hat -- 7.5539 for A, 1.8626 for B. On a well-specified
problem a sharper target is simply more informative about theta_true, so the arm handed the
larger w wins for no modelling reason. Sweeping A's lofi w at ep500 confirms it is pure w:

```
w          1.0     1.8626    3.0      5.0     7.5539
A lofi    +0.209   +0.246   +0.277   +0.311   +0.338      (B at its own 1.8626: +0.269)
```

At B's temperature A scores +0.246 against B's +0.269 -- the advantage does not merely
vanish, it **reverses**. Matching on raw w is the right matching because both metrics carry
the same normalised trace.

At matched w (ep500, 16 gold cases) B is ahead at every grid point on both axes:

```
hifi CRPS skill    w=1     w=2     w=4     w=8     w=16
A  real-cal      +0.166  +0.189  +0.201  +0.204  +0.202
B  hifi-cal      +0.181  +0.202  +0.212  +0.221  +0.217
B - A            +0.015  +0.013  +0.011  +0.017  +0.015
```

Stable at ~+0.014, and B's d_eff is *smaller*, so at equal w its likelihood sums 156
coordinates to A's 180 and its target is nominally the broader one -- it wins despite that.
But the paired per-case test is only **-1.1 sigma pooled** (dCRPS -0.00227 +/- 0.00205,
9/16 cases favour B), and the five w values are the same 16 cases re-scored, not five
independent confirmations. Direction, not proof.

This also reconciles the two results: truth-anchoring gives A the sharper temperature
(1.033 vs 0.6286), worth about +0.018 to B's score when removed (B reads +0.163 at 0.6286
and +0.181 at w=1), which almost exactly cancels B's intrinsic +0.015. Hence the null in
the first comparison.

**CRPS and IS95 want opposite temperatures, and CRPS is not a calibration metric.** Across
the same sweep, hifi CRPS skill climbs to a peak near w=8 while IS crosses zero by w=4 and
reaches -0.3 by w=16, with cov95 draining 0.943 -> 0.888 (A) and 0.951 -> 0.878 (B). Scored
against a point theta_true, CRPS rewards sharpness well past the calibrated temperature;
IS, which penalises the truth falling outside the interval, peaks at w~1 where the
truth-anchored values sit. Any ranking read off CRPS alone at a swept w is measuring
sharpness.

**The training w window matters for encoder arms and not, apparently, for phi arms.** A
window-only control (same real-cal metric, same ceiling 2, same encoder, ep500; only the
window differs) costs ~0.018 of hifi CRPS skill for a 2.52x downshift, consistently at every
w:

```
hifi CRPS skill             w=1     w=2     w=4     w=8     w=16
bnsf800   window [0.755, 75.5]   +0.195  +0.207  +0.203  +0.199  +0.197
w03to30   window [0.300, 30.0]   +0.182  +0.189  +0.187  +0.179  +0.172
```

Scaling that slope (~0.0195 per e-fold) to the 4.06x mismatch between the two metrics'
windows predicts ~0.027, about 40% of the 0.069 gap between the two *encoder* arms. The phi
arms carry the **identical** 4.06x window mismatch (the window is always w_hat/10 to
10*w_hat) yet separate by only 0.015, and show no crossover as the coverage advantage
reverses end to end -- at w=1 the grid point sits at the 6th percentile of A's window and
the 37th of B's, at w=16 at the 66th and the 97th, and the gap stays flat. That is what
explicit w-conditioning predicts: the population objective is a p(w)-weighted average of
per-w KL terms, each of which can be driven to zero independently, so the window reweights
emphasis rather than moving the argmin. The exception that survives is finite capacity
shared across w via the 16-dim embedding; no phi window control exists to bound it.

**The spectral-norm ceiling is the largest lever measured.** Same metric, same window, same
conditioning, same flow, both resumed from their own 400-epoch predecessor and read at
ep500 -- only `--sn-ceiling` differs:

```
ceiling 10 - ceiling 2    w=1     w=2     w=4     w=8     w=16
  dCRPS skill           +0.031  +0.025  +0.037  +0.046  +0.043    mean +0.036
  dIS95  skill          +0.009  -0.009  -0.024  -0.001  +0.006    mean -0.004
  dcov95                -0.008  -0.016  -0.016  -0.013  -0.013
  dwidth95              -0.050  -0.047  -0.045  -0.046  -0.043
```

+0.036 CRPS at unchanged IS and ~1.3pp of coverage is earned sharpness, not overclaiming.
And it is the same side channel: the ceiling-10 arm is the one that **exceeds** the exact
Gibbs target (+0.226 to +0.245 vs +0.221) while the ceiling-2 arm stays **below** it (+0.195
to +0.207). The constraint is capping how much of the noiseless 629-dim complement the
encoder can amplify. Tighten it and the model stays honest to the phi-defined target.

Unexplained: encoder + hifi-cal is the worst of the 2x2 (+0.161 to +0.171), ~0.069 below
encoder + real-cal, of which the window accounts for ~0.027. The naive side-channel account
predicts the reverse, since d_eff 156 leaves *more* noiseless dimensions (653 vs 629).

## Per-case w spans four orders of magnitude, and the scalar is its harmonic mean

`percase_w_theta.npz` (1000 benchmark cases, d_eff 156) holds the theta-paired per-case
`w_i = d_eff / ||r_i||^2_M`. The aggregate we temper everything at is
`d_eff / mean(r2)`, which is **exactly the harmonic mean** of those -- dominated by the
smallest values, i.e. by the cases the lofi simulator fits worst.

```
hifi_v2_test, n=1000        harm     geo      p5      p25     med     p75      p95   max/min
truth-anchored (theta)     0.3175  1.2266  0.0765  0.4702  1.4543  3.4055  12.5688   12,697
nearest-neighbour          0.6965  3.2089  0.1777  1.2398  3.6895  9.8192  32.8183
binned / per-bin w         1.0151  1.3568  0.5349  0.5349  1.2963  3.8025   3.8025
```

The scalar sits near the **30th percentile**: ~70% of cases are tempered softer than their
own truth-anchored w, some by a factor of ten, and this is systematic rather than noise.
The median case wants a target 4.6x sharper than it is given. Three consequences:

- The spread across reasonable summaries of the same distribution is a factor of ten (harm
  0.32, geo 1.23, med 1.45, arithmetic mean 3.29). Which one "the truth-anchored w" means
  is a choice, not a measurement, and the 0.98 / 1.03 / 1.12 disagreement recorded earlier
  for the baseline metric is this heavy tail, not an error.
- Per-bin w is nearly degenerate: three distinct values on the realistic level
  (p5 = p25 = 0.535, p75 = p95 = 3.80), spread a factor of 7 where the truth spans 164. It
  reproduces the aggregate while discarding the heterogeneity it exists to capture.
- NN is the truth distribution shifted right by a near-constant log offset (median 3.69 vs
  1.45, geo 3.21 vs 1.23, both ~2.6x). A constant multiplicative correction would fix the
  whole distribution, not just its mean -- a better outcome than the aggregate bias numbers
  alone suggested.

This also partly re-reads the common-w sweep: sharpening from 0.63 toward w = 2-4 moves
most cases **toward** their own correct temperature, so not all of the CRPS gain there is
unearned. Past w~4 the IS collapse says it stops being earned.

## The phi arms converge in NLL by ep800, but not to the Gibbs posterior

Fitting the val curves (A and B are the first runs in this project to log `val_nll`):

```
                asymptote   predicted ep800   left after ep800    tau
A  exponential    29.7387       29.7652         0.027 nats       162 ep
A  power law      29.2620       29.6861         0.424 nats
B  exponential    34.3738       34.3877         0.014 nats       155 ep
B  power law      34.1044       34.3378         0.233 nats
```

The measured slope decays geometrically (A -0.147 -> -0.098 -> -0.057 per 100ep over
ep400-660, implying tau ~209; B -0.091 -> -0.049 -> -0.016, tau ~115), consistent with the
exponential fit. The power law is not excluded and disagrees by ~0.4 nats about where the
floor is; 657 epochs cannot separate them.

**The exponential fit is rejected by its own extrapolation.** Both runs finished at ep800
*below* their fitted asymptotes -- A at 29.7201 against an asymptote of 29.7387 and a
predicted 29.7652, B at 34.3645 against 34.3738 and 34.3877 -- and both set a best within
their last ten epochs. A curve cannot pass its own asymptote, so the slower power-law
reading is the right one and these runs were still gaining NLL at the stop.

**And val NLL is not a proxy for hifi skill at all.** Over ep600 -> ep800 arm B's val
improved (34.4171 -> 34.3645) while its hifi CRPS skill *fell at every w* (w=1 +0.186 ->
+0.185, w=4 +0.213 -> +0.208). Its matched-w peak is ep600, not ep800. Arm A improved on
both. This also withdraws an in-session reading of B's ep500 -> ep600 move -- gaining at
low w while shedding its high-w lead -- as "settling onto the target": ep800 slips back at
every w, so that was a one-step wobble. The B - A matched-w gap narrows from ~0.014 at
ep500/600 to ~0.009 at ep800.

**But val NLL is the wrong convergence criterion.** At w=1, the only temperature with a
measured exact ceiling, A moves +0.00125/100ep (ep100-500) and +0.001/100ep (ep500-600)
against a 0.054 gap -- roughly 5,000 more epochs at a rate that is still falling. ep800
gives a converged optimiser, not a converged approximation of the Gibbs posterior. The
residual is amortization, not under-training, so letting these two run longer will not
settle whether phi arms converge to Gibbs.

**Capacity is contraindicated by the generalisation gap.** It widens monotonically and
dominates what is left of training:

```
              gap ep100   ep400    ep660     train rate    val rate    memorised
A real-cal      0.583     1.164    1.458    -0.151/100ep  -0.057/100ep    62%
B hifi-cal      0.471     0.916    1.153    -0.100/100ep  -0.016/100ep    84%
```

Final curves, all four arms (`plot_train_val_curves.py`): A train 28.323 / val 29.781, B
33.247 / 34.403, encoder bnsf lip train 24.500 (no val logged), encoder nolip train 15.986 /
val 17.563 at ep1600, gap 1.578 and still rising. The ~12-nat offset between nolip and
phicond A is the conditioning, not the optimisation.

**What the gap does and does not show.** Train NLL is computed on training pairs with
*fresh noise*; val on held-out pairs. The only difference is whether the model has seen that
(theta, x) pair, so the gap measures pair **recognition**, and noise augmentation does not
prevent it: w is log-uniform over a 100x range, and at the top of the window the implied
residual is `d_eff/w` = 2.4 against 238 at the bottom, small enough that phi nearly
identifies the sim. For the encoder arms the noise does not obscure identity at all, since
629 of 809 dimensions are noiseless.

A **separate** pathology is invisible in this gap and is a candidate for the irreducible
ceiling gap: theta is drawn once per sim and never resampled, so the posterior's shape is
learned from the training theta's lying in the likelihood-compatible region. Multiplying
arm A's 24 measured per-parameter posterior widths as fractions of the prior range gives
0.0020 of the prior box, i.e. **~1,900 of the 980,000 training theta inside a typical
posterior**. That biases train and held-out inputs alike, so it produces no gap -- it would
show as a floor on how close any flow gets to the exact posterior. It is linear in N (10x
sims -> ~19,000 per posterior), unlike the `P/N` parameter-counting bound, which at
P = 4.1M and N = 980k would put the asymptotic gap at 4.2 nats.

The sim bank is 986,150 entries and the runs use 980,000, so this is not a loading
question: more sims means generating them, at ~54 KB each (53 GB for the current bank, so
~430 GB for 8M). No scaling anchor exists -- the pre-phicond runs logged only `train_nll` --
so the exponent is unmeasured and a 4-point sweep at N = 125k/250k/500k/980k is the way to
get it.

## Resuming SMC upward: w becomes an axis instead of a campaign

The tempering ladder is parameterised directly in w (`history` column 0), so a completed
cloud is a valid SMC population at its own w and a run can continue from it rather than
restart from the prior. `smc_gibbs_nestedsim.py --resume-from` loads theta, weights,
`r2_final` and the adapted `lam`, skips the initial simulate batch entirely, and carries
`log_z` forward so the final value is the evidence from the prior to the new target.

The guard that makes it safe: the npz does not record which metric produced it, so main()
re-simulates `--resume-check` particles and compares to the stored `r2`. On case 0 of the
gold campaign this came back at **max relative |dr2| = 0.000e+00** -- bitwise agreement,
confirming metric, observation and solver settings all match. It aborts otherwise. The
source is opened read-only and the continuation writes to its own `--out-subdir`.

Why this matters beyond saving the first ~11 stages: a single campaign run up to w=16 passes
through every lower w on the way, so with per-stage particle snapshots it would yield the
exact Gibbs posterior at w = 2, 4, 8, 16 from one campaign instead of one campaign per w --
and through 7.5539, the baseline metric's fitted w_hat, for free. That is the measurement
the matched-w figures need: the SMC line on them is the exact posterior at w=1.033 only, so
at every other grid point it is a reference level with no bounding interpretation, and
whether an arm pulling back at high w is moving toward or away from the exact posterior is
currently undecidable. Snapshots are not yet implemented (the npz stores final particles
plus per-stage summaries only, ~70 KB per stage to add).
