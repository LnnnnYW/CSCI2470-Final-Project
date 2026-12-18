# Study guide: explaining the integrated MultiFlow project

## 1. What is the prediction target?
Given the observed control state of a cell context and an intervention learned in other contexts, generate a population of paired post-intervention RNA and ATAC profiles. Destructive assays do not provide the same cell before and after, so we compare distributions, not cell-by-cell errors. In the synthetic experiment, data are drawn from shared and modality-specific factors. Measured PBMC has no active perturbations; its distinct task is within-cluster paired population generation.

## 2. Why two autoencoders?
RNA is continuous log-count data and ATAC is binary. Separate encoders reduce each to a standardized latent representation. RNA decoder training uses MSE; ATAC decoder uses BCE with logits and the final probabilities are sampled. Fit AEs on training contexts only. Held-out controls can condition generation but do not train the models.

## 3. What is conditional flow matching?
Sample a source z0 and data latent z1, then sample t uniformly. Straight interpolation zt=(1-t)z0+t z1 has velocity z1-z0. Learn a neural velocity v(zt,t,q) using squared error against that velocity. The conditioning q contains both mean encoded control vectors and the intervention one-hot. At generation, start from fresh Gaussian noise and numerically integrate the learned joint velocity to time 1. No ODE solver is used in training. Heun uses the average of current and predicted-next velocities.

## 4. How are the designs different?
No fusion: each velocity sees only its own evolving latent (both receive the same condition). Concat: concatenate hidden vectors and use a learned residual mix. Attention: project four tokens per modality, compute multihead cross-attention in both directions and add residual+layer norm. Parameters differ; not an equal-parameter test. Independent noise and identical noise are separate design choices.

## 5. What does rho mean?
Draw g and e independently from N(0,I_d), set z0_R=g, z0_A=rho*g+sqrt(1-rho^2)*e. Marginal variances remain 1 while corresponding source coordinates have correlation rho. Joint covariance eigenvalues are 1+rho and 1-rho. For rho<1 the source is full rank; rho=1 is singular (rank d rather than 2d). Ideal regular invertible deterministic flows cannot create full-dimensional latent support from a singular source. Discrete integration/decoding, especially stochastic ATAC, qualifies the argument. This may help explain but cannot prove the empirical outcome.

## 6. Why several baselines and metrics?
No change uses held-out controls, predicts delta=0 (PCC undefined). Nearest context resamples matched active profiles from the closest training control context; preserves the source's paired empirical distribution, not the target's context adaptation. Conditional MLP predicts feature means/probabilities; independent residual and Bernoulli draws do not model paired covariance. MMD^2 compares joint distributions, delta correlation measures mean-response pattern, delta MSE measures magnitude, covariance RMSE measures pairwise cross-modal association on a standardized scale. A good mean predictor can be a poor joint generator.

## 7. How is leakage prevented?
Hold out all 800 cells of one context, train on other five. Use its 200 controls only at inference and to define delta. Never fit on active held-out cells. Training-size subsets use nested samples from each training group; test sets and evaluation scales remain fixed. Boundary contexts test harder ordered-context extrapolation, but held-out controls are still available.

## 8. What should you be able to explain?
- Read the results tables in the report and explain the strongest baseline for each metric.
- Identify whether full-rank partial correlation is helpful or harmful; do not assume monotonicity.
- Contrast mean prediction with covariance recovery. Why can a simple MLP have high PCC but poor covariance?
- Discuss why a higher-dimensional code can be harder to transport, and why additional samples need not monotonically improve all metrics.
- Interpret SD as variation across model seeds and held-out contexts, not independent DGP replicates.
- Explain why simulated perturbation prediction and within-cluster real PBMC generation do not establish real biological perturbation prediction; edge contexts may differ in difficulty.

## 9. What does the measured PBMC experiment add?
The paired 10x RNA and ATAC are from the same nuclei. Select 6,000 barcodes and split 4,800/1,200, select variable genes and peaks on train only. Train PCA and K-means on train RNA and assign test using frozen transforms. Condition on the four pseudo-clusters; these are not annotated cell types or perturbation conditions. Compare means (not delta means), marginal/joint MMD and cross-modal covariance.

## 10. Why compare paired and shuffled resampling?
Paired resampling draws the same row of RNA and ATAC from train; shuffled resampling permutes the sampled ATAC rows, leaving the two marginals exactly unchanged. Marginal PCC and MMD are identical, but pairing is disrupted. Joint MMD may respond little when dependence contributes weak signal; covariance entry PCC and covariance magnitude ratio help. RMSE can favor shrinkage toward zero in noisy high-dimensional covariance. A norm ratio close to one does not ensure matching entries. Read Table 8 and explain the result. The conditional MLP is a marginal model; the no-fusion shared source is not necessarily independent. Real PBMC sample size sensitivity fixes the learned full-training features/clusters; only generator fitting size changes. Real-data findings do not validate biological perturbation response prediction.
