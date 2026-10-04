# Further mathematical interpretation and open questions

The results raise questions beyond the fitted models: why deterministic indicators can still help, when more history is useful, and how much a conditional ensemble could gain. The following standard identities make those questions precise. Their assumptions also show what further measurements an experiment would need.

## Features can improve representation without adding information

Let $H_t$ denote the complete observed market history and $X_t=\phi(H_t)$ a deterministic feature map. Then

```math
\sigma(X_t)\subseteq\sigma(H_t).
```
Moving averages, RSI, and MACD cannot add information to the complete history. They can nevertheless make a relation easier for a restricted model class to represent or estimate. Moreover, the comparison baseline matters: an indicator whose internal state summarizes more than 20 days may add historical information relative to a raw 20-day input window. It still adds no information relative to the full history from which it was computed.

This distinction prevents two opposite mistakes: treating technical indicators as new external evidence, or assuming a deterministic transformation can never help finite-sample prediction. PCA likewise changes representation; retaining large input variance is not the same as retaining the direction most informative about tomorrow's target.

## An approximate empirical-risk comparison for a history window

Fix a function class $\mathcal H$. Let $\widehat{\mathcal R}_W$ be empirical risk on a training window, $\mathcal R_W$ its reference-distribution risk, and $\mathcal R_T$ the target-distribution risk. Suppose the following suprema are finite:

```math
\delta_W=\sup_{f\in\mathcal H}|\mathcal R_T(f)-\mathcal R_W(f)|,
\qquad
\epsilon_W=\sup_{f\in\mathcal H}|\widehat{\mathcal R}_W(f)-\mathcal R_W(f)|.
```
Suppose the learned rule belongs to this class and is an $\eta_W$-approximate empirical minimizer:

```math
\widehat{\mathcal R}_W(\hat f)
\le\inf_{f\in\mathcal H}\widehat{\mathcal R}_W(f)+\eta_W.
```
Successively replacing target risk by window risk, window risk by empirical risk, applying approximate minimization, and reversing the replacements gives

```math
\mathcal R_T(\hat f)-\inf_{f\in\mathcal H}\mathcal R_T(f)
\le2\delta_W+2\epsilon_W+\eta_W.
```
The terms describe distribution mismatch, empirical estimation error, and optimization error. This inequality does not prove that any particular neural training procedure satisfies a useful small $\eta_W$, or that these suprema are small or estimable. No bound for dependent nonstationary stock observations is established here. It explains why enlarging a window can create competing effects rather than an automatic improvement.

## Conditional oracle versus a fitted router

With the joint error matrix $M(z)=\mathbb E[ee^\top\mid Z=z]$ and simplex $\Delta_K$, appropriate integrability and measurable-minimizer conditions imply

```math
\mathbb E\!\left[\min_{w\in\Delta_K}w^\top M(Z)w\right]
\le\min_{w\in\Delta_K}\mathbb E[w^\top M(Z)w].
```
Every fixed rule is available to the conditional oracle, which proves the comparison. Equality is possible if all scenarios share optimal weights. With only 37 calibration days divided among scenarios and six experts, estimation of conditional joint errors can itself be difficult. The implemented heuristic neither knows $M(z)$ nor achieves this oracle guarantee.

For two unbiased experts with common error variance $\sigma^2$ and correlation $\rho$, the equal-weight error variance is $\sigma^2(1+\rho)/2$. This special example illustrates error complementarity. The assumptions are not an estimated description of the six archived models.

## How strongly should a conditional rule depart from static weights?

A proposed future rule is

```math
w_\lambda(z)=(1-\lambda)w_0+\lambda w_s(z),\qquad 0\le\lambda\le1,
```
where $w_0$ is a static simplex weight vector and $w_s(z)$ is a scenario recommendation. For $d=w_s-w_0$ and a fixed conditional second-moment matrix $M$,

```math
w_\lambda^\top Mw_\lambda
=w_0^\top Mw_0+2\lambda d^\top Mw_0+\lambda^2d^\top Md.
```
Since $M$ is positive semidefinite, the last coefficient is nonnegative. A negative linear term can justify a small move in that direction under the assumed matrix; a larger move can erase the gain. This motivates calibrating routing strength from legitimate earlier evidence. It is not the exact formula of the current bonus/penalty router, and no such $\lambda$ calibration has been implemented.

## Added information and the ideal Bayes risk

For nested information sets $\mathcal F_t\subseteq\mathcal G_t$ and a square-integrable target $Y$, conditional-expectation projection gives

```math
\mathbb E[\mathrm{Var}(Y\mid\mathcal G_t)]
\le\mathbb E[\mathrm{Var}(Y\mid\mathcal F_t)].
```
The richer-information predictor can always ignore the additional information. The inequality can be equality if the new information carries no additional conditional mean signal. It compares ideal squared-loss predictors under a fixed distribution, not finite-sample algorithms. No multimodal improvement is established by this identity.

The experimental question is whether correctly timestamped event or text features contain predictive information beyond prices, enough to compensate for their acquisition noise and estimation cost. The [research scope](coverage.md) describes the proposed path from event features to routing; it has not yet been implemented.
