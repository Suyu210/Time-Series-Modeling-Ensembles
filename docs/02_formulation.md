# Information, targets, and ensemble risk

## From observed history to a decision

Let $P_t>0$ be the close at trading day $t$, and let $\mathcal F_t$ denote the information actually available after that close. A forecast made then must be measurable with respect to $\mathcal F_t$. This requirement applies to the entire fitted rule: its features, parameters, normalization statistics, selected configuration, and routing weights.

Write $x_t$ for a vector of observed market fields and backward-looking indicators. A tree model receives $x_t$; a sequence model receives $X_t=(x_{t-L+1},\ldots,x_t)$, with $L=20$ in the baseline. Both target day $t+1$. In prediction tables, `date` denotes the target date; `feature_date` and `sequence_end_date` identify the observed-history boundary. Dates in the input market table denote observation dates.

```mermaid
flowchart TD
    A["Analyst compares next-day forecasts"] --> B["Information available after close t"]
    B --> C["Latest known price P_t"]
    B --> D["Historical features or L-day window"]
    C --> E["Direct price or relative-change target"]
    D --> E
    E --> F["Restricted model families and losses"]
    F --> G["Expert predictions and joint errors"]
    G --> H["Static weights or observed-state routing"]
    H --> I["Chronological evaluation against simple baselines"]
    J["Finite samples and distribution shift"] --> F
    J --> H
    I --> K["Bounded empirical conclusions"]
```

The diagram describes the intended one-step problem. The archived ARIMA and Prophet experiments instead fix a forecast origin at the start of each validation/test block and predict the whole block. Matching target dates does not make their information sets equal to those of daily observed-history forecasts.

## The loss defines the statistical object

For a fixed evaluation distribution $Q$, a target $Y$, and loss $\ell$, define

$$
\mathcal R_Q(f)=\mathbb E_Q[\ell(Y,f(X))].
$$

Under squared loss and finite second moments, $m(X)=\mathbb E[Y\mid X]$ satisfies

$$
\mathbb E[(Y-f(X))^2]
=\mathbb E[(Y-m(X))^2]+\mathbb E[(m(X)-f(X))^2].
$$

The cross term vanishes because $\mathbb E[Y-m(X)\mid X]=0$. The first term is uncertainty left by the available features; the second measures how well the rule approximates their conditional mean. The project does not estimate a reliable numerical decomposition of these two terms.

Absolute loss instead targets a conditional median. Equal-cost direction classification targets whether the conditional probability of an increase exceeds one half. An idealized one-period long/cash decision based only on expected return targets whether the conditional mean *simple return* is positive. These criteria need not select the same forecast. For example, a 60% chance of gaining 1% and a 40% chance of losing 3% give an upward majority but a negative expected return. This distinction follows the standard framework of matching point forecasts to scoring functions; see [Gneiting, *Making and Evaluating Point Forecasts*](https://arxiv.org/abs/0912.0902).

## Separating the known level from the unknown change

The direct target is $Y_{t+1}=P_{t+1}$. The alternative deep-model target is

$$
r_{t+1}=\log(P_{t+1}/P_t),\qquad
\hat P_{t+1}=P_t\exp(\hat r_{t+1}).
$$

For positive prices, this transformation is invertible given $P_t$. It adds no information. It changes the representation and the loss that the finite model learns. The latest observed price supplies the level directly, reducing the need to relearn that level from older target values.

For any common scale factor $c>0$,

$$
\log(cP_{t+1}/cP_t)=\log(P_{t+1}/P_t).
$$

Thus the *target* is scale-invariant. The full predictor is not proved scale-equivariant: its inputs still include absolute OHLC prices, estimated traded amount, and a calendar-day index. Nor does the transformation prove that the return process is stationary or predictable.

The mean-value theorem gives, for some $\xi$ between $r$ and $\hat r$,

$$
P_{t+1}-\hat P_{t+1}=P_te^{\xi}(r-\hat r).
$$

For small return errors, price squared error is approximately $P_{t+1}^2(r-\hat r)^2$. Price MSE and return MSE therefore weight relative errors differently. Improvement after the change cannot be attributed solely to removing nonstationarity.

There is also a statistical mismatch: assuming $P_t$ is included in $X_t$ and the required expectations exist,

$$
\mathbb E[P_{t+1}\mid X_t]
=P_t\mathbb E[e^{r_{t+1}}\mid X_t]
\ne P_t e^{\mathbb E[r_{t+1}\mid X_t]}
$$

in general. The code reconstructs the exponential of a point log-return forecast; it does not estimate a conditional return distribution or apply a variance correction.

## A strong simple reference

The daily no-change prediction is $\hat P_{t+1}=P_t$, equivalently $\hat r_{t+1}=0$. If $R_{t+1}=P_{t+1}/P_t-1$ has conditional mean zero given $\mathcal F_t$, then $\mathbb E[P_{t+1}\mid\mathcal F_t]=P_t$. Under finite second moments, no-change is then optimal for price squared loss. Zero mean *log* return alone does not imply this statement.

The conditional-mean assumption is not asserted for NVDA. It explains why a no-training baseline is a meaningful test of incremental information. The standard naive forecast is described in [Hyndman and Athanasopoulos, *Some simple forecasting methods*](https://otexts.com/fpp3/simple-methods.html). In the archive, most of the deep models' large improvement over direct price regression disappears when measured against daily no-change; the remaining differences are small and have no significance claim.

## Why more history need not lower future risk

Increasing the training window changes both sample size and training distribution. Let $P$ denote a training distribution and $Q$ a future evaluation distribution. For a fixed function class $\mathcal H$, write

$$
\Delta(P,Q)=\sup_{f\in\mathcal H}|\mathcal R_P(f)-\mathcal R_Q(f)|.
$$

If these risks are finite and the relevant minimizers exist, then

$$
\mathcal R_Q(\hat f)-\inf_{f\in\mathcal H}\mathcal R_Q(f)
\le \left[\mathcal R_P(\hat f)-\inf_{f\in\mathcal H}\mathcal R_P(f)\right]
+2\Delta(P,Q).
$$

Adding and subtracting training-distribution risks yields this comparison. More observations may reduce the bracketed estimation/optimization term while older observations change the discrepancy term. The formula is an interpretation, not a computable project guarantee: the relevant distributions and discrepancy are unknown, and dependent observations do not supply an independent-sample concentration bound automatically.

## Combining errors rather than model labels

For $K$ price forecasts, define $e_i=P_{t+1}-\hat P^{(i)}_{t+1}$ and simplex weights

$$
\Delta_K=\{w\in\mathbb R^K:w_i\ge0,\ \mathbf 1^\top w=1\}.
$$

For a fixed $w$, ensemble error is $w^\top e$. With finite second moments,

$$
\mathbb E[(w^\top e)^2]=w^\top Mw,
\qquad M=\mathbb E[ee^\top]=\Sigma+bb^\top,
$$

where $b=\mathbb E[e]$ and $\Sigma=\operatorname{Cov}(e)$. The risk includes joint bias and correlated error, not only each model's individual MAE. Different architectures need not produce useful error diversity.

Let $Z_t$ be an observed scenario description. A conditional weight rule has risk $w(z)^\top M(z)w(z)$, where $M(z)=\mathbb E[ee^\top\mid Z_t=z]$. An oracle that knows these conditional matrices can choose at least as well as the best fixed weights, subject to integrability and measurable selection. An estimated or hand-designed router has no such guarantee. The implemented router uses inverse validation MAE plus heuristic bonuses and penalties; it does **not** estimate $M(z)$ and solve a quadratic program.

The named trend-residual aggregator uses a Prophet prediction $T$ as an anchor and computes

$$
T+\sum_i w_i(\hat P_i-T)=\sum_i w_i\hat P_i
\quad\text{when }\sum_iw_i=1.
$$

This is exactly a weighted price average for fixed weights. No independent residual predictor is trained. The anchor affects scenario descriptors and the interpretation of contributions, but the residual notation does not create a second learned model.

All identities in this document are standard mathematical reasoning. The [methods](03_methods.md) and [evaluation](04_evaluation.md) distinguish what the implementation computes from what an idealized interpretation would require.
