# From model assumptions to implemented algorithms

The six models approach the same observed series with different assumptions. ARIMA and Prophet extrapolate time structure; the tree models relate tomorrow's close to a snapshot of historical features; LSTM and Transformer summarize a 20-day window. Their failures help motivate the target comparison and the later combination of predictions. The sections below connect each assumption to the algorithm actually run, its diagnostics, and the conditions under which its result can be compared with the others.

## Historical information as features

The [data contract](../data/README.md) starts with daily OHLC prices, adjusted close, volume, and estimated traded amount. The tabular and sequence models add `day_index` and twelve indicators. For close $P_t$ and simple return $R_t=P_t/P_{t-1}-1$:

| Feature | Exact construction or convention | Intended structure |
|---|---|---|
| `return_1d` | $R_t$ | Latest relative change |
| `ma_5`, `ma_10`, `ma_20` | Mean of the last 5, 10, or 20 closes, including day $t$ | Local price level |
| `volatility_20` | Sample standard deviation of the last 20 simple returns | Recent variation, not a volatility forecast |
| `rsi_14` | $100-100/(1+\bar g/\bar l)$, using simple rolling means of positive/negative close differences | Relative recent upward/downward movement |
| Bollinger middle/upper/lower | 20-day mean and that mean plus/minus twice the sample close standard deviation | Price relative to a rolling band |
| MACD/signal/histogram | EMA(12) minus EMA(26), EMA(9) of that difference, and their difference | Differences between time scales |

EMAs use `adjust=False` and require their stated warm-up length. RSI returns 100 if average loss is zero and average gain is positive, and 50 if both are zero. Indicator warm-up missing values remain in the processed table; supervised sample builders discard rows/windows whose required inputs are missing. No future fill or interpolation supplies them. All of these features are functions of past prices; none establishes a causal or profitable trading rule. See [indicator implementation](../src/stock_predictor/phase_01_data_preparation/features/indicators.py).

## Statistical structure: ARIMA and Prophet

For the lag operator $B$, ARIMA has the form

```math
\phi(B)(1-B)^dP_t=c+\theta(B)\varepsilon_t.
```
The differencing order $d$ controls the level transformation; $p$ and $q$ control autoregressive and moving-average orders. The code records an Augmented Dickey–Fuller diagnostic on training closes, but selects the order by validation MSE. Its default grid is $p=0,\ldots,3$, $d=0,1$, and $q=0,1,2$, excluding $(0,0,0)$: 23 candidates. AIC/BIC are logged rather than used as the selection criterion. Stationarity and invertibility enforcement are disabled during numerical fitting, so the ADF label is not a proof of model validity. See the [implementation](../src/stock_predictor/phase_02_statistical_models/models.py) and [statsmodels ARIMA reference](https://www.statsmodels.org/stable/generated/statsmodels.tsa.arima.model.ARIMA.html).

The [recorded ADF diagnostics](../reports/tables/historical_adf_diagnostics.csv) include the statistic, p-value, selected lag, and number of observations for both history lengths. They describe the training series used in each run, alongside the separate validation-based order selection.

Each candidate is fitted to training closes and predicts the full validation block. The selected order is refitted on training plus validation closes and predicts the full test block. It is not updated with newly observed test closes. If every candidate fails, an explicitly named `arima_fallback` uses the last observed value; this fallback is not an ARIMA fit.

Prophet represents a series through trend and seasonal components. This project fits trend with weekly seasonality; yearly and daily seasonality are disabled. It supplies no holiday or earnings-event table and sets `uncertainty_samples=0`, so it does not produce an evaluated uncertainty forecast. The library supports additional components, but those capabilities should not be attributed to this implementation; see [Prophet component documentation](https://facebook.github.io/prophet/docs/seasonality,_holiday_effects,_and_regressors.html).

Prophet follows the same train/validation and train-plus-validation/test block protocol. Its diagnostic output exposes full `yhat`, trend, and available seasonal components. P5 uses the full Prophet prediction as an anchor, not just its trend component. On import or fitting failure, `prophet_additive_fallback` fits an ordinary least-squares intercept, linear calendar trend, and weekly sine/cosine pair. That fallback is labeled distinctly because it is not Prophet.

## Nonlinear snapshots: Random Forest and XGBoost

Both tree methods map the feature vector observed at day $t$ to close at day $t+1$. Their parameters are selected by validation MSE and then refitted on training plus validation samples. Test inputs advance each day using observed history; parameters are not refitted daily.

Random Forest averages regression-tree predictions. Under squared-error leaves, each leaf predicts an average of training responses, and the forest prediction lies within the training-response range. This helps explain its interpolation behavior and motivates scrutiny when a later price exceeds historical levels. It does not prove the cause of every underprediction. The actual code uses bootstrapped samples but leaves `max_features` at the regressor default of 1.0; it does **not** impose random feature subsets at each split. The grid comprises 100/200 trees, depth 3/unlimited, and minimum leaf size 1/3, for eight candidates. It uses `random_state=42` and `n_jobs=1`. See [source](../src/stock_predictor/phase_03_machine_learning/models.py) and [RandomForestRegressor documentation](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestRegressor.html).

XGBoost forms an additive tree model, conventionally written $f_B(x)=f_0(x)+\sum_{b=1}^B\eta h_b(x)$, using successive loss-based corrections and regularization. The project uses squared-error regression, 80/160 trees, depth 2/3, learning rate 0.03/0.07, and 0.9 row and feature subsampling. This is another eight-candidate grid, with one CPU worker. Boosting differs from independently averaged trees, but that difference does not by itself prove superior extrapolation or explain a score difference. The method is credited to [Chen and Guestrin, *XGBoost: A Scalable Tree Boosting System*](https://arxiv.org/abs/1603.02754). An explicit `xgboost_fallback` uses scikit-learn GradientBoostingRegressor if native fitting is unavailable.

Both methods output feature importance and parameter-search tables. Importance describes the fitted model's allocation of splits/fit, not causal importance or a stable economic mechanism.

### What PCA says about the feature space

The code standardizes training features and fits PCA on them alone. It records eigenvalue-based explained-variance fractions and their cumulative sum, with at most `min(training_rows, feature_count)` components. High explained variance indicates redundant directions in the input representation; it does not establish predictive usefulness. Neither tree nor deep model uses the PCA coordinates by default. This retains the interpretable original features and avoids asserting a dimensionality-reduction benefit that was not tested. See [PCA reference](https://scikit-learn.org/stable/modules/generated/sklearn.decomposition.PCA.html).

## Learning within a historical window

For a target on day $t+1$, the deep models receive the preceding $L=20$ feature vectors through day $t$. Windows are assigned to train/validation/test by target date. A test window can include earlier test observations because those observations are available at its daily forecast origin. It cannot include the target-day row.

Feature means and standard deviations are fitted only on flattened *training windows*. Consequently, an observation appearing in several overlapping training windows contributes several times to those statistics. The target scaler is also fitted on training targets alone. The original chronological split is never randomized; training batches are shuffled only within the already constructed training set.

The [target-scaling table](../reports/tables/historical_target_scalers.csv) records the training-target mean and scale for the price and log-return variants. These values connect the reported scaled training losses to the target representation actually learned.

The LSTM family originates in [Hochreiter and Schmidhuber, *Long Short-Term Memory*](https://www.bioinf.jku.at/publications/older/2604.pdf). The implementation here uses PyTorch's LSTM, which propagates a cell state and hidden state. Its gate-controlled update has the form

```math
c_j=f_j\odot c_{j-1}+i_j\odot g_j,
\qquad h_j=o_j\odot\tanh(c_j),
```
where input/forget/output gates are sigmoid functions of the current input and previous hidden state, and $g_j$ is a candidate update. The model uses one layer with hidden width 32 by default, followed by LayerNorm and a scalar linear head on the last window position. Each window is processed separately; there is no persistent state carried across all evaluation dates.

The Transformer projects each feature vector to width 32, adds a learned positional embedding, and uses one encoder layer with four heads, a width-64 feedforward layer, GELU, and dropout 0.1. A LayerNorm/linear head reads the last position. Scaled dot-product attention is

```math
\mathrm{Attention}(Q,K,V)=\mathrm{softmax}(QK^\top/\sqrt{d_k})V.
```
All positions belong to a fully observed historical window, so bidirectional attention inside that window does not reveal the future target. The architecture uses the attention mechanism introduced by [Vaswani et al., *Attention Is All You Need*](https://arxiv.org/abs/1706.03762); it is a small encoder for numerical observations, not a pretrained language model.

Both models use Adam, scaled-target MSE, learning rate 0.001, batch size 16, at most 120 epochs, and validation early stopping with patience 20. The best validation state is restored. Unlike P2/P3, P4 does not then refit on train plus validation. `price` and `log_return` are alternative target modes; return predictions are reconstructed using the last *observed* close. [Data construction](../src/stock_predictor/phase_04_deep_learning/data.py) and [models](../src/stock_predictor/phase_04_deep_learning/models.py) specify this behavior.

Training histories describe optimization. Lag sensitivity zeroes all standardized features at one historical position and measures mean absolute prediction change. Zero corresponds approximately to a training mean, so this diagnostic is an input perturbation, not a causal attribution, calibrated uncertainty estimate, or attention explanation. The recorded one-seed comparison does not establish a universal ranking between LSTM and Transformer.

## Static and conditional combinations

P5 aligns the six model outputs by target date, split, and symbol and checks common truth/previous-close values. It consumes saved predictions rather than training the experts again.

For validation MAE $E_i$ and $\epsilon=10^{-8}$, the static rule uses

```math
w_i^{(0)}=\frac{1/(E_i+\epsilon)}{\sum_j1/(E_j+\epsilon)},
\qquad \hat P^{base}=\sum_iw_i^{(0)}\hat P_i.
```
These weights express a heuristic preference for lower validation error. They ignore the covariance of errors and do not solve the joint-risk objective in the formulation. They may dilute the best expert. Their validation scores are calibration results, since the same validation labels determine the weights.

The conditional rule has four steps:

1. Build observed-state descriptors: moving-average spread, recent return/MACD/RSI momentum, volatility, historical price percentile, Bollinger position/width, drawdown, expert dispersion, and gaps between expert groups.
2. Center and scale descriptors by validation medians and interquartile ranges, falling back to a standard deviation or 1 for degenerate scales; clip standardized values to $[-3,3]$.
3. Score six rule-defined scenarios: high-price trend, short momentum, pullback/rebound, high volatility, model disagreement, and stable consensus. Retain a primary label and at most three ordinary flags. Confidence is the logistic transform of the gap between the top two scores; it is **not** a calibrated scenario probability.
4. Adjust inverse-error base weights by fixed scenario bonuses, underprediction-related penalties, and disagreement penalties; floor scores and normalize. For example, short momentum favors LSTM/XGBoost, while disagreement penalizes forecasts far from the cross-model median. The numerical rules are explicit in [the scenario predictor](../src/stock_predictor/phase_05_comparison_fusion/fusion/scenario_predictor.py) and [router](../src/stock_predictor/phase_05_comparison_fusion/fusion/scenario_router.py).

The optional growth-repricing overlay is a supplied hypothesis, not a learned stock-type classifier. When enabled, it applies at every forecast date with strength 1 and can dominate the confidence-based adjustment. The phase configuration retains it enabled for historical compatibility; the offline synthetic demonstration disables it. Disagreement, volatility, and growth flags also select concentration thresholds. The legacy implementation caps and redistributes overflow once; redistribution can push another component above the threshold. Therefore these thresholds are heuristic controls, **not a strict maximum-weight guarantee**.

The `enhanced_fusion` label denotes this conditional rule. Its trend-residual expression is algebraically the normalized weighted average derived in [the formulation](02_formulation.md). No true residual targets are fitted.

### Choosing weights without using the test answer

The historical enhanced run joined one-year/five-year **test-derived** error summaries into model profiles, then used them to choose weights for that same test interval. Its outcomes describe retrospective development behavior. The default, `profile_mode="validation_only"`, excludes those summaries; `--profile-mode retrospective_test_informed` reconstructs the test-informed calculation. Profile mode and information protocol accompany new outputs.

The heuristics themselves were developed during the historical study. A synthetic end-to-end run can verify the revised calculation, while testing forecast improvement requires an untouched market window after the rules have been fixed.

## Selection and resource tradeoffs

| Choice used here | Reason and alternative | Cost, limit, or condition for revisiting |
|---|---|---|
| Bounded ARIMA order grid | Inspectable validation selection instead of an additional automatic-order dependency | Does not exhaust orders; numerical failures and fallback must be reported |
| Original indicators for trees; PCA diagnostics | Retains identifiable input variables instead of automatically rotating features | No claim that PCA would improve forecasting |
| Small 20-day LSTM/encoder | Fits the available sample scale and enables path comparisons | Long-context benefits are not tested |
| Return target with price reconstruction | Separates known level and unknown relative change | Needs daily no-change and direct-target controls |
| Static weights plus explicit heuristic routing | Auditable on a small calibration sample instead of learned stacking/gating | Rules may overfit; compare on new windows before increasing complexity |
| Read saved expert predictions | Supports fair inspection and low incremental fusion cost | Does not measure the cost of training/serving all experts end to end |

### Alternatives considered for fusion

The fusion design draws on a broader question in forecasting: how should a model's role change with the structure of the input series? The papers below provide several answers. The connections to TSME are design interpretations; none of these architectures was reproduced or compared experimentally here.

| Direction and source | Connection to this study | Reason for the narrower implementation |
|---|---|---|
| Multiscale decomposition and prediction: [TimeMixer](https://arxiv.org/abs/2405.14616) | Separate slow trend and local variation, and ask whether predictors offer complementary errors | A new forecasting architecture would change the six-model comparison. TSME uses Prophet as a reference in descriptors and contributions; its normalized trend-residual expression remains an ordinary weighted average. |
| Expert specialization and sparse routing: [MoE survey](https://arxiv.org/abs/2407.06204), [Time-MoE](https://arxiv.org/abs/2409.16040), [Moirai-MoE](https://arxiv.org/abs/2410.10469) | Make expert weights depend on the input instead of assigning a permanent role by model name | A learned router would need more calibration evidence than 37 days. P5 combines already computed forecasts, so it does not obtain the sparse-inference savings of activating only part of a model. |
| Routing from temporal descriptors: [AME-TS](https://arxiv.org/abs/2605.25166) | Relate weights to observable trend, variation, price position, and disagreement | Moving-average spread, volatility, and disagreement are practical descriptors, not calibrated forecastability estimates. Sparsity is not a useful primary descriptor for this continuously valued price series; weekly effects remain secondary. |
| Adaptive fusion of heterogeneous models: [TimeFuse](https://arxiv.org/abs/2505.18442) | Use input meta-features to vary the mixture across forecast dates | TimeFuse learns fusion weights and can train across datasets. TSME has one stock and a small calibration window, so it uses explicit rules whose generalization remains to be tested. |
| Learning a combination of combinations: [Multi-layer Stack Ensembles for Time Series Forecasting](https://arxiv.org/abs/2511.15350) | Compare a simple weighting rule with a richer fusion rule, rather than assume complexity pays off | A learned stacker would need chronological out-of-fold predictions and a separate final test. The current study has no multi-layer stacker experiment. |
| Pretrained forecasting: [Chronos](https://arxiv.org/abs/2403.07815) | Examine whether learning from diverse series can help on a new series | Adding a pretrained model would introduce a new expert and training-data assumptions. The present fusion uses the six fitted models; the one-year/five-year comparison does not establish a cross-domain pretraining benefit. |

Clustering and hidden-state models were also considered for scenario construction. Cluster labels may change meaning between fits, while an HMM adds state-estimation and tuning choices to a small sample. Observable rule-based descriptors make each weight adjustment easier to inspect. This is a tradeoff in complexity and interpretation, not evidence that the chosen rules outperform clustering, HMMs, or learned gates. A useful next comparison would fix all candidate rules on earlier rolling predictions before evaluating them on untouched dates.

### Where computation is spent

For $n$ samples, $d$ features, window length $L$, hidden width $h$, encoder width $m$, feedforward width $f$, and $B$ trees, useful *structural* costs are:

- Indicators are linear in series length for fixed windows. Tree inference traverses roughly $B$ root-to-leaf paths; balanced-tree depth is logarithmic, but the unlimited-depth option permits larger worst cases. Search cost includes all candidate fits and the final refit.
- A single-layer LSTM window uses about $O(Lh(d+h))$ arithmetic. Recurrent positions are sequential, though samples and matrix operations can be batched.
- One encoder layer costs roughly $O(Lm^2+L^2m+Lmf)$, plus the input projection. Ordinary attention includes quadratic dependence on window length. Batching can exploit accelerators but the small 20-day problem does not imply a measured GPU advantage.
- PCA by dense SVD has a scale on the order of $O(nd\min(n,d))$. P5 aggregation itself is linear in prediction rows times expert count apart from grouping/ordering. The current scenario builder additionally scans all $n$ training closes to compute each price percentile: for $T$ forecast rows this contributes $O(Tn)$ work. That lookup is not an optimized online quantile service.
- ARIMA and Prophet fitting costs depend on optimizer behavior and parameterization; the recorded times are more useful here than an unsupported universal complexity formula.

P2/P3 are CPU-oriented in the included configuration. P4 can select CUDA with `device="auto"`, but the archive/runtime records must establish which device actually ran. No matched CPU/GPU speedup study, peak-memory benchmark, latency percentile, or monetary-cost study has been completed. Model timing also has different boundaries across stages: some includes grid search/refitting, while neural inference includes validation and test batches. The tables therefore describe those recorded runs, not normalized hardware benchmarks. Sparse expert activation, prediction serving, and production caching remain design proposals.
