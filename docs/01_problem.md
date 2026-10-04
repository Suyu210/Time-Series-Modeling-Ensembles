# What remains to predict after today's close?

A next-day price forecast begins with a strong piece of information: today's price. A smooth predicted curve can follow the market closely simply by staying near that known level. The harder question is whether a model learns anything useful about the change that has not happened yet.

TSME follows this question through six model families on daily NVIDIA (`NVDA`) records. The first price-target models underpredict the later high-price region. Extending the training history helps some methods but leaves that failure visible. Predicting a log return and reconstructing the next price from the latest close then reduces the deep models' price errors substantially. Yet a daily no-change forecast comes close to those improved scores. Each result changes what the next comparison needs to ask.

The resulting research question is:

> How much predictive value remains after separating the known price level from tomorrow's unknown change—and can models with different errors contribute more together?

For an analyst comparing forecasts, the useful output is more than a winning score: it is the size and direction of errors, the dates on which a method fails, the information it used, and the computation required to produce it.

## What makes this difficult

The information available in this study consists of daily prices and volume, plus functions of that history. It excludes contemporaneously available news, earnings text, macroeconomic releases, order-book data, and investor positions. A technical indicator can summarize the observed history; it cannot add an unobserved event to that history.

Price levels also move across the training and evaluation periods. A model that learns historical price levels can underpredict a later high-price region. More history supplies more observations but also introduces older distributions. These are distinct effects: a larger sample does not necessarily provide a better description of the next period.

Finally, a forecast has several possible uses. Squared price error, absolute price error, direction classification, and a trading rule reward different decisions. The project reports them separately so that a reduction in price error can be examined alongside directional behavior and the consequences of taking a position.

| Observation or constraint | Consequence for the study | Evidence needed |
|---|---|---|
| Only past information is available at a forecast origin | Features, scaling, model selection, and ensemble calibration must obey the same time boundary | Date alignment and calibration checks |
| The latest price is already known | Compare direct price prediction with relative-change prediction and a no-change baseline | Same-date, same-truth target comparison |
| Daily observations are dependent and market behavior can change | Preserve chronology and distinguish extra samples from distribution shift | Frozen data and future evaluation windows |
| Model families encode different structures | Explain their hypotheses before comparing their scores | Statistical, tabular, and sequence baselines |
| Different models can make the same error | Ensemble diversity must concern joint errors, not model names | Static combination baseline and routing diagnostics |
| A single stock provides a limited sample | Keep models small and interpret subgroup results cautiously | Sample counts, runtime, and explicit limits |

Information timing is a constraint on every experiment. Older price regimes offer a plausible explanation for some observed errors, but isolating that mechanism requires a controlled comparison.

## How the comparisons fit together

1. **Model structure:** how do ARIMA, Prophet, Random Forest, XGBoost, LSTM, and a Transformer encoder behave on the recorded NVDA windows?
2. **History length:** what changes when the requested history expands from one year to five years while the validation and test dates are retained?
3. **Target representation:** how do the same deep-model families change when they predict log returns and reconstruct prices from the latest observed close?
4. **Combination:** how do inverse-validation-error weights and a scenario-dependent heuristic combine the six forecasts?
5. **Interpretation:** do changes in price error also change bias, direction, subgroup behavior, simplified strategy returns, and computation time?

These comparisons expose both modeling choices and experimental-design choices. The statistical models forecast entire held-out blocks, whereas the tree and sequence models receive newly observed history for daily one-step forecasts. The one-year and five-year data snapshots also differ at one common target date. The [evaluation discussion](04_evaluation.md) explains how those differences limit what a shared result table can tell us.

## What the repository contributes

The work connects a versioned data contract to six standard model implementations, chronological model selection, a target transformation, two ensemble rules, and aggregate and diagnostic reporting. Direct-price and log-return experiments sit alongside one-year and five-year comparisons, so that the effect of a changed target can be examined separately from a changed history. The results include unsuccessful variants and cases where the gain over a simple reference is small.

The [mathematical formulation](02_formulation.md) connects these observations to conditional expectation, scale transformations, distribution shift, and joint error risk. The contribution is an empirical comparison and an account of why its design choices matter. Standard models and identities provide the tools; the study does not introduce a new forecasting architecture or prove a generalization theorem. Conditional-risk minimization motivates the ensemble analysis, while the actual router uses explicit heuristic rules.

The ensemble results also reveal an evaluation problem: the historical enhanced router used error summaries from the same test interval it was scored on. New runs calibrate from validation data by default; the test-informed path remains available to reconstruct those retrospective results. An untouched later market window is still needed to evaluate the resulting rule prospectively.

The study supports method comparison and research review. Trading deployment, cross-stock generalization, and causal explanations of market behavior would require further evidence. News and multimodal inputs, external bull/bear labels, and sparse expert serving are open directions described in the [research scope](appendix/coverage.md).

## Reading route

[Formulation](02_formulation.md) defines the information and loss. [Methods](03_methods.md) explains the actual implementations and tradeoffs. [Evaluation](04_evaluation.md) states what each comparison can identify. [Results](../reports/README.md) contains the observed evidence; [experiments](../experiments/README.md) provides the executable reproduction route, and [data](../data/README.md) describes its inputs.
