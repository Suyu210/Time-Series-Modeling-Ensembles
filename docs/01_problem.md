# The forecasting problem

TSME studies how the choice of target, model assumptions, training history, and ensemble rule changes a stock-price forecast. Its setting is an applied internship study using daily NVIDIA (`NVDA`) market records. The practical output is a comparison that an analyst can inspect: a forecast, its error and directional behavior, the assumptions behind it, and the cost of producing it.

The central question is narrower than whether a model can draw a convincing price curve:

> After accounting for the price already observed today, how much evidence is there that a model predicts tomorrow's unknown change, and does combining models improve that evidence?

## What makes this difficult

The information available in this study consists of daily prices and volume, plus functions of that history. It excludes contemporaneously available news, earnings text, macroeconomic releases, order-book data, and investor positions. A technical indicator can summarize the observed history; it cannot add an unobserved event to that history.

Price levels also move across the training and evaluation periods. A model that learns historical price levels can underpredict a later high-price region. More history supplies more observations but also introduces older distributions. These are distinct effects: a larger sample does not necessarily provide a better description of the next period.

Finally, a forecast has several possible uses. Squared price error, absolute price error, direction classification, and a trading rule reward different decisions. The project therefore reports them separately. A model is not declared successful by choosing whichever metric happens to favor it after evaluation.

| Observation or constraint | Consequence for the study | Evidence needed |
|---|---|---|
| Only past information is available at a forecast origin | Features, scaling, model selection, and ensemble calibration must obey the same time boundary | Date alignment and calibration checks |
| The latest price is already known | Compare direct price prediction with relative-change prediction and a no-change baseline | Same-date, same-truth target comparison |
| Daily observations are dependent and market behavior can change | Preserve chronology and distinguish extra samples from distribution shift | Frozen data and future evaluation windows |
| Model families encode different structures | Explain their hypotheses before comparing their scores | Statistical, tabular, and sequence baselines |
| Different models can make the same error | Ensemble diversity must concern joint errors, not model names | Static combination baseline and routing diagnostics |
| A single stock provides a limited sample | Keep models small and interpret subgroup results cautiously | Sample counts, runtime, and explicit limits |

The claims about information timing are requirements. The explanation that older price regimes cause a particular observed error is a hypothesis unless a controlled experiment isolates that cause.

## Questions actually investigated

1. **Model structure:** how do ARIMA, Prophet, Random Forest, XGBoost, LSTM, and a Transformer encoder behave on the recorded NVDA windows?
2. **History length:** what changes when the requested history expands from one year to five years while the validation and test dates are retained?
3. **Target representation:** how do the same deep-model families change when they predict log returns and reconstruct prices from the latest observed close?
4. **Combination:** how do inverse-validation-error weights and a scenario-dependent heuristic combine the six forecasts?
5. **Interpretation:** do changes in price error also change bias, direction, subgroup behavior, simplified strategy returns, and computation time?

The archive provides answers for particular configurations, not a fully controlled answer to every question. In particular, the statistical models forecast entire held-out blocks, while the tree and sequence models use newly observed history for daily one-step forecasts. The one-year and five-year data snapshots also differ at one common target date. These distinctions are part of the [evaluation design and limitations](04_evaluation.md), not details to hide behind a common result table.

## What the repository contributes

The implemented work connects a versioned data contract to six standard model implementations, chronological model selection, a target transformation, two ensemble rules, and aggregate/diagnostic reporting. It preserves both the initial price-target results and the subsequent changes, including negative and small-increment findings. The public implementation also makes validation-only ensemble calibration the default and keeps the old test-informed profile path explicitly retrospective.

The mathematical discussion in [the formulation](02_formulation.md) explains this work using conditional expectation, scale transformations, distribution shift, and joint error risk. Those are standard analytical tools and retrospective interpretations. This repository does not claim a new forecasting model, a new generalization theorem, or an implemented conditional-risk optimizer. The implementation scope also does not by itself establish sole personal authorship of every component.

The study supports method comparison and research review. It does not establish a deployable trading strategy, cross-stock generalization, or a causal explanation of market behavior. Operational trading, news/multimodal prediction, externally labeled bull/bear regimes, and a sparse expert-serving system remain outside the implemented evidence. Their original scope and status are retained in the [coverage appendix](appendix/coverage.md).

## Reading route

[Formulation](02_formulation.md) defines the information and loss. [Methods](03_methods.md) explains the actual implementations and tradeoffs. [Evaluation](04_evaluation.md) states what each comparison can identify. [Results](../reports/README.md) contains the observed evidence; [experiments](../experiments/README.md) provides the executable reproduction route, and [data](../data/README.md) describes its inputs.
