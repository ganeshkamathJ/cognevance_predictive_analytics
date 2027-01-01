# Viva guide — Telco Customer Churn

**1. What problem does this solve?** A retention team cannot review every account. The model ranks accounts by resemblance to observed churn cases and applies a review cutoff. It does not estimate whether a customer will respond to an offer. `src/evaluate.py:decision_metrics()` translates scores into workload and error counts.

**2. Why use this dataset?** IBM provides a pinned, accessible sample with mixed billing, tenure, categorical service and demographic data. Its 7,043 rows and 1,869 positives support stratified comparisons. It is fictional and undated. See `src/data.py:download()` and `data/README.md`.

**3. Why train these models?** The dummy prior gives a no-skill ranking (test AP .2654). Logistic regression is a regularized, additive baseline. The forest can capture interactions/nonlinearities; a minimum leaf size of eight limits extremely sparse leaves. `src/train.py:select_candidate()` defines all five fixed candidates.

**4. What is the preprocessing?** `prepare_features()` preserves service-absence labels, normalizes types, and sets missing cumulative charges to zero only for zero tenure. `build_pipeline()` applies fold-local median/mode imputation, numeric scaling and one-hot encoding. Unseen levels produce an all-zero block for that field. Imputation is an assumption, not improved input quality.

**5. How was leakage prevented?** `split_dataset()` makes ID-disjoint stratified fit/calibration/policy/test cohorts. `partitions()` removes ID and target. CV fits the whole pipeline independently in each training fold; the holdout is evaluated only after the model, calibration method and threshold are frozen. There are no timestamps, so we cannot rule out hindsight in how source billing fields were assembled. Thirteen test profiles also occur in fit under different IDs.

**6. Why did you choose this model, and how strong is the difference?** `select_candidate()` uses mean five-fold AP, not test accuracy. Forest + engineered scored .6712, plain forest .6708, and plain logistic .6665. The tiny improvement is not convincing evidence that the features help, but it wins the stated selection rule without consulting the test set.

**7. How did you handle imbalance?** About 26.5% of rows are positive. The pipeline does not oversample or add weights; stratification keeps the relative class mix across splits. AP measures ranking on the minority class against a prevalence reference. Predicting no churn gives roughly 73.5% accuracy but zero recall.

**8. AP or ROC-AUC?** ROC-AUC estimates how often a positive outranks a negative (with ties handled). Average precision summarizes precision weighted by changes in recall and has a prevalence baseline. Here the test AP is .6525 and ROC-AUC .8416. AP changes when the population churn rate changes even if conditional ranking behavior is similar. See `score_metrics()`.

**9. What does feature engineering add?** `prepare_features()` counts six add-on subscriptions and subtracts cumulative-bill-per-month from current monthly charges. If tenure is zero there is no denominator; if add-on statuses are unknown the count is undefined. A paired base/engineered comparison changed mean AP by about +.0004 for the forest and −.0002 for logistic. No claim of a reliable gain.

**10. How did you calibrate probabilities?** `train()` fits a logistic sigmoid of clipped probability logits using a distinct calibration partition. Policy-set Brier and the reliability curve assess probability quality. Raw Brier .1364 beat sigmoid .1367 on policy data; raw won. The test reliability chart plots mean predicted probability against observed bin frequency. Brier is the mean squared probability error and is affected by both calibration and ability to separate cases.

**11. How was the threshold picked?** `choose_threshold()` searches .05 to .95 by .05 on the policy partition, minimizing `3 × FN + FP`, ties favoring fewer flags. At .35 on test, 267 churn cases were flagged and 107 missed. Precision is the fraction of flags that were positive (55.5%); recall is the fraction of actual positives flagged (71.4%). At .50, precision rose to 66.7% but recall fell to 46.0%. The 3:1 cost is illustrative.

**12. What does importance mean?** `train()` shuffles raw columns and recomputes any affected features through the pipeline. Tenure, contract and cumulative charges caused the largest drops in test AP. Importance says what the model relied on, not direction or cause. Fit-only EDA shows month-to-month churn is more common than under two-year contracts, but interventions need experiments. There is no local explanation; dashboard retention guidance is a separate rule.

**13. How does deployment work?** `app/api.py:lifespan()` loads `best_model.joblib` once per process. `Customer` and `BatchRequest` validate data; the two prediction routes call `predict_customers()` and return the model version with each decision. Missing keys and bad values produce 422; a missing or corrupt local artifact produces 503. Use `/docs` to exercise the tested local endpoints.

**14. Why joblib and what are its risks?** It stores the fitted pipeline, metadata and optional calibrator, so a request never fits anything. It is Python/scikit-learn version sensitive and can execute pickled code; never load untrusted model files. `load_model()` checks scikit-learn version and input schema. Restart the API after rebuilding the artifact.

**15. What do the dashboard sections show?** `overview()` groups observed labels; `risk_analysis()` scores the held-out features without using labels for scoring; `individual()` uses an illustrative example; `batch()` validates and scores ordered CSV rows; `model_evaluation()` displays frozen comparison, reliability, policy and importance evidence. The dashboard does not require the API server.

**16. Where could the model fail, and how would you detect drift?** New business plans may shift feature distributions and class prevalence; pricing, competitor actions and interventions can change the relation between features and churn. The sample is not representative, and observed errors by senior status differ. Monitor category and missingness rates, prediction distributions and, when later labels arrive, AP, Brier and subgroup recall/FPR. Use time-blocked testing, inspect pre-outcome feature timestamps, and compare dropping sensitive fields. Retune on new validation data, not the old holdout.
