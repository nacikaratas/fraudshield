# ADR 0001 — Hybrid policy: rules and model, the strictest signal wins

**Status:** accepted · **Date:** 2026-12-11

## Context
A card transaction must be approved, sent to a human, or declined in under 50 ms. Two sources of evidence exist:

* **Rules** (velocity, impossible travel, card testing…) are deterministic, explainable to a regulator and effective on
  attack patterns the model has never seen. On their own they are blunt: on the held-out period rules alone caught
  only 37.9 % of fraud.
* **A gradient-boosted model** (LightGBM) learns interactions between 17 features and caught 94.3 %, but it can only
  recognise what its training data contained and its score needs calibrating into actions.

## Decision
`domain/policy.py::decide` combines them with one precedence order:

`hard rule  >  model score ≥ decline threshold  >  soft rule or model score ≥ review threshold  >  approve`

* A **hard** rule (e.g. 15+ transactions in an hour, 6+ tiny online charges, travel faster than 1500 km/h) declines even
  when the model is calm. This is the safety net for novel attack variants and for model drift.
* A **soft** rule can only push a transaction to *review*, never decline it, because a wrong decline costs a customer.
* The two thresholds are **derived from validation data**, not guessed (`pick_thresholds`):
  `decline` = lowest score whose cumulative precision is still ≥ 95 %; `review` = enough extra transactions to fill the
  analysts' capacity (1 % of traffic). Queue capacity is a business constraint, so it is an input, not an output.
* Every non-approve decision carries at least one machine-readable reason (a CHECK constraint enforces it in the DB).

## Consequences
* (+) The hybrid is never worse at *catching* fraud than either part; the held-out report shows the three policies side
  by side (`rules_only`, `model_only`, `hybrid`) in `model-card.json`.
* (+) Each decision is explainable: rule ids plus TreeSHAP contributions of the model.
* (−) Hard rules add some false declines (`false_decline_rate` 0.09 % hybrid vs 0.04 % model-only on the synthetic
  test period). That is the explicit price of the safety net, and it is tunable (`rules.py` constants).
* (−) Thresholds are tied to one model version; retraining re-derives them and writes them into the model card.
