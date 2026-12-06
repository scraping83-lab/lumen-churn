# lumen-churn

Lumen Crates ships a monthly box. This repo trains the churn model that flags subscribers about to leave (scikit-learn on `data/customers.csv`, 400 customers), writes the model to `model/model.joblib` and its metrics to `model/metrics.json`.

In May a parameter tweak shipped a model that missed four in ten churners and nobody noticed for a month. From now on every change trains the model in CI, the metrics must clear the floors in `tests/test_model.py`, and only green models are published to the registry (this repository's releases, tagged `model-vX.Y`).


# Workflow is fully completely. the check and stuff
