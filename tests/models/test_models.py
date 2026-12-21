import json

import numpy as np
import pandas as pd
import pytest

from src.evaluation.temporal_split import assign_chronological_splits
from src.features.feature_builder import INPUT, KEY, build_offline, get_feature_names
from src.models.baselines import MajorityBaseline, StratifiedRandomBaseline, momentum_rule
from src.models.contract import DatasetContractError, feature_ready_mask, validate_dataset
from src.models.tabular import ArtifactError, DirectionModel
from src.models import train
from tests.models.synthetic import FEATURES, make_dataset


@pytest.fixture(scope="module")
def dataset():
    return make_dataset()


def test_majority_and_stratified():
    y = np.array([0, 0, 0, 1, -1])
    maj = MajorityBaseline().fit(y)
    assert maj.predict(3).tolist() == [0, 0, 0]
    assert np.allclose(maj.predict_proba(1)[0], [0.2, 0.6, 0.2])
    strat = StratifiedRandomBaseline(seed=1).fit(y)
    assert strat.predict(50).tolist() == StratifiedRandomBaseline(seed=1).fit(y).predict(50).tolist()


def test_momentum_rule_nan_is_neutral():
    assert momentum_rule(np.array([2.0, -2.0, 0.1, np.nan]), 1.0).tolist() == [1, -1, 0, 0]


def test_contract_rejects_signal_barrier(dataset):
    data = dataset.assign(signal_barrier=1.0)
    with pytest.raises(DatasetContractError):
        validate_dataset(data, FEATURES + ["signal_barrier"])
    with pytest.raises(ValueError):
        DirectionModel(["ret_1", "signal_barrier"])


def test_contract_rejects_overlapping_splits(dataset):
    data = dataset.copy()
    data.loc[data.index[-5:], "split"] = "train"
    with pytest.raises(DatasetContractError):
        validate_dataset(data, FEATURES)


def test_contract_rejects_bad_labels_and_duplicates(dataset):
    data = dataset.copy()
    data["label"] = data["label"].astype("float64")
    data.loc[0, "label"] = 2
    with pytest.raises(DatasetContractError):
        validate_dataset(data, FEATURES)
    with pytest.raises(DatasetContractError):
        validate_dataset(pd.concat([dataset, dataset.head(1)]), FEATURES)


def test_artifact_roundtrip_and_diagnostics(tmp_path, dataset):
    train_rows = dataset[(dataset["split"] == "train") & dataset["label"].notna()]
    model = DirectionModel(FEATURES, {"max_iter": 30}).fit(train_rows[FEATURES], train_rows["label"])
    path = tmp_path / "m.joblib"
    sha = model.save(path)
    loaded = DirectionModel.load(path, expected_sha256=sha, expected_feature_names=FEATURES)
    x = dataset[FEATURES].tail(100)
    assert np.allclose(model.predict_proba(x), loaded.predict_proba(x))
    assert np.allclose(loaded.predict_proba(x).sum(axis=1), 1.0)

    with pytest.raises(ArtifactError):
        DirectionModel.load(tmp_path / "missing.joblib")
    with pytest.raises(ArtifactError):
        DirectionModel.load(path, expected_sha256="0" * 64)
    with pytest.raises(ArtifactError):
        DirectionModel.load(path, expected_feature_names=list(reversed(FEATURES)))
    with pytest.raises(ValueError):
        loaded.predict_proba(x[FEATURES[:2]])


def test_train_end_to_end(tmp_path, dataset):
    path = tmp_path / "ds.parquet"
    dataset.to_parquet(path, index=False)
    schema = tmp_path / "feature-schema.json"
    schema.write_text(json.dumps({"version": "test-1", "features": FEATURES}))
    config = tmp_path / "cfg.yaml"
    config.write_text(
        (train.PROJECT_ROOT / "configs/models_1m.yaml").read_text(encoding="utf-8")
        .replace("max_iter: 200", "max_iter: 40").replace("max_iter: 400", "max_iter: 60"),
        encoding="utf-8",
    )
    result = train.run(path, config, schema, None, tmp_path / "art", tmp_path / "man",
                       tmp_path / "rep", evaluate_test=False)

    manifest = json.loads((tmp_path / "man/model_1m_manifest.json").read_text())
    assert manifest["test_evaluated"] is False
    assert manifest["feature_names"] == FEATURES
    assert "signal_barrier" not in json.dumps(manifest["feature_names"])
    assert (tmp_path / "rep/baselines_1m.json").exists()
    assert "test" not in result["model"]["metrics"]

    val = result["model"]["headline"]["val"]
    assert val["ml_raw"]["macro_f1"] > val["majority"]["macro_f1"]
    assert val["ml_smoothed"]["switches_per_1000"] <= val["ml_raw"]["switches_per_1000"]

    loaded = DirectionModel.load(manifest["artifact"]["path"],
                                 expected_sha256=manifest["artifact"]["sha256"])
    assert loaded.smoothing.to_dict() == manifest["smoothing"]


def test_train_is_reproducible(tmp_path, dataset):
    path = tmp_path / "ds.parquet"
    dataset.to_parquet(path, index=False)
    config = tmp_path / "cfg.yaml"
    config.write_text(
        (train.PROJECT_ROOT / "configs/models_1m.yaml").read_text(encoding="utf-8")
        .replace("max_iter: 200", "max_iter: 20").replace("max_iter: 400", "max_iter: 20"),
        encoding="utf-8",
    )
    heads = []
    for run_id in ("a", "b"):
        res = train.run(path, config, None, None, tmp_path / run_id, tmp_path / run_id,
                        tmp_path / run_id, evaluate_test=True)
        heads.append(res["model"]["headline"])
    assert heads[0] == heads[1]
    assert "test" in heads[0]


def test_label_generator_columns_never_become_features(dataset):
    from src.models.contract import infer_feature_names
    data = dataset.assign(diag_forward_return=0.1, label_available_timestamp=1,
                          deadband_used=0.01, is_valid_label=True, custom_label=1)
    assert infer_feature_names(data) == FEATURES
    for leaky in ("diag_forward_return", "deadband_used", "custom_label"):
        with pytest.raises(DatasetContractError):
            validate_dataset(data, FEATURES + [leaky])


def test_short_purge_detected_via_label_availability(dataset):
    data = dataset.copy()
    # метка доступна через 11 баров после бара (bar_open, H=10)
    data["label_available_timestamp"] = data["timestamp"] + 11 * 60_000
    validate_dataset(data, FEATURES)  # purge=10 минут перед val/test в синтетике ...
    data.loc[data["split"] == "purge", "split"] = "val"  # ... а без purge должно падать
    data.loc[(data["split"] == "val") & (data["timestamp"] >= data.loc[dataset["split"] == "test", "timestamp"].min()), "split"] = "test"
    with pytest.raises(DatasetContractError, match="Purge too short"):
        validate_dataset(data, FEATURES)


def test_baselines_only_needs_no_features(tmp_path, dataset):
    path = tmp_path / "ds.parquet"
    dataset[["timestamp", "symbol", "close", "label", "split"]].to_parquet(path, index=False)
    res = train.run(path, train.PROJECT_ROOT / "configs/models_1m.yaml", None, None,
                    tmp_path / "a", tmp_path / "m", tmp_path / "r", baselines_only=True)
    assert set(res) == {"baselines"}
    assert set(res["baselines"]["headline"]["val"]) == {
        "majority", "stratified_random", "rule_momentum", "rule_momentum_smoothed"}
    assert not (tmp_path / "a").exists() and not (tmp_path / "m/model_1m_manifest.json").exists()


def test_ready_contract_end_to_end(tmp_path, monkeypatch):
    feature_names = get_feature_names()
    n_rows = 300
    positions = np.arange(n_rows)
    timestamps = positions * 60_000
    gap_start = 220
    timestamps[gap_start:] += 10 * 60_000
    close = 100 + positions * 0.02 + np.sin(positions / 5) * 0.2
    open_ = np.r_[close[0], close[:-1]]
    raw = pd.DataFrame({
        "symbol": "A",
        "timestamp": timestamps,
        "rd_value": 0.0,
        "open": open_,
        "high": np.maximum(open_, close) + 0.1,
        "low": np.minimum(open_, close) - 0.1,
        "close": close,
        "volume": 100 + positions % 13,
    })

    features = build_offline(raw)
    continuous_features = build_offline(raw.assign(timestamp=positions * 60_000))
    pd.testing.assert_frame_equal(
        features.iloc[:gap_start].reset_index(drop=True),
        continuous_features.iloc[:gap_start].reset_index(drop=True),
    )

    labels = pd.DataFrame({
        "symbol": raw["symbol"],
        "timestamp": raw["timestamp"],
        "label": np.tile([-1, 0, 1], n_rows // 3),
        "label_available_timestamp": raw["timestamp"] + 11 * 60_000,
    })
    merged = features.merge(raw[KEY + ["close"]], on=KEY, validate="1:1")
    merged = merged.merge(labels, on=KEY, validate="1:1")
    dataset, _ = assign_chronological_splits(
        merged,
        purge_bars=11,
        embargo_bars=5,
    )
    ready = feature_ready_mask(dataset, feature_names)
    split = dataset["split"].to_numpy()

    assert not ready[:63].any()
    assert ready[63]
    assert not ready[gap_start:gap_start + 63].any()
    assert ready[gap_start + 63]
    assert ((split == "train") & ~ready).any()
    assert ((split == "val") & ~ready).any()
    assert ((split == "test") & ~ready).any()

    dataset_path = tmp_path / "ready.parquet"
    dataset.to_parquet(dataset_path, index=False)
    schema_path = tmp_path / "schema.json"
    schema_path.write_text(json.dumps({"version": "ready-test", "features": feature_names}))
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps({
        "timeframe": "1m",
        "model_version": "direction-1m-ready-test",
        "seed": 42,
        "max_train_rows": n_rows,
        "short_run_bars": 3,
        "switch_penalty": 0.05,
        "rule": {
            "horizon": 10,
            "volatility_window": 30,
            "thresholds": [0.5],
            "confirm_bars": [1],
        },
        "ml": {
            "class_weight": "balanced",
            "logreg_candidates": [{"C": 1.0, "max_iter": 20}],
            "candidates": [{
                "learning_rate": 0.05,
                "max_iter": 5,
                "max_leaf_nodes": 7,
                "min_samples_leaf": 5,
                "l2_regularization": 1.0,
            }],
        },
        "smoothing": {
            "enter_thresholds": [0.5],
            "exit_gaps": [0.0],
            "confirm_bars": [1],
            "min_confidence": [0.0],
        },
    }))

    fit_matrices = {}
    original_fit = DirectionModel.fit

    def fit_spy(self, X, y):
        if self.estimator_type not in fit_matrices:
            fit_matrices[self.estimator_type] = X.to_numpy(dtype="float64").copy()
        return original_fit(self, X, y)

    objective_timestamps = []
    pipeline_step_ms = []
    original_objective = train.objective

    def objective_spy(frame, pred, switch_penalty, step_ms=60_000):
        labelled = frame["label"].notna()
        objective_timestamps.append(tuple(frame.loc[labelled, "timestamp"].astype(int)))
        pipeline_step_ms.append(step_ms)
        return original_objective(frame, pred, switch_penalty, step_ms=step_ms)

    evaluation_timestamps = []
    original_evaluate = train.evaluate_predictions

    def evaluate_spy(frame, pred_column, short_run_bars, step_ms=60_000):
        labelled = frame["label"].notna()
        evaluation_timestamps.append(tuple(frame.loc[labelled, "timestamp"].astype(int)))
        pipeline_step_ms.append(step_ms)
        return original_evaluate(frame, pred_column, short_run_bars, step_ms=step_ms)

    smoothing_calls = []
    original_smooth = train.smooth_probabilities

    def smooth_spy(proba, symbols, timestamps, params, step_ms=60_000):
        smoothing_calls.append((proba.copy(), timestamps.copy()))
        pipeline_step_ms.append(step_ms)
        return original_smooth(proba, symbols, timestamps, params, step_ms=step_ms)

    monkeypatch.setattr(DirectionModel, "fit", fit_spy)
    monkeypatch.setattr(train, "objective", objective_spy)
    monkeypatch.setattr(train, "evaluate_predictions", evaluate_spy)
    monkeypatch.setattr(train, "smooth_probabilities", smooth_spy)

    result = train.run(
        dataset_path,
        config_path,
        schema_path,
        None,
        tmp_path / "artifacts",
        tmp_path / "manifests",
        tmp_path / "reports",
        evaluate_test=True,
    )

    assert pipeline_step_ms and set(pipeline_step_ms) == {60_000}

    expected_train = (split == "train") & ready
    expected_train_matrix = dataset.loc[expected_train, feature_names].to_numpy(dtype="float64")
    assert set(fit_matrices) == {"logreg", "hgb"}
    for matrix in fit_matrices.values():
        np.testing.assert_allclose(matrix, expected_train_matrix)
        assert np.isfinite(matrix).all()
    assert result["manifest"]["train_rows_used"] == len(expected_train_matrix)

    expected_timestamps = {
        s: tuple(dataset.loc[(split == s) & ready & dataset["label"].notna(), "timestamp"].astype(int))
        for s in ("val", "test")
    }
    assert all(timestamps == expected_timestamps["val"] for timestamps in objective_timestamps)

    model_names = {
        "majority", "stratified_random", "rule_momentum", "rule_momentum_smoothed",
        "logreg_raw", "logreg_smoothed", "ml_raw", "ml_smoothed",
    }
    assert len(evaluation_timestamps) == 2 * len(model_names)
    for s in ("val", "test"):
        assert evaluation_timestamps.count(expected_timestamps[s]) == len(model_names)
        assert result["manifest"]["dataset"]["ready_labelled_rows"][s] == len(expected_timestamps[s])
        for name in model_names:
            assert result["model"]["metrics"][s][name]["classification"]["n"] == len(expected_timestamps[s])

    ready_by_timestamp = dict(zip(dataset["timestamp"].astype(int), ready))
    full_split_sizes = {int((split == "val").sum()), int((split == "test").sum())}
    saw_nonready = False
    for proba, timestamps in smoothing_calls:
        assert len(timestamps) in full_split_sizes
        nonready = np.array([not ready_by_timestamp[int(timestamp)] for timestamp in timestamps])
        if nonready.any():
            saw_nonready = True
            assert np.isnan(proba[nonready]).all()
    assert saw_nonready
