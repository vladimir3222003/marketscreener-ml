import json

import numpy as np
import pandas as pd
import pytest

from src.models.baselines import MajorityBaseline, StratifiedRandomBaseline, momentum_rule
from src.models.contract import DatasetContractError, validate_dataset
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
