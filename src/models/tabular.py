"""Табличная ML-модель direction-state (T-09).

HistGradientBoostingClassifier из scikit-learn: CPU, NaN поддерживается
нативно, без дополнительных зависимостей. Внутренний early stopping
отключён, потому что он делит выборку случайно (утечка по времени);
число итераций подбирается по val в train.py.

Артефакт (.joblib) хранит модель, список признаков в нужном порядке,
mapping классов, параметры сглаживания и версии. Online-сервис обязан
проверить format_version и feature_schema_version перед использованием.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.models.contract import CLASS_NAMES, CLASSES, assert_no_forbidden
from src.models.smoothing import SmoothingParams

FORMAT_VERSION = "direction-model/1"

DEFAULT_PARAMS = {
    "learning_rate": 0.05,
    "max_iter": 300,
    "max_leaf_nodes": 31,
    "min_samples_leaf": 200,
    "l2_regularization": 1.0,
}


class ArtifactError(RuntimeError):
    """Артефакт отсутствует, повреждён или несовместим."""


class DirectionModel:
    def __init__(
        self,
        feature_names,
        params=None,
        class_weight="balanced",
        random_state=42,
        smoothing: SmoothingParams | None = None,
        metadata: dict | None = None,
        estimator_type: str = "hgb",
    ):
        self.feature_names = list(feature_names)
        assert_no_forbidden(self.feature_names)
        self.estimator_type = estimator_type
        defaults = {"C": 1.0, "max_iter": 300} if estimator_type == "logreg" else DEFAULT_PARAMS
        self.params = {**defaults, **(params or {})}
        self.class_weight = class_weight
        self.random_state = random_state
        self.smoothing = smoothing or SmoothingParams.identity()
        self.metadata = dict(metadata or {})
        self.estimator_ = None

    def _matrix(self, X) -> np.ndarray:
        if isinstance(X, pd.DataFrame):
            missing = [c for c in self.feature_names if c not in X.columns]
            if missing:
                raise ValueError(f"Missing features: {missing}")
            X = X[self.feature_names]
        X = np.asarray(X, dtype="float64")
        if X.ndim != 2 or X.shape[1] != len(self.feature_names):
            raise ValueError(f"Expected shape (n, {len(self.feature_names)}), got {X.shape}")
        if np.isinf(X).any():
            raise ValueError("Features contain inf")
        return X

    def fit(self, X, y) -> "DirectionModel":
        y = np.asarray(y, dtype=int)
        if not np.isin(y, CLASSES).all():
            raise ValueError("Labels must be in (-1, 0, 1)")
        mat = self._matrix(X)
        if self.estimator_type == "logreg":
            # Линейная модель: обучаем imputer + StandardScaler строго на train
            self.estimator_ = Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(
                    class_weight=self.class_weight,
                    random_state=self.random_state,
                    **self.params,
                )),
            ])
        elif self.estimator_type == "hgb":
            self.estimator_ = HistGradientBoostingClassifier(
                early_stopping=False,
                class_weight=self.class_weight,
                random_state=self.random_state,
                **self.params,
            )
        else:
            raise ValueError(f"Unknown estimator_type: {self.estimator_type!r}")
        self.estimator_.fit(mat, y)
        return self

    def predict_proba(self, X) -> np.ndarray:
        """(n, 3) в порядке классов (-1, 0, 1)."""
        if self.estimator_ is None:
            raise ArtifactError("Model is not fitted")
        mat = self._matrix(X)
        # Для logreg строки в warmup (все NaN) должны получать NaN-вероятности, а не предсказываться
        if self.estimator_type == "logreg":
            nan_rows = ~np.isfinite(mat).all(axis=1)
            if nan_rows.all():
                return np.full((len(mat), 3), np.nan)
        raw = self.estimator_.predict_proba(mat)
        out = np.zeros((raw.shape[0], 3))
        for j, cls in enumerate(self.estimator_.classes_):
            out[:, CLASSES.index(int(cls))] = raw[:, j]
        if self.estimator_type == "logreg":
            out[nan_rows] = np.nan
        return out

    def predict_raw(self, X) -> np.ndarray:
        proba = self.predict_proba(X)
        pred = np.zeros(len(proba), dtype=np.int8)
        valid = np.isfinite(proba).all(axis=1)
        pred[valid] = np.asarray(CLASSES, dtype=np.int8)[proba[valid].argmax(axis=1)]
        return pred

    def save(self, path: str | Path) -> str:
        if self.estimator_ is None:
            raise ArtifactError("Cannot save an unfitted model")
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({
            "format_version": FORMAT_VERSION,
            "estimator_type": self.estimator_type,
            "feature_names": self.feature_names,
            "classes": list(CLASSES),
            "class_names": {str(k): v for k, v in CLASS_NAMES.items()},
            "params": self.params,
            "class_weight": self.class_weight,
            "random_state": self.random_state,
            "smoothing": self.smoothing.to_dict(),
            "metadata": self.metadata,
            "sklearn_version": sklearn.__version__,
            "estimator": self.estimator_,
        }, path)
        return sha256_file(path)

    @classmethod
    def load(cls, path: str | Path, expected_sha256: str | None = None,
             expected_feature_names: list[str] | None = None) -> "DirectionModel":
        path = Path(path)
        if not path.is_file():
            raise ArtifactError(f"Model artifact not found: {path}")
        if expected_sha256 and sha256_file(path) != expected_sha256:
            raise ArtifactError("Model artifact checksum mismatch")
        payload = joblib.load(path)
        if not isinstance(payload, dict) or payload.get("format_version") != FORMAT_VERSION:
            raise ArtifactError(f"Unsupported artifact format: {payload.get('format_version')!r}")
        if payload["sklearn_version"] != sklearn.__version__:
            raise ArtifactError(
                f"sklearn version mismatch: artifact {payload['sklearn_version']}, "
                f"runtime {sklearn.__version__}"
            )
        if expected_feature_names is not None and list(expected_feature_names) != payload["feature_names"]:
            raise ArtifactError("Feature names/order differ from feature schema")
        model = cls(
            payload["feature_names"],
            payload["params"],
            payload["class_weight"],
            payload["random_state"],
            SmoothingParams(**payload["smoothing"]),
            payload["metadata"],
            estimator_type=payload.get("estimator_type", "hgb"),
        )
        model.estimator_ = payload["estimator"]
        return model


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()
