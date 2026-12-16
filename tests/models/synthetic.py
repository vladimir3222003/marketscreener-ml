"""Синтетический датасет в контракте src/models (только для тестов).

Метки и признаки здесь упрощённые и не заменяют src/labels (T-06) и
src/features (T-07): они нужны, чтобы проверить код моделей без реальных данных.
"""

import numpy as np
import pandas as pd

MINUTE_MS = 60_000
START_MS = 1_790_000_000_000 - 1_790_000_000_000 % 86_400_000  # полночь UTC


def make_dataset(n_symbols=3, days=3, seed=0, horizon=10, purge=10):
    rng = np.random.default_rng(seed)
    frames = []
    n = days * 1440
    for k in range(n_symbols):
        # Режимы с дрейфом: устойчивые участки роста / падения / боковика
        regime = np.repeat(rng.choice([-1, 0, 1], size=n // 120 + 1), 120)[:n]
        returns = regime * 0.0008 + rng.normal(0, 0.001, n)
        close = 100 * np.exp(np.cumsum(returns))
        ts = START_MS + np.arange(n) * MINUTE_MS
        s = pd.Series(close)
        log_ret = np.log(s).diff()
        vol = log_ret.rolling(30).std()
        feats = {f"ret_{w}": np.log(s / s.shift(w)) / (vol * np.sqrt(w)) for w in (1, 5, 10, 30)}
        future = np.log(s.shift(-horizon) / s) / (vol * np.sqrt(horizon))
        label = np.select([future >= 1.0, future <= -1.0], [1, -1], 0).astype("float64")
        label[future.isna().to_numpy()] = np.nan
        frames.append(pd.DataFrame({"timestamp": ts, "symbol": f"SYM{k}", "close": close,
                                    "label": label, **feats}))
    data = pd.concat(frames, ignore_index=True)
    day = (data["timestamp"] - START_MS) // 86_400_000
    names = np.array(["train"] * (days - 2) + ["val", "test"])
    data["split"] = names[np.minimum(day, days - 1)]
    # purge: первые `purge` минут каждого не-train дня исключаются
    minute_of_day = (data["timestamp"] - START_MS) % 86_400_000 // MINUTE_MS
    data.loc[(data["split"] != "train") & (minute_of_day < purge), "split"] = "purge"
    data["label"] = data["label"].astype("Int8")
    return data


FEATURES = ["ret_1", "ret_5", "ret_10", "ret_30"]
