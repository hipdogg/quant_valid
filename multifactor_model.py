"""Fit return, downside and executable-order models from development data."""
import json
from dataclasses import asdict, dataclass, replace
from datetime import date
from math import fsum, isfinite

from multifactor_features import EXECUTION, FEATURES, POLICIES, REVERSION, execution_row
from quant_valid import HOLD_HORIZONS, MAX_HOLD_SESSIONS

MODEL_VERSION = 1
RISK_PENALTY = .10


@dataclass
class Transform:
    indices: list
    centers: list
    scales: list

    def apply(self, values):
        import numpy as np

        values = np.asarray(values, dtype=float)[..., self.indices]
        values = np.where(np.isfinite(values), values, self.centers)
        return np.clip((values - self.centers) / self.scales, -4, 4)


def fit_transform(values, names, omit_reversion=False):
    """Median impute and discard near duplicates using training data only."""
    import numpy as np

    varying = []
    for j, name in enumerate(names):
        observed = values[np.isfinite(values[:, j]), j]
        if len(observed) >= len(values) * .5 and observed.std() > 1e-10:
            if not omit_reversion or name not in REVERSION | {"rebound_x_vol"}:
                varying.append(j)
    if not varying:
        raise ValueError("학습에 사용할 수 있는 팩터가 없습니다.")
    centers = np.nanmedian(values[:, varying], axis=0)
    filled = np.where(np.isfinite(values[:, varying]), values[:, varying], centers)
    scales = filled.std(axis=0)
    correlations = np.atleast_2d(np.corrcoef(np.clip((filled - centers) / scales, -4, 4), rowvar=False))
    keep = []
    for j in range(len(varying)):
        # Retain policy flags even when the order menu rarely diverges in a training sample.
        if names[varying[j]] in EXECUTION or all(abs(correlations[j, k]) < .95 for k in keep):
            keep.append(j)
    return Transform([varying[j] for j in keep], centers[keep].tolist(), scales[keep].tolist())


@dataclass
class Predictor:
    kind: str
    transform: Transform
    payload: object

    def predict(self, values):
        if self.kind == "ridge":
            weights = list(zip(self.transform.indices, self.transform.centers,
                               self.transform.scales, self.payload[1:]))
            return [self.payload[0] + fsum(
                weight * max(-4., min(4., (row[index] - center) / scale))
                for index, center, scale, weight in weights if isfinite(row[index])
            ) for row in values]
        return self.payload.predict(self.transform.apply(values), num_threads=2)

    def export(self):
        return {"kind": self.kind, "transform": asdict(self.transform),
                "payload": self.payload if self.kind == "ridge" else self.payload.model_to_string()}


def fit_predictor(kind, x, y, names, omit_reversion=False, clip_labels=False):
    import numpy as np

    valid = np.isfinite(y)
    x, y = x[valid], y[valid]
    if len(y) < 150:
        raise ValueError(f"{kind}: 학습 라벨 표본 부족 ({len(y)})")
    transform = fit_transform(x, names, omit_reversion)
    z = transform.apply(x)
    if clip_labels:
        y = np.clip(y, *np.quantile(y, [.01, .99]))
    if kind == "ridge":
        # Solve a small regularized system without adding a runtime sklearn dependency.
        z = np.column_stack((np.ones(len(z)), z))
        penalty = np.eye(z.shape[1]) * (.1 * len(z))
        penalty[0, 0] = 0
        return Predictor(kind, transform, np.linalg.solve(z.T @ z + penalty, z.T @ y).tolist())
    import lightgbm as lgb

    model = lgb.train({
        "objective": "regression", "learning_rate": .04, "num_leaves": 7, "max_depth": 3,
        "min_data_in_leaf": 45, "lambda_l2": 8, "feature_fraction": .85, "seed": 352,
        "deterministic": True, "force_col_wise": True, "verbosity": -1, "num_threads": 2,
    }, lgb.Dataset(z, label=y), num_boost_round=80)
    return Predictor(kind, transform, model)


@dataclass
class Model:
    trained_through: date
    future: Predictor
    adverse: Predictor
    order: Predictor
    adaptive: bool
    probabilities: dict
    horizon: int = MAX_HOLD_SESSIONS

    def export(self, path):
        data = {key: getattr(self, key).export() for key in ("future", "adverse", "order")}
        data.update(version=MODEL_VERSION, trained_through=str(self.trained_through),
                    features=FEATURES, execution=EXECUTION, adaptive=self.adaptive,
                    probabilities=self.probabilities, horizon=self.horizon)
        path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")


def load_model(path):
    raw = json.loads(path.read_text(encoding="utf-8"))
    if (raw.get("version") != MODEL_VERSION or tuple(raw.get("features", [])) != FEATURES
            or tuple(raw.get("execution", [])) != EXECUTION):
        raise ValueError("모델 버전 또는 팩터 목록 불일치")
    horizon = raw.get("horizon", MAX_HOLD_SESSIONS)
    if type(horizon) is not int or horizon not in HOLD_HORIZONS:
        raise ValueError("모델 보유기간 오류")
    predictors = []
    for key in ("future", "adverse", "order"):
        spec = raw[key]
        transform = Transform(**spec["transform"])
        payload = spec["payload"]
        if spec["kind"] == "lgbm":
            import lightgbm as lgb

            payload = lgb.Booster(model_str=payload)
        elif spec["kind"] != "ridge":
            raise ValueError("지원하지 않는 예측 모델")
        predictors.append(Predictor(spec["kind"], transform, payload))
    return Model(date.fromisoformat(raw["trained_through"]), *predictors,
                 raw["adaptive"], raw["probabilities"], horizon)


def forecast(x, menus, regime, model):
    """Return all model scores plus the chosen order for each stock on that day."""
    if not len(x):
        return []
    width = len(POLICIES) if model.adaptive else 1
    order_x = [execution_row(row, plan, policy) for row, menu in zip(x, menus)
               for plan, policy in zip(menu[:width], POLICIES)]
    upside = model.future.predict(x)
    downside = model.adverse.predict(x)
    order_net = model.order.predict(order_x)
    forecasts = []
    for i in range(len(x)):
        values = order_net[i * width:(i + 1) * width]
        order = max(range(width), key=values.__getitem__)
        policy = POLICIES[order]
        expected = values[order]
        risk = max(0., downside[i])
        odds = model.probabilities.get(f"{policy}/{regime}")
        forecasts.append(replace(menus[i][order], score=float(expected - RISK_PENALTY * risk),
                                 forecast_return=float(upside[i]), forecast_downside=float(risk),
                                 forecast_net=float(expected), execution_policy=policy,
                                 execution_odds=tuple(odds) if odds else None, regime=regime))
    return forecasts
