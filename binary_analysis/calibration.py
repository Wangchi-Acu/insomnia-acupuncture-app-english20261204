"""ProbabilityCalibrator最小部署实现；predict与训练管线完全一致。"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression


@dataclass
class ProbabilityCalibrator:
    method: str
    model: object
    threshold: float
    crossfit_proba: np.ndarray
    selection_report: Dict = field(default_factory=dict)

    @staticmethod
    def _new_model(method: str):
        if method == "identity":
            return None
        if method == "sigmoid":
            return LogisticRegression(C=1.0, solver="lbfgs", max_iter=2000)
        if method == "isotonic":
            return IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
        raise ValueError(f"未知校准方法：{method}")

    @staticmethod
    def _predict_one(method: str, model: object, raw_proba) -> np.ndarray:
        raw = np.clip(np.asarray(raw_proba, dtype=float), 1e-7, 1 - 1e-7)
        if method == "identity":
            return raw
        if method == "sigmoid":
            out = model.predict_proba(raw.reshape(-1, 1))[:, 1]
        else:
            out = model.predict(raw)
        return np.clip(np.asarray(out, dtype=float), 1e-7, 1 - 1e-7)

    def predict(self, raw_proba) -> np.ndarray:
        return self._predict_one(self.method, self.model, raw_proba)
