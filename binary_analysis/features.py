"""DesignBuilder最小部署实现，与训练管线原始变量插补和特征重构口径一致。"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import List, Sequence

import pandas as pd

SEGMENT_CUTS = {"BPSQI": 14}


def resolve_raw_vars(feature: str) -> List[str]:
    match = re.fullmatch(r"(.+)_ge(\d+)", feature)
    if match and match.group(1) in SEGMENT_CUTS:
        return [match.group(1)]
    if "*" in feature:
        out: List[str] = []
        for part in feature.split("*"):
            out.extend(resolve_raw_vars(part))
        return out
    return [feature]


def raw_variables_for(features: Sequence[str]) -> List[str]:
    return sorted({value for feature in features for value in resolve_raw_vars(feature)})


def add_required_features(df: pd.DataFrame, features: Sequence[str]) -> pd.DataFrame:
    out = df.copy()
    new_columns = {}
    if any(f == "BPSQI_ge14" or "BPSQI_ge14" in f.split("*") for f in features):
        if "BPSQI" not in out.columns:
            raise ValueError("构造 BPSQI_ge14 需要原始变量 BPSQI")
        segment = (pd.to_numeric(out["BPSQI"], errors="coerce") >= 14).astype(float)
        if "BPSQI_ge14" in out.columns:
            out["BPSQI_ge14"] = segment
        else:
            new_columns["BPSQI_ge14"] = segment
    for feature in features:
        if "*" not in feature or feature in out.columns or feature in new_columns:
            continue
        parts = feature.split("*")
        for part in parts:
            if part not in out.columns and part not in new_columns:
                raise ValueError(f"构造 {feature} 缺少依赖变量 {part}")

        def get_column(part: str) -> pd.Series:
            return out[part] if part in out.columns else new_columns[part]

        values = pd.to_numeric(get_column(parts[0]), errors="coerce")
        for part in parts[1:]:
            values = values * pd.to_numeric(get_column(part), errors="coerce")
        new_columns[feature] = values
    if new_columns:
        out = pd.concat([out, pd.DataFrame(new_columns, index=out.index)], axis=1)
    return out


@dataclass
class DesignBuilder:
    features: List[str]
    raw_vars: List[str]
    medians: pd.Series

    @classmethod
    def fit(cls, df: pd.DataFrame, features: Sequence[str]) -> "DesignBuilder":
        features = list(features)
        raw_vars = raw_variables_for(features)
        missing = [c for c in raw_vars if c not in df.columns]
        if missing:
            raise ValueError(f"设计矩阵缺少原始变量：{missing[:20]}")
        raw = df[raw_vars].apply(pd.to_numeric, errors="coerce")
        return cls(features=features, raw_vars=raw_vars, medians=raw.median().fillna(0.0))

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        missing = [c for c in self.raw_vars if c not in df.columns]
        if missing:
            raise ValueError(f"推理数据缺少原始变量：{missing[:20]}")
        raw = df[self.raw_vars].apply(pd.to_numeric, errors="coerce").fillna(self.medians)
        built = add_required_features(raw, self.features)
        missing_features = [f for f in self.features if f not in built.columns]
        if missing_features:
            raise ValueError(f"无法构造特征：{missing_features[:20]}")
        return built[self.features].astype(float)
