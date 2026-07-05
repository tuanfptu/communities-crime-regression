"""End-to-end regression pipeline for the UCI Communities and Crime dataset."""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


TARGET = "ViolentCrimesPerPop"
NON_PREDICTIVE = {"state", "county", "community", "communityname", "fold"}


def read_attribute_names(names_path: Path) -> list[str]:
    """Extract the ordered Weka attributes from communities.names."""
    attributes: list[str] = []
    pattern = re.compile(r"^@attribute\s+([^\s]+)", re.IGNORECASE)
    for line in names_path.read_text(encoding="utf-8", errors="replace").splitlines():
        match = pattern.match(line.strip())
        if match:
            attributes.append(match.group(1))
    if not attributes or attributes[-1] != TARGET:
        raise ValueError(f"Could not parse a valid schema ending in {TARGET!r}")
    return attributes


def load_dataset(data_path: Path, names_path: Path) -> pd.DataFrame:
    columns = read_attribute_names(names_path)
    frame = pd.read_csv(data_path, names=columns, na_values="?", low_memory=False)
    if frame.shape[1] != len(columns):
        raise ValueError(f"Expected {len(columns)} columns, received {frame.shape[1]}")
    return frame


def split_by_official_fold(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Use folds 1-8 for training and 9-10 for a deterministic holdout."""
    train = frame[frame["fold"].between(1, 8)].copy()
    test = frame[frame["fold"].between(9, 10)].copy()
    if train.empty or test.empty:
        raise ValueError("Official fold column did not produce non-empty train/test sets")
    return train, test


@dataclass
class RidgeRegressor:
    alpha: float = 10.0
    feature_names: list[str] | None = None
    medians: np.ndarray | None = None
    means: np.ndarray | None = None
    scales: np.ndarray | None = None
    coefficients: np.ndarray | None = None
    intercept: float = 0.0

    def _features(self, frame: pd.DataFrame) -> pd.DataFrame:
        numeric = frame.drop(columns=list(NON_PREDICTIVE | {TARGET}), errors="ignore")
        numeric = numeric.apply(pd.to_numeric, errors="coerce")
        if self.feature_names is None:
            self.feature_names = numeric.columns.tolist()
        return numeric.reindex(columns=self.feature_names)

    def fit(self, frame: pd.DataFrame) -> "RidgeRegressor":
        features = self._features(frame)
        self.medians = features.median().fillna(0.0).to_numpy(dtype=float)
        matrix = features.fillna(dict(zip(features.columns, self.medians))).to_numpy(dtype=float)
        self.means = matrix.mean(axis=0)
        self.scales = matrix.std(axis=0)
        self.scales[self.scales == 0] = 1.0
        standardized = (matrix - self.means) / self.scales
        target = frame[TARGET].to_numpy(dtype=float)
        self.intercept = float(target.mean())
        centered_target = target - self.intercept
        identity = np.eye(standardized.shape[1])
        self.coefficients = np.linalg.solve(
            standardized.T @ standardized + self.alpha * identity,
            standardized.T @ centered_target,
        )
        return self

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        if any(value is None for value in (self.medians, self.means, self.scales, self.coefficients)):
            raise RuntimeError("Model must be fitted before prediction")
        features = self._features(frame)
        matrix = features.fillna(dict(zip(features.columns, self.medians))).to_numpy(dtype=float)
        predictions = self.intercept + ((matrix - self.means) / self.scales) @ self.coefficients
        return np.clip(predictions, 0.0, 1.0)

    def to_dict(self) -> dict:
        return {
            "model": "ridge_regression",
            "alpha": self.alpha,
            "target": TARGET,
            "feature_names": self.feature_names,
            "medians": self.medians.tolist(),
            "means": self.means.tolist(),
            "scales": self.scales.tolist(),
            "coefficients": self.coefficients.tolist(),
            "intercept": self.intercept,
        }


def regression_metrics(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    residual = actual - predicted
    mse = float(np.mean(residual**2))
    denominator = float(np.sum((actual - actual.mean()) ** 2))
    return {
        "mae": float(np.mean(np.abs(residual))),
        "rmse": float(np.sqrt(mse)),
        "r2": float(1.0 - np.sum(residual**2) / denominator),
    }


def train_project(project_dir: Path, alpha: float = 10.0) -> dict:
    dataset_dir = project_dir / "communities_and_crime"
    frame = load_dataset(dataset_dir / "communities.data", dataset_dir / "communities.names")
    train, test = split_by_official_fold(frame)
    model = RidgeRegressor(alpha=alpha).fit(train)
    predictions = model.predict(test)
    metrics = regression_metrics(test[TARGET].to_numpy(dtype=float), predictions)

    output_dir = project_dir / "artifacts"
    output_dir.mkdir(exist_ok=True)
    (output_dir / "model.json").write_text(json.dumps(model.to_dict(), indent=2), encoding="utf-8")
    result = pd.DataFrame({
        "communityname": test["communityname"].astype(str).to_numpy(),
        "actual": test[TARGET].to_numpy(dtype=float),
        "predicted": predictions,
        "absolute_error": np.abs(test[TARGET].to_numpy(dtype=float) - predictions),
    })
    result.to_csv(output_dir / "predictions.csv", index=False)
    importance = pd.DataFrame({
        "feature": model.feature_names,
        "coefficient": model.coefficients,
        "absolute_coefficient": np.abs(model.coefficients),
    }).sort_values("absolute_coefficient", ascending=False)
    importance.to_csv(output_dir / "feature_importance.csv", index=False)
    report = {
        "dataset_rows": len(frame),
        "training_rows": len(train),
        "test_rows": len(test),
        "features": len(model.feature_names),
        "missing_values": int(frame.isna().sum().sum()),
        "split": "official fold 1-8 train, 9-10 test",
        "metrics": metrics,
        "note": "Coefficients describe association, not causation.",
    }
    (output_dir / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the Communities and Crime regression project")
    parser.add_argument("--alpha", type=float, default=10.0, help="Ridge regularization strength")
    parser.add_argument("--project-dir", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    report = train_project(args.project_dir.resolve(), args.alpha)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
