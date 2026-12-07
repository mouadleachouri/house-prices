#!/usr/bin/env python
"""Preprocessing pipeline."""

from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import TargetEncoder
from sklearn.base import TransformerMixin
import argparse
import pandas as pd

from constants import TO_DROP, ENCODER


def get_args() -> argparse.Namespace:
    """Get parsed command line arguments."""
    parser = argparse.ArgumentParser()
    parser.add_argument("path")
    parser.add_argument("-t")
    parser.add_argument("-i", type=str, default="Id")
    parser.add_argument("-o", type=str, default="out.csv")
    return parser.parse_args()


class FeatureEngineer(TransformerMixin):
    def fit(self, X, y=None):
        return self

    def transform(self, X, y=None):
        X_copy = X.copy()
        X_copy["Age"] = X.YrSold - X.YearBuilt
        X_copy["RemodAge"] = X.YrSold - X.YearRemodAdd
        return X_copy


class FeatureDeleter(TransformerMixin):
    def __init__(self, features):
        self.features = features

    def fit(self, X, y=None):
        return self

    def transform(self, X, y=None):
        return X.drop(self.features, axis="columns")


class ManualEncoder(TransformerMixin):
    def __init__(self, encoder):
        self.encoder = encoder

    def fit(self, X, y=None):
        return self

    def transform(self, X, y=None):
        X_copy = X.copy()
        X_copy[list(self.encoder.keys())] = X[list(self.encoder.keys())].apply(
            lambda s: [self.encoder[s.name][x] for x in s]
        )
        return X_copy


class ManualImputer(TransformerMixin):
    def fit(self, X, y=None):
        return self

    def transform(self, X, y=None):
        X_copy = X.copy()
        X_copy.LotFrontage = X.LotFrontage.fillna(0.0)
        X_copy.MasVnrArea = X.MasVnrArea.fillna(X.MasVnrArea.mean())
        return X_copy


if __name__ == "__main__":
    args = get_args()
    X = pd.read_csv(args.path, index_col=args.i)
    if args.t:
        y, X = X[args.t], X.drop(args.t, axis="columns")
    pipeline = make_pipeline(
        FeatureEngineer(),
        FeatureDeleter(TO_DROP),
        ManualEncoder(ENCODER),
        ManualImputer(),
        TargetEncoder(),
    )
    X = pipeline.fit_transform(X, y)
