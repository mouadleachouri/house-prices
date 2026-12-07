import pandas as pd
import numpy as np
from typing import Callable
import inspect
from src.utils import flatten


def load_data(path: str) -> pd.DataFrame:
    return pd.read_csv(path, index_col='Id')

def target_label_split(data: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
    X, y = data.drop(columns='SalePrice'), flatten(data['SalePrice'])
    return X, y

def drop(data: pd.DataFrame, drop_cols: list[str]) -> pd.DataFrame:
    return data.drop(drop_cols, axis=1)

def one_hot(data: pd.DataFrame, onehot_cols: list[str]) -> pd.DataFrame:
    return pd.get_dummies(data, columns=onehot_cols, dtype=float)

def convert_types(data: pd.DataFrame) -> pd.DataFrame:
    return data.astype(float)

def impute(data: pd.DataFrame, impute_cols: list[str]) -> pd.DataFrame:
    data_ = data.copy(deep=True)
    for col in impute_cols:
        m = data[(data < float('inf')) & data.notna()][col].mean()
        data_[col] = data_[col].apply(lambda x: x if (x < float('inf')) and pd.notna(x) else m)
    return data_

def pipeline(X: pd.DataFrame, fns: list[Callable], **kwargs) -> pd.DataFrame:
    if not fns:
        return X

    fn = fns[0]
    sig = inspect.signature(fn)
    accepted_params = {
        k: v for k, v in kwargs.items()
        if k in sig.parameters or any(p.kind == p.VAR_KEYWORD for p in sig.parameters.values())
    }

    return pipeline(fn(X, **accepted_params), fns[1:], **kwargs)