from matplotlib import pyplot as plt
import pandas as pd
import numpy as np


def compare(y_true: pd.DataFrame, y_pred: pd.DataFrame, x_axis: pd.DataFrame, x_label: str) -> None:
    fig = plt.figure(figsize=(16, 10))
    plt.scatter(x_axis, y_true, color='black', alpha=.75, label='True prices')
    plt.scatter(x_axis, y_pred, color='red', marker='x', label='Predicted prices')
    plt.grid(True, 'both')
    plt.legend()
    plt.xlabel(x_label)
    plt.ylabel('Prices')
    plt.title('True v. Predicted prices')
    plt.show()


def flatten(y: pd.DataFrame | pd.Series) -> np.ndarray:
    y_array = np.array(y)
    return np.ravel(y_array)
    