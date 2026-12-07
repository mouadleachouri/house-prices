# house-prices

Two attempts at the Kaggle competition [House Prices - Advanced Regression Techniques](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques): predict the sale price of houses in Ames, Iowa, from 79 descriptive variables.

## v1-scripts (June 2025)

Feature selection by hand, then a tuned tree model.

- `notebooks/feature_selection.ipynb` keeps the categorical columns that correlate with the price (exterior, basement and kitchen quality, one-hot encoded), and drops one of each pair of numeric features correlated above 0.7.
- `notebooks/missing_values.ipynb` checks what is left to impute.
- `main.py` grid-searches a model on 75% of the training set and reports the RMSE on the other 25%. With the default grids, histogram gradient boosting gets a hold-out RMSE of about $26,900 and the random forest about $27,700.

```sh
cd v1-scripts
python main.py -m GB                                  # histogram gradient boosting
python main.py -m RF -e 100 300 -d 10 20 -s           # random forest, wider grid, write data/submission.csv
python main.py -h                                     # all options
```

## v2-pipeline (November-December 2025)

A rewrite as a scikit-learn pipeline, stopped before the modelling step.

- `notebooks/explore.ipynb` adds two features (age of the house and years since the last remodel), maps the ordinal quality ratings to numbers by hand, and removes features correlated above 0.7 with another one.
- `preprocess.py` chains those steps as custom transformers, followed by target encoding.
- `notebooks/preprocess.ipynb` tries a more generic encoder: one-hot encoding for categorical columns with up to 5 values, target encoding above that.

## Data

Not included. Download it from the [competition page](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques/data) and put `train.csv` and `test.csv` in the `data/` folder of the version you want to run.
