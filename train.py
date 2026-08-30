# The data set used in this example is from http://archive.ics.uci.edu/ml/datasets/Wine+Quality
# P. Cortez, A. Cerdeira, F. Almeida, T. Matos and J. Reis.
# Modeling wine preferences by data mining from physicochemical properties. In Decision Support Systems, Elsevier, 47(4):547-553, 2009.
import os
import warnings

import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split


def eval_metrics(actual, pred):
    rmse = np.sqrt(mean_squared_error(actual, pred))
    mae = mean_absolute_error(actual, pred)
    r2 = r2_score(actual, pred)
    return rmse, mae, r2


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    np.random.seed(40)

    wine_path = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "wine-quality.csv",
    )

    data = pd.read_csv(wine_path)

    train, test = train_test_split(data, random_state=40)

    train_x = train.drop(["quality"], axis=1)
    test_x = test.drop(["quality"], axis=1)

    train_y = train[["quality"]]
    test_y = test[["quality"]]

    lr = RandomForestRegressor(
        n_estimators=200,
        random_state=42
    )

    lr.fit(train_x, train_y.values.ravel())

    pred = lr.predict(test_x)

    rmse, mae, r2 = eval_metrics(test_y, pred)

    print("RandomForestRegressor (n_estimators=200)")
    print(f" RMSE: {rmse:.4f}")
    print(f" MAE : {mae:.4f}")
    print(f" R2 : {r2:.4f}")