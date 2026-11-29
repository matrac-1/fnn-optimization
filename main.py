# ============================================================================
#   Fully Connected Neural Networks
# ============================================================================
#
#   * Fully connected neural networks (FCNNs) can learn complex non-linear
#     relationships between process features and targets.
#
#   * Network architecture, activation function, and learning rate are
#     important hyperparameters that must be optimized.
#
#   * This example performs a simple grid search search over multiple
#     FCNN architectures and hyperparameter settings.
#
#   * Model performance is evaluated using RMSE and NRMSE on a held-out
#     test set.
#
# ============================================================================

import os
import random

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LinearRegression
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import train_test_split, ParameterGrid, KFold, GridSearchCV
import matplotlib.pyplot as plt
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, PolynomialFeatures

from classes import FullyConnectedNeuralNetwork
from functions import progress_bar

# Set random seeds for reproducibility
random.seed(0)
np.random.seed(0)
torch.manual_seed(0)

# Load the dataset
df = pd.read_csv(os.path.join("datasets", "dataset_cell_growth_7factor.csv"))

# Define input features and target variables
features = df.columns[3:]
targets = df.columns[:3]

# Convert DataFrame columns to NumPy arrays
x = df.loc[:, features].to_numpy()
y = df.loc[:, targets].to_numpy()

# Split the data into training and testing sets
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=0)
x_train_orig = x_train.copy()
y_train_orig = y_train.copy()
x_test_orig = x_test.copy()
y_test_orig = y_test.copy()

# Define the hyperparameter search space
param_grid = dict(
    hidden_layers=[
        (4,),
        (8,),
        (16,),
        (8,8),
        (16,8),
        (16,16),
        (8,8,8)
    ],

    activation=[
        "relu",
        "leakyrelu",
        "tanh",
        "sigmoid"
    ],

    learning_rate=[
        1e-2,
        1e-3,
        1e-4
    ],

    batch_size=[
        32,
        128,
        512,
        2048
    ],

    weight_decay=[
        0.0,
        1e-5,
        1e-4,
        1e-3
    ]
)

doHPOpt = False
if doHPOpt:
    # Track iterations for progress bar
    c_iter = 0
    n_iters = len(ParameterGrid(param_grid))

    # Records to export
    columns = list(param_grid.keys()) + ["target", "NRMSE","NRMSE Std. dev", "RMSE","RMSE Std. Dev"]
    records = []

    #Best parameter records to export\
    best_score = np.inf
    best_params = None

    # Train and evaluate every hyperparameter combination.
    # ParameterGrid enables GridSearchCV-type behavior.
    for hyperparameters in ParameterGrid(param_grid):

        # Initialize the model
        model = FullyConnectedNeuralNetwork(
            epochs= 50,
            verbose=False,
            random_state=0,
            **hyperparameters
        )

        # Fit the model to the training data
        model.fit(x_train, y_train)

        # Predict the test set targets
        y_pred = model.predict(x_test)

        # Calculate the interquartile range (IQR)
        iqr = np.quantile(y_test, q=0.75, axis=0) - np.quantile(y_test, q=0.25, axis=0)

        #NRMSE scores for that parameter
        nrmse_values = []

        # Calculate performance metrics for each target variable
        for j, target in enumerate(targets):
            # Compute RMSE
            rmse = root_mean_squared_error(y_test[:, j], y_pred[:, j])

            # Compute NRMSE using the IQR for normalization
            nrmse = rmse / iqr[j]
            nrmse_values.append(nrmse)

            # Compute RMSE Standard Devation
            rmse_values = [root_mean_squared_error(y_test[idx, j], y_pred[idx, j]) for idx in [np.random.choice(len(y_test), len(y_test), replace=True) for _ in range(1000)]]
            rmse_std = np.std(rmse_values)
            nrmse_std = rmse_std / iqr[j]

            record = tuple([hyperparameters[key] for key in columns[:len(hyperparameters)]] + [target, nrmse,nrmse_std, rmse, rmse_std])
            records.append(record)

        #Update to best_params if current set is better
        mean_nrmse = np.mean(nrmse_values)

        if mean_nrmse < best_score:
            best_score = mean_nrmse
            best_params = hyperparameters.copy()

        c_iter += 1
        progress_bar(c_iter, n_iters)

    df_export = pd.DataFrame.from_records(records, columns=columns)
    df_export.to_csv(os.path.join("tables", "table_grid_search.csv"), index=False)

    print("\nBest Parameters:")
    print(best_params)
    print(f"Best mean NRMSE: {best_score:.6f}")

#
#Following sections does 4-fold validation on optimized model
#

doCV = False
if doCV:
    kf = KFold(n_splits=4, shuffle=True, random_state=0)

    records_cv = []
    histories = []

    for fold, (train_idx, test_idx) in enumerate(kf.split(x), start=1):

        print(f"Fold {fold}/4")

        x_train, x_test = x[train_idx], x[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]

        model = FullyConnectedNeuralNetwork(epochs=50, verbose=False, random_state=0, **best_params)

        model.fit(x_train, y_train)
        y_pred = model.predict(x_test)

        histories.append(dict(
            loss_train=model.loss_train_history.copy(),
            loss_valid=model.loss_valid_history.copy()
        ))

        iqr = np.quantile(y_test, 0.75, axis=0) - np.quantile(y_test, 0.25, axis=0)

        for j, target in enumerate(targets):
            rmse = root_mean_squared_error(y_test[:, j], y_pred[:, j])
            records_cv.append((fold, target, rmse, rmse / iqr[j]))

    df_cv = pd.DataFrame(records_cv, columns=["Fold", "Target", "RMSE", "NRMSE"])

    df_summary = (
        df_cv.groupby("Target")
        .agg(
            RMSE_Mean=("RMSE", "mean"),
            RMSE_Std=("RMSE", "std"),
            NRMSE_Mean=("NRMSE", "mean"),
            NRMSE_Std=("NRMSE", "std")
        )
        .reset_index()
    )

    df_cv.to_csv(os.path.join("tables", "table_4fold_cv_results.csv"), index=False)
    df_summary.to_csv(os.path.join("tables", "table_4fold_cv_summary.csv"), index=False)

    print(df_summary)

    fig, axes = plt.subplots(2, 2, figsize=(10,8))

    for ax, history, fold in zip(axes.flatten(), histories, range(1,5)):
        ax.plot(history["loss_train"], label="Training Loss")
        ax.plot(history["loss_valid"], label="Validation Loss")
        ax.set_title(f"Fold {fold}")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Loss")
        ax.legend()
        ax.grid()

    plt.tight_layout()
    plt.savefig(os.path.join("figures", "figure_4fold_learning_curves.png"), dpi=300)
    plt.show()

#
#This section uses 3-fold cross validation to compare effect of hyperparameters of model error
#

#
# Hyperparameter sensitivity analysis (3-fold CV)
#

best_params = {
    "hidden_layers": (16, 16),
    "activation": "sigmoid",
    "learning_rate": 1e-2,
    "batch_size": 32,
    "weight_decay": 1e-3
}

doSensitivity = True
if doSensitivity:

    sensitivity_grid = {
        "hidden_layers": [
            (4,),
            (16,),
            (16,16), #optimal
            (16,16,16),
            (32,32,32)
        ],

        "activation": [
            "sigmoid", #optimal
            "tanh",
            "relu",
            "leakyrelu"
        ],

        "learning_rate": [
            1e-4,
            1e-3,
            1e-2, #optimal
            5e-2,
            1e-1
        ],

        "batch_size": [
            8,
            16,
            32, #optimal
            64,
            128
        ],

        "weight_decay": [
            1e-5,
            1e-4,
            1e-3, #optimal
            1e-2,
            1e-1
        ]
    }

    kf = KFold(n_splits=3, shuffle=True, random_state=0)

    records_cv2 = []

    for param_name, test_values in sensitivity_grid.items():

        print(f"\nTesting {param_name}")

        for value in test_values:

            params = best_params.copy()
            params[param_name] = value

            for fold, (train_idx, test_idx) in enumerate(kf.split(x), start=1):

                x_train, x_test = x[train_idx], x[test_idx]
                y_train, y_test = y[train_idx], y[test_idx]

                model = FullyConnectedNeuralNetwork(
                    epochs=50,
                    verbose=False,
                    random_state=0,
                    **params
                )

                model.fit(x_train, y_train)

                y_pred = model.predict(x_test)

                iqr = np.quantile(y_test, 0.75, axis=0) - np.quantile(y_test, 0.25, axis=0)

                for j, target in enumerate(targets):

                    rmse = root_mean_squared_error(
                        y_test[:, j],
                        y_pred[:, j]
                    )

                    nrmse = rmse / iqr[j]

                    records_cv2.append((
                        param_name,
                        str(value),
                        fold,
                        target,
                        rmse,
                        nrmse
                    ))


    df_sensitivity = pd.DataFrame(
        records_cv2,
        columns=[
            "Hyperparameter",
            "Value",
            "Fold",
            "Target",
            "RMSE",
            "NRMSE"
        ]
    )

    df_sensitivity_summary = (
        df_sensitivity
        .groupby(["Hyperparameter", "Value", "Target"])
        .agg(
            RMSE_Mean=("RMSE", "mean"),
            RMSE_Std=("RMSE", "std"),
            NRMSE_Mean=("NRMSE", "mean"),
            NRMSE_Std=("NRMSE", "std")
        )
        .reset_index()
    )

    df_sensitivity.to_csv(
        os.path.join(
            "tables",
            "table_hyperparameter_sensitivity_raw.csv"
        ),
        index=False
    )

    df_sensitivity_summary.to_csv(
        os.path.join(
            "tables",
            "table_hyperparameter_sensitivity_summary.csv"
        ),
        index=False
    )

    for param in df_sensitivity_summary["Hyperparameter"].unique():

        temp = df_sensitivity_summary[
            df_sensitivity_summary["Hyperparameter"] == param
            ]

        order = [str(v) for v in sensitivity_grid[param]]

        plt.figure(figsize=(6, 4))

        for target in targets:
            target_data = temp[
                temp["Target"] == target
                ].copy()

            target_data["Value"] = pd.Categorical(
                target_data["Value"],
                categories=order,
                ordered=True
            )

            target_data = target_data.sort_values("Value")

            plt.errorbar(
                range(len(target_data)),
                target_data["NRMSE_Mean"],
                yerr=target_data["NRMSE_Std"],
                marker="o",
                capsize=4,
                label=target
            )

        plt.xticks(
            range(len(order)),
            order,
            rotation=30
        )

        plt.xlabel(param)
        plt.ylabel("Mean NRMSE")
        plt.title(f"Effect of {param} on Model Error")
        plt.legend()
        plt.grid()

        plt.tight_layout()

        plt.savefig(
            os.path.join(
                "figures",
                f"figure_{param}_sensitivity.png"
            ),
            dpi=300
        )

        plt.close()

    print(df_sensitivity_summary)

doPoly = False
if doPoly:
    # model is created. polynomial features' degree is undefined to be optimized later
    polymodel = make_pipeline(StandardScaler(), PolynomialFeatures(include_bias=False), LinearRegression())

    # grid of hyperparameters (poly. degrees) to try
    param_grid = dict(polynomialfeatures__degree=[i for i in range(1, 6)])

    # gscv model is made and fitted. neg. RMSE and r^2 and found and rmse is used for the fitting metric of the model.
    # hyperparameter model performances
    poly_gscv = GridSearchCV(polymodel, param_grid=param_grid, cv=4,
                             scoring={"rmse": "neg_root_mean_squared_error", "r2": "r2"}, refit="rmse",
                             return_train_score=True)
    poly_gscv.fit(x_train_orig, y_train_orig)

    # results extraction for analysis of poly. model. results are first "converted" to pandas df.
    results_poly = pd.DataFrame(poly_gscv.cv_results_)
    print("Best degree:", poly_gscv.best_params_["polynomialfeatures__degree"])
    print("Best RMSE:", -poly_gscv.best_score_)

    # useful columns of results are put in its own df
    summary_poly = pd.DataFrame({
        "Poly. degree": results_poly["param_polynomialfeatures__degree"],
        "RMSE": -results_poly["mean_test_rmse"],
        "RMSE Std. dev.": results_poly["std_test_rmse"],
        "R²": results_poly["mean_test_r2"],
        "R² Std. dev.": results_poly["std_test_r2"]
    })

    # this code saves gridsearch cv scoring results into tables in a.csv format
    summary_poly.to_csv(os.path.join("tables", "poly_grid_search_CV_results.csv"), index=False)

    best_poly = poly_gscv.best_estimator_
    y_pred = best_poly.predict(x_test_orig)
    iqr = np.quantile(y_test_orig, 0.75, axis=0) - np.quantile(y_test_orig, 0.25, axis=0)
    records_poly = []

    for j, target in enumerate(targets):

        rmse = root_mean_squared_error(
            y_test_orig[:, j],
            y_pred[:, j]
        )

        nrmse = rmse / iqr[j]

        records_poly.append((
            target,
            rmse,
            nrmse
        ))

    df_poly_test = pd.DataFrame(
        records_poly,
        columns=[
            "Target",
            "RMSE",
            "NRMSE"
        ]
    )

    print("\nPolynomial Test-Set Performance")
    print(df_poly_test)

    df_poly_test.to_csv(
        os.path.join(
            "tables",
            "table_polynomial_test_performance.csv"
        ),
        index=False
    )
