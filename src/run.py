import sys
import time

import numpy as np
import pandas as pd 
from sklearn.model_selection import (
    RandomizedSearchCV, StratifiedKFold, cross_val_predict,)

from config import cv_folds, N_iter, results_dir, Seed
from data import load_data, split_data
from evaluate import compute_metrics, tune_threshold
from models import models, strategies, build_pipeline, get_param_distributions


#Tune, chose threshold, train the final model and then test it once 
def run_combination(model_name, strategy, x_train, y_train, x_test, y_test, cv, pos_weight, n_iter):
    #Hyperparameter tuning on the training set based on PR-AUC 
    search = RandomizedSearchCV(
        build_pipeline(model_name, strategy, pos_weight),
        get_param_distributions(model_name),
        n_iter= n_iter, scoring="average_precision", cv = cv,
        random_state=Seed, refit= False, n_jobs=1
    )
    search.fit(x_train, y_train)
    best_params = search.best_params_
    cv_mean = search.best_score_
    cv_std = search.cv_results_["std_test_score"][search.best_index_]

    #Decision threshold choosen on max f2 

    best_pipe = build_pipeline(model_name, strategy, pos_weight)
    best_pipe.set_params(**best_params)
    oof_proba = cross_val_predict(best_pipe, x_train, y_train, method="predict_proba")[:,1]
    threshold = tune_threshold(y_train, oof_proba)

    #final model trained on the whole trainig set + timed 
    start = time.perf_counter()
    best_pipe.fit(x_train, y_train)
    train_time = time.perf_counter() - start

    #Single evluation on the test set + also timed 

    start = time.perf_counter()
    test_proba = best_pipe.predict_proba(x_test)[:,1]
    pred_time = time.perf_counter() - start

    row = {
        "model": model_name,
        "strategy": strategy, 
        "threshold": threshold,
        "cv_pr_auc_mean": cv_mean,
        "cv_pr_auc_std": cv_std,
        **compute_metrics(y_test, test_proba, threshold),
        "train_time_s": train_time,
        "pred_time_s": pred_time, 
        "best_params": str(best_params)
    }
    return row, test_proba


if __name__ == "__main__":
    #2 configs, LR and XGB only check the script 

    quick = "--quick" in sys.argv
    n_iter = 2 if quick else N_iter
    models = ["LR", "XGB"] if quick else models

    results_dir.mkdir(parents=True, exist_ok=True)
    df = load_data()
    x_train, x_test, y_train, y_test = split_data(df)
    cv = StratifiedKFold(n_splits=cv_folds, shuffle = True, random_state = Seed)
    pos_weight = (y_train == 0).sum() / (y_train == 1).sum()

    rows = []
    probas = {"y_test": y_test.to_numpy()}

    for model_name in models:
        for strategy in strategies:
            start = time.perf_counter()
            row, test_proba = run_combination(
                model_name, strategy, x_train, y_train, x_test, y_test, cv, pos_weight, n_iter)
            rows.append(row)
            probas[f"{model_name}_{strategy}"] = test_proba

            #Save after every combination to not lose work if my laptop goes into sleep while doing the simulation
            pd.DataFrame(rows).to_csv(results_dir/ "results_table.csv", index= False)
            np.savez(results_dir / "test_probabilities.npz", **probas)

            print(f"{model_name:>4} {strategy:>15} |"
                  f"recall {row['recall']:.3f} prec {row['precision']:.3f}"
                  f"F2 {row['f2']:.3f} PR-AUC {row['pr_auc']:.3f} |"
                  f"{time.perf_counter()- start:.0f}s", flush=True)

    print("Finish/ended")

