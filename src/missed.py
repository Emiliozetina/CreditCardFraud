import numpy as np 
import pandas as pd 

from config import results_dir
from models import models, strategies

#one row per combination, one column for test fraud.
#True = Combination missed that fraud 
def missed_fraud_matrix(probas, results):
    y_test = probas["y_test"]
    fraud_idx = np.where(y_test == 1)[0]
    names, rows = [], []

    for model in models:
        for strategy in strategies: 
            row = results[(results["model"] ==model) & (results["strategy"] == strategy)].iloc[0]
            proba = probas[f"{model}_{strategy}"]
            missed = proba[fraud_idx] < row["threshold"]

            #Sanity check 
            assert missed.sum() == row["fn"], f"Mismatch for {model}/{strategy}"

            names.append(f"{model}_{strategy}")
            rows.append(missed)

    return names, np.array(rows)


if __name__ == "__main__":
    probas = np.load(results_dir / "test_probabilities.npz")
    results = pd.read_csv(results_dir / "results_table.csv")
    names, missed = missed_fraud_matrix(probas, results)

    n_combos, n_frauds = missed.shape
    #Number of combinations that missed each fraud 
    times_missed = missed.sum(axis = 0) 

    print(f"Test frauds: {n_frauds}")
    print(f"Missed by all {n_combos} combinations:" f"{(times_missed == n_combos).sum()}")
    print(f"Missed by minumum one:  {(times_missed > 0).sum()}")
    print(f"Detected by all {(times_missed == 0).sum()}")

    print("Number of combinations that missed each fraud")
    counts = pd.Series(times_missed).value_counts().sort_index()
    for k, n in counts.items():
        print(f" missed by {k:>2} combinations: {n} frauds" )