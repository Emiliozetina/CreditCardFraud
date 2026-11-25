#Fixed values, seed, paths and other parameters

from pathlib import Path

#Seed
Seed = 42

#hyperparameter configurations tried per combination 
N_iter = 20

#paths
root = Path(__file__).resolve().parent.parent
data_path = root / "data" / "creditcard.csv"
results_dir = root / "results"
figures_dir = results_dir / "figures"

#Split of the data used for testing

TEST_SIZE = 0.2
cv_folds = 5