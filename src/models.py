from imblearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import RobustScaler
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler

from config import Seed

#Time and amount are scaled 
Scaled_vals = ["Time", "Amount"]

#Our strategies for the sampler 
strategies = ["none", "cost_sensitive", "undersampling", "SMOTE" ] 


#Scale time and amount, then pass the features without any changes 

def make_preprocessor():
    return ColumnTransformer([("scale", RobustScaler(), Scaled_vals)], 
    remainder="passthrough")

#Return a untrained classifier by name
#cost-sensitive learning via class weights
def make_model(name, strategy):
    weight = "balanced" if strategy == "cost_sensitive" else None
    if name == "LR":
        return LogisticRegression(max_iter=1000, class_weight= weight, random_state=Seed)
    raise ValueError(f"Unknown model: {name}")

#resampler for the strategy or none if it does not resample
def make_sampler(strategy):
    if strategy == "undersampling":
        return RandomUnderSampler(random_state=Seed)
    if strategy == "SMOTE":
        return SMOTE(random_state=Seed)
    return None


#Preprocessing, resampling and then classifier
def build_pipeline(model_name, strategy = "none"):

    if strategy not in strategies: 
        raise ValueError("Error, not known {strategy}")
    
    steps = [("preprocess", make_preprocessor())]
    sampler = make_sampler(strategy)

    if sampler is not None:
        steps.append(("sampler", sampler))

    #resampling steps will go here in a bit 

    steps.append(("model", make_model(model_name, strategy)))
    return Pipeline(steps)



#Loading and splitting the data, builds the logistic regresion pipelien
#with no resampling and cross validates it on the training set 
#after that, it prints the standard deviation and the mean of the PR-AUC Score

if __name__ == "__main__":
    from sklearn.model_selection import StratifiedKFold, cross_val_predict
    from config import cv_folds
    from data import load_data, split_data
    from evaluate import compute_metrics, tune_threshold

    df = load_data()
    x_train, x_test, y_train, y_test = split_data(df)
    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state= Seed)

    print(f"{'strategy':>15} {'thresh':>7} {'pr_auc':>7} {'recall':>7} "
          f"{'prec':>7} {'f2':>7}")

    for strategy in strategies:
        pipe = build_pipeline("LR", strategy)
        oof_proba = cross_val_predict(pipe, x_train, y_train, cv = cv, method="predict_proba")[:, 1]

        t = tune_threshold(y_train, oof_proba)
        m = compute_metrics(y_train, oof_proba, threshold= t)
        print(f"{strategy:>15} {t:>7.3f} {m['pr_auc']:>7.3f} "
              f"{m['recall']:>7.3f} {m['precision']:>7.3f} {m['f2']:>7.3f}")

        