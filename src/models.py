from imblearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import RobustScaler
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from config import Seed
from scipy.stats import loguniform

#Time and amount are scaled 
Scaled_vals = ["Time", "Amount"]

#Our strategies for the sampler 
strategies = ["none", "cost_sensitive", "undersampling", "SMOTE" ] 

#list od models used
models = ["LR", "RF", "XGB"]


#Scale time and amount, then pass the features without any changes 

def make_preprocessor():
    return ColumnTransformer([("scale", RobustScaler(), Scaled_vals)], 
    remainder="passthrough")

#Return a untrained classifier by name
#cost-sensitive learning via class weights
def make_model(name, strategy, pos_weight = 1.0):

    cost = strategy == "cost_sensitive"
    weight = "balanced" if cost else None
    if name == "LR":
        return LogisticRegression(max_iter=1000, class_weight= weight, random_state=Seed)

    if name == "RF":
        return RandomForestClassifier(class_weight=weight, n_jobs=-1, random_state= Seed)

    if name == "XGB":
        return XGBClassifier(scale_pos_weight = pos_weight if cost else 1.0, n_jobs = -1, random_state = Seed)
    
    raise ValueError(f"Unknown model: {name}")

#resampler for the strategy or none if it does not resample
def make_sampler(strategy):
    if strategy == "undersampling":
        return RandomUnderSampler(random_state=Seed)
    if strategy == "SMOTE":
        return SMOTE(random_state=Seed)
    return None


#Preprocessing, resampling and then classifier
def build_pipeline(model_name, strategy = "none", pos_weight = 1.0):

    if strategy not in strategies: 
        raise ValueError("Error, not known {strategy}")
    
    steps = [("preprocess", make_preprocessor())]
    sampler = make_sampler(strategy)

    if sampler is not None:
        steps.append(("sampler", sampler))

    #resampling steps will go here in a bit 

    steps.append(("model", make_model(model_name, strategy, pos_weight)))
    return Pipeline(steps)

##The hyperparameter search space for each model
#Keys use the the model_ prefix because the classifier is the model inside the pipeline

def get_param_distributions(model_name):
    if model_name == "LR":
        return {"model__C": loguniform(1e-3, 1e2)}
    if model_name == "RF":
        return {
            "model__n_estimators": [100, 200],
            "model__max_depth": [None, 10, 20],
            "model__min_samples_leaf": [1,2,5],
            "model__max_features": ["sqrt", "log2"],
        }
    if model_name == "XGB":
        return{
            "model__n_estimators": [100, 200, 400],
            "model__max_depth": [3,4,6,8],
            "model__learning_rate": loguniform(0.01, 0.3),
            "model__subsample": [0.7, 0.85, 1.0],
            "model__colsample_bytree": [0.7, 0.85, 1.0],
            "model__min_child_weight": [1,3,5],
        }
    raise ValueError(f"Not known model: {model_name}")


#Loading and splitting the data, builds the logistic regresion pipelien
#with no resampling and cross validates it on the training set 
#after that, it prints the standard deviation and the mean of the PR-AUC Score

if __name__ == "__main__":
    from sklearn.model_selection import ParameterSampler

    for model_name in models:

        pipe = build_pipeline(model_name, "none")
        dist = get_param_distributions(model_name)
        params = next(iter(ParameterSampler(dist, n_iter=1, random_state= Seed)))
        pipe.set_params(**params)
        print(f"{model_name}: Ok -> {params}")

        
    #import time
    #from sklearn.model_selection import StratifiedKFold, cross_val_predict, ParameterSampler
   # from config import cv_folds
  #  from data import load_data, split_data
 #   from evaluate import compute_metrics, tune_threshold
#
   # df = load_data()
  #   cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state= Seed)
#   #legitimate to fraud ratio, used by/for XGBoost
#
  #  pos_weight = (y_train == 0).sum() / (y_train == 1).sum()
 #   print(f"scale_pos_weight for XGBoost: {pos_weight:.1f}")
#
 #   print(f"{'model':>5} {'strategy':>15} {'thresh':>7} {'pr_auc':>7} {'recall':>7} "
#          f"{'prec':>7} {'f2':>7} {'time':>7}")

    
    
    #for model_name in models:
    #    for strategy in strategies:
    #        start = time.perf_counter()
#
 #           pipe = build_pipeline(model_name, strategy, pos_weight)
#
 #           oof_proba = cross_val_predict(pipe, x_train, y_train, cv = cv, method="predict_proba")[:, 1]
#
 #           t = tune_threshold(y_train, oof_proba)
  #          m = compute_metrics(y_train, oof_proba, threshold= t)
#
 #           #Measure time it took from start to finish 
 #           elapsed = time.perf_counter() - start
#
 #           print(f" {model_name:>5} {strategy:>15} {t:>7.3f} {m['pr_auc']:>7.3f} "
  #              f"{m['recall']:>7.3f} {m['precision']:>7.3f} {m['f2']:>7.3f} {elapsed:>6.1f}s", flush= True)

        