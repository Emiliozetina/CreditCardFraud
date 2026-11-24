from imblearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import RobustScaler

from config import Seed

#Time and amount are scaled 
Scaled_vals = ["Time", "Amount"]


#Scale time and amount, then pass the features without any changes 

def make_preprocessor():
    return ColumnTransformer([("scale", RobustScaler(), Scaled_vals)], 
    remainder="passthrough")

#Return a untrained classifier by name
def make_model(name):
    if name == "LR":
        return LogisticRegression(max_iter=1000, random_state=Seed)
    raise ValueError(f"Unknown model: {name}")

#Preprocessing, resampling and then classifier
def build_pipeline(model_name, stragegy = "none"):
    steps = [("preprocess", make_preprocessor())]

    #resampling steps will go here in a bit 

    steps.append(("model", make_model(model_name)))
    return Pipeline(steps)



#Loading and splitting the data, builds the logistic regresion pipelien
#with no resampling and cross validates it on the training set 
#after that, it prints the standard deviation and the mean of the PR-AUC Score

if __name__ == "__main__":
    from sklearn.model_selection import StratifiedKFold, cross_val_score
    from config import cv_folds
    from data import load_data, split_data

    df = load_data()
    x_train, x_test, y_train, y_test = split_data(df)

    pipe = build_pipeline("LR", "none")
    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state= Seed)
    scores = cross_val_score(pipe, x_train, y_train, cv = cv, scoring= "average_precision")

    #:.3f is used to have less unnecesariy decimals when checking the PR-AUC
    print(f"LR / none - PR-AUC (CV): {scores.mean():.3f} +/- {scores.std():.3f} ")