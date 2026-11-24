#Here goes the weird part 

from sklearn.metrics import(
    accuracy_score, average_precision_score, confusion_matrix, f1_score,
    fbeta_score, matthews_corrcoef, precision_score, recall_score, roc_auc_score
)


#the function compute_metrics, as the name suggests, defines most of the relevant evaluation metrics
#y_proba predicts probablity of fraud 
#Treshold calculates the probablity at or above which a transaction is flagged as fraud 


def compute_metrics(y_true, y_proba, threshold=0.5):

    y_pred = (y_proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()


    return{
        "recall": recall_score(y_true, y_pred, zero_division= 0),
        "precision": precision_score(y_true, y_pred, zero_division= 0),
        "f1": f1_score(y_true, y_pred, zero_division= 0),
        #A beta of 2 is used because of the importance of recall in 
        #this scenario as said in the paper/report
        "f2": fbeta_score(y_true, y_pred, beta = 2, zero_division= 0),
        "mcc": matthews_corrcoef(y_true, y_pred),
        "pr_auc": average_precision_score(y_true, y_proba),
        "roc_auc": roc_auc_score(y_true, y_proba),
        "accuracy": accuracy_score(y_true, y_pred),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn
    }


if __name__ == "__main__":
    from sklearn.model_selection import StratifiedKFold, cross_val_predict
    from config import cv_folds, Seed
    from data import load_data, split_data
    from models import build_pipeline

    ##Data loading and splitting
    df = load_data()
    x_train, x_trst, y_train, y_test = split_data(df)

    pipe = build_pipeline("LR", "none")
    cv = StratifiedKFold(n_splits=cv_folds, shuffle= True, random_state=Seed)


    #Each transaction gets scored by a model that was trained without it 
    #so the probabilities don't get infliated by a model memorising 

    oof_proba = cross_val_predict(pipe, x_train, y_train, cv = cv, method="predict_proba")[:, 1]


    metrics = compute_metrics(y_train, oof_proba)
    for name, value in metrics.items():
        if isinstance(value, float):
            print(f"{name:>10}: {value:.3f}")
        else: 
            print(f"{name:>10}: {value}")

