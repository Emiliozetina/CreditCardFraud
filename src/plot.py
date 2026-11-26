import matplotlib.pyplot as plt 
import numpy as np 
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve

from config import figures_dir, results_dir
from models import models, strategies

#Display names 

Model_names = {"LR": "Logistic Regression", "RF": "Random Forest", "XGB" : "XGBoost"}
Strategy_names = {"none": "None", "cost_sensitive": "Cost-sensitive", "undersampling" : "Undersampling", "SMOTE" : "SMOTE"}

#just colors
Strategy_style = {
    "none": ("#05517C", "-"),
    "cost_sensitive": ("#EDBD54", "-"),
    "undersampling" : ("#1D9E00", ":"),
    "SMOTE": ("#CE3F8D", "-.")
    }


#One precision recall panel for each model, each curve represents a strategy
#This is for the graphs used in the report 
def plot_pr_curves(probas):
    y_test = probas ["y_test"]
    fig, axes = plt.subplots(1,3, figsize = (7.2, 2.6), sharey = True)

    for ax, model in zip(axes, models):
        for strategy in strategies:
            proba = probas[f"{model}_{strategy}"]
            precision, recall, _ = precision_recall_curve(y_test, proba)
            ap = average_precision_score(y_test, proba)
            color, style = Strategy_style[strategy]

            ax.plot(recall, precision, color = color, linestyle=style, linewidth = 1.2, 
                    drawstyle = "steps-post", label = f"{Strategy_names[strategy]} ({ap:.3f})")

        ax.set_title(Model_names[model], fontsize = 9)
        ax.set_xlabel("Recall")
        ax.set_xlim(0,1)
        ax.set_ylim(0, 1.02)
        ax.legend(fontsize = 7, loc = "lower left", 
                  title="PR-AUC", title_fontsize=7)

    axes[0].set_ylabel("Precision")
    fig.tight_layout()
    #300 DPI for better legibility
    fig.savefig(figures_dir / "pr_curves.png", dpi = 300)
    plt.close(fig)

#3 by 4 grids of test confucion matrices
def plot_confusion_matrices(results):
    fig, axes = plt.subplots(3,4, figsize=(7.2, 5.6))

    for i, model in enumerate(models):
        for j, strategy in enumerate(strategies):
            ax = axes[i,j]
            row = results[(results["model"]== model)
                          & (results["strategy"] == strategy)].iloc[0]
            cm = np.array([[row["tn"], row["fp"]], 
                           [row["fn"], row["tp"]]])

        #Color is the the share of each true class, text the raw counts 

            cm_norm = cm/cm.sum(axis = 1, keepdims = True)
            ax.imshow(cm_norm, cmap = "Blues", vmin = 0, vmax = 1)
            for r in range(2):
                for c in range(2):
                    ax.text(c, r, f"{cm[r,c]:,}", ha="center", va="center", fontsize=7,
                            color="white" if cm_norm[r,c] > 0.5 else "black")

            ax.set_xticks([0,1])
            ax.set_yticks([0,1])
            ax.set_xticklabels(["legit", "Fraud"] if i == 2 else [], fontsize = 7)
            ax.set_yticklabels(["legit", "Fraud"] if j == 0 else [], fontsize = 7)

            if i == 0: 
                ax.set_title(Strategy_names[strategy], fontsize = 8)
            if j == 0: 
                ax.set_ylabel(f"{Model_names[model]}\nTrue", fontsize = 8)
            if i ==2: 
                ax.set_xlabel("Predicted", fontsize =8)

    fig.tight_layout()
    fig.savefig(figures_dir / "confusion_matrices.png", dpi = 300)
    plt.close(fig)





if __name__ == "__main__":
    figures_dir.mkdir(parents=True, exist_ok= True)
    probas = np.load(results_dir/ "test_probabilities.npz")
    plot_pr_curves(probas)
    results = pd.read_csv(results_dir / "results_table.csv")
    plot_confusion_matrices(results)
    print("Saved to {figures_dir}")

