#EDA stands por Exploratory Data Analisis 

import matplotlib.pyplot as plt 

from config import figures_dir
from data import load_data

#Check missing values in the dataset 

def check_missing(df):
    n_missing = df.isnull().sum().sum()
    print(f"Missing values: {n_missing}")

#Bar chart of legitimate vs fraudulent transactions on log scale
def plot_class_distribution(df):
    counts = df["Class"].value_counts().sort_index()
    labels = ["Legitimate", "Fraud"]

    fig, ax = plt.subplots(figsize = (4,3))

    #Colors and labels
    bars = ax.bar(labels, counts.values, color = ["#696767", "#C00000"])
    ax.set_yscale("log")
    ax.set_ylim(bottom = 1, top = counts.max()* 10)
    ax.set_ylabel("Transactions (log scale)")

    #For exact count and percentege above each bar

    for bar, n in zip(bars, counts.values):
        ax.text(bar.get_x() + bar.get_width() / 2, n, f"{n:,}\n({n / len(df):.3%})",
                ha="center", va = "bottom", fontsize = 10)

    #Naming and closing 

    fig.tight_layout()
    fig.savefig(figures_dir / "class_distribution.png", dpi = 300)
    plt.close(fig)

    

#Check if the figures folder exists, loads the data, check missing values, plot class distribution and save it to figures
if __name__ == "__main__":
    figures_dir.mkdir(parents=True, exist_ok= True)
    df = load_data()
    check_missing(df)
    plot_class_distribution(df)
    print(f"Image saved to {figures_dir}")