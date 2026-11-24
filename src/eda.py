#EDA stands por Exploratory Data Analisis 

import matplotlib as plt 

from config import figures_dir
from data import load_data

#Check missing values in the dataset 

def check_missing(df):
    #later


#Bar chart of legitimate vs fraudulent transactions on log scale
def plot_class_distribution(df):
    #later


if __name__ == "__main__":
    figures_dir.mkdir(parents=True, exist_ok= True)
    df = load_data()
    check_missing(df)
    plot_class_distribution(df)
    print(f"Image saved to {figures_dir}")