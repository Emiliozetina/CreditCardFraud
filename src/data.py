#Data loading and splitting for training and testing 

import pandas as pd 
from sklearn.model_selection import train_test_split

from config import data_path, Seed, TEST_SIZE


#Loads the CSV and gets rid of duplicate lines 

def load_data():
    df = pd.read_csv(data_path)
    n_before = len(df)
    df = df.drop_duplicates()
    print(f"Duplicates dropped: {n_before - len(df)}")
    return df 

#Split for train/test 

def split_data(df):
    x = df.drop(columns="Class")
    y = df["Class"]
    return train_test_split(x, y, test_size= TEST_SIZE, stratify=y, random_state= Seed)

if __name__ == "__main__":
    df = load_data()
    print(f"Lines: {len(df)} | fraud: {df['Class'].sum()}"
          f"({df['Class'].mean():.3%})"  )

    x_train, x_test, y_train, y_test = split_data(df)
    print(f"Train: {len(x_train)} | frauds: {y_train.sum()}")  
    print(f"Test: {len(x_test)} | frauds: {y_test.sum()}")  

