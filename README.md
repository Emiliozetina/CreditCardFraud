**Comparing Models and Class Imbalance Strategies for Credit Card Fraud Detection**

Project for the *Ai methods and data mining class* 

The dataset analized is not directly inside this repository as it's not of my property but it can be found on.

Kaggle: https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud/data

--------------------------------------------------------------

The project compares three classifiers which are Logistic Regression, Random Forest and XGBoost with four class imbalance handling strategies (no resampling, random undersampling, cost sensitive learning and SMOTE) which gives a total of 12 combinations, every combination is tuned with the same pipeline, the metrics used to evaluate the performance are also suited to the severe class imbalance found in datasets such as the one analyzed here.

## Setup and requirements for running the project 

Conda was used for the environment, all the packages used can be found on the *environment.yml* file. 

As said at the start, this dataset does not belong to me in any way, shape or form and should be downloaded from the kaggle link found at the start of this README; instructions for how to drop it into the project can be found on the README inside of the *data* folder.

## How to run 

The ideal order to run the scripts in the project is as follows:

1. eda.py 
2. run.py 
3. plot.py 
4. missed.py

' -Eda handles the class distribution figure used on the paper.
' -Run is the actual experiment which, in my case, it took around two hours and half to run on a M1 Macbook Pro with 16gb of RAM.
' -Plot, as the name suggests, plots the figures based on the results from the run file 
' -Missed was worked on after the confusion matrix as, from what's seen after running it, all combinations of the tested classifieres and strategies miss certain frauds.

## Methods

Starting of with reproducibility all random processes use a fixed seed value of 42 which is stored in a variable called *Seed* on the *Config.py* file.

Testing was done on a Macbook M1 Macbook pro with 16 gb of RAM, as with most projects/tasks of this nature, training and prediction times will vary depending on the hardware.

Now, for the actual methods.

1. Duplicate rows are removed, the the data is split 80/20 (80% training, 20% testing)
2. *Time* and *Amount* are scaled with *Robust Scaler* in the model pipeline 
3. Resampling is applied oly to the training folds with an *imbalance learn* pipeline, not to test or validation data.
4. Hyperparameters are tuned with *RandomizedSearchCV*, this with 20 Configurations, stratified 5-fold cross validation and scored on PR-AUC.
5. The decision threshold is chosen on out of fold training predictions to try and max the f2-score
6. Each model is evaluated once on the test set

