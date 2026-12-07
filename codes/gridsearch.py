import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
import xgboost as xgb
from sklearn.model_selection import GridSearchCV
from model import prepare_data, model_setup, model_scoring, features, outcome

data = prepare_data(validation_year=2024)
data = data[data.split != 'test'].copy()
x = data[features].copy()
y = data[outcome]

train_idx = np.where(data.split == 'train')[0]
val_idx = np.where(data.split == 'val')[0]
cv = [[train_idx, val_idx]]

pipeline = model_setup()
preprocess = pipeline.named_steps['preprocess']
preprocess.set_output(transform='pandas')
preprocess.fit(x.iloc[train_idx])
x = preprocess.transform(x)


parma_grid = [
    {'model': [LogisticRegression(max_iter=1000)], 'model__C': np.logspace(-4,4,10), 'model__l1_ratio': [0, 1], 'model__solver': ['liblinear', 'saga']},
    {'model': [RandomForestClassifier()], 'model__max_depth': range(1,11), 'model__min_samples_split': [2,5,10], 'model__min_samples_leaf': [1,2,4]},
    {'model': [SVC(probability=True)], 'model__C': [0.1, 1, 10, 100, 1000], 'model__gamma': [1, 0.1, 0.01, 0.001, 0.0001], 'model__kernel': ['rbf']},
    {'model': [xgb.XGBClassifier()], 'model__max_depth': range(1,11), 'model__learning_rate': [0.1, 0.01, 0.001], 'model__subsample': [0.5, 0.7, 1]}
]

gs = GridSearchCV(estimator=model_setup(), param_grid=parma_grid, cv=cv, verbose=1, scoring='neg_log_loss', n_jobs=-1)
gs.fit(x, y)

print('='*50)
print('results')
print('='*50)
print('Best model:')
print(gs.best_params_)
print('_'*100)
print('best score:')
print(gs.best_score_)
print('_'*100)
print('Result DF:')
results = pd.DataFrame(gs.cv_results_)
results = results.sort_values('rank_test_score')
print(results[['params', 'mean_test_score']])
print('='*100)