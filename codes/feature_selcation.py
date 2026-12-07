import pandas as pd
import numpy as np
from sklearn.feature_selection import SequentialFeatureSelector
from model import prepare_data, model_setup, features, outcome
from mlxtend.feature_selection import SequentialFeatureSelector as SFS
from mlxtend.plotting import plot_sequential_feature_selection as plot_sfs
import matplotlib.pyplot as plt

dev = prepare_data(validation_year=2024).reset_index(drop = True)
df = dev[dev.split != 'test'].copy()

x = df[features].copy()
y = df[outcome]



train_idx = np.where(df.split == 'train')[0]
val_idx = np.where(df.split == 'val')[0]
cv = [[train_idx, val_idx]]

pipeline = model_setup()
preprocess = pipeline.named_steps['preprocess']
preprocess.set_output(transform='pandas')
preprocess.fit(x.iloc[train_idx])
x = preprocess.transform(x)

sfs = SFS(estimator=model_setup(), forward=True, floating=True, k_features='best', scoring='neg_log_loss', cv=cv, verbose=0)
sfs.fit(x,y)

print(sfs.k_feature_names_)
print(sfs.k_features)
print(sfs.k_score_)
results = pd.DataFrame.from_dict(sfs.get_metric_dict()).T
print(results[['feature_names', 'avg_score']])