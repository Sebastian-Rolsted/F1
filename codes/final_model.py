import fastf1
import pandas as pd
import numpy as np
import matplotlib.pylab as plt
import seaborn as sns
from IPython.display import display as dp
from fastf1.ergast import Ergast
import joblib
import time
from pathlib import Path
from wc_leader_predict import load_data
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from baseline_model import evaluation as eval_last_winner
from wc_leader_predict import evaluation as eval_wc_leader
from model import prepare_data, model_setup, train_model, model_scoring, add_predictions

fastf1.set_log_level('ERROR')

### Set up ###
data_dir = Path('/Users/Sebastian_Keller_Rolsted/ML_projekts/F1/data/')
code_dir = Path('/Users/Sebastian_Keller_Rolsted/ML_projekts/F1/codes')

features = ['wc_leader', 'form_driver_3_races', 'form_team_3_races', 'track_result_filled', 'track_avg3_result_filled', 'team_track_result_filled', 'driver_vs_team', 'team_form_vs_previerions_form', 'last3_start_vs_end']
outcome = 'winner'

def train_final_model(data):
    model = model_setup()
    train = data[data['split'] != 'test']
    model.fit(train[features], train[outcome])
    joblib.dump(model, code_dir / 'final_model.joblib')
    return model

def evaluate_final_model(data):
    data = data.copy()
    model = joblib.load(code_dir / 'final_model.joblib')

    test = data[data['split'] == 'test']
    is_test = data['split'] == 'test'
    data.loc[is_test, 'win_prob'] = model.predict_proba(test[features])[:,1]

    acc, picks = model_scoring(data, 'test')

    return acc, picks

if __name__ == '__main__':
    print('='*100)
    print('Starting the setup of the model')
    print('='*100)
    
    data = prepare_data() 
    model = train_final_model(data)
    test_acc, test_picks = evaluate_final_model(data)

    print('For the 2025 season (test season), the model have an acc of:')
    print(test_acc)

    # Modellens bud: én række pr. løb
    predicted = test_picks[['season', 'round', 'driver', 'win_prob']]
    predicted = predicted.rename(columns={'driver': 'predicted'})

    # De rigtige vindere: én række pr. løb
    actual = data[(data['split'] == 'test') & (data['winner'] == 1)]
    actual = actual[['season', 'round', 'driver']]
    actual = actual.rename(columns={'driver': 'actual_winner'})

    # Sæt dem sammen løb for løb
    comparison = pd.merge(predicted, actual, on=['season', 'round'])
    comparison['correct'] = comparison['predicted'] == comparison['actual_winner']

    print(comparison.to_string(index=False))

    print('-'*50)
    print('comparede to the baseline models:')
    last_winner_df = eval_last_winner(2025)
    last_winner_acc = last_winner_df['correct_acc'].iloc[0]/100
    wc_leader_df = eval_wc_leader(2025)
    wc_leader_acc =   wc_leader_df['correct_acc'].iloc[0]/100
    print('last winner acc:')
    print(last_winner_acc)
    print('wc leader acc:')
    print(wc_leader_acc)
    
    