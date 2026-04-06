import pandas as pd
import xgboost as xgb
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import mean_squared_error
import json
import numpy as np

def create_fixture_difficulty_map(fixtures_df):
    """Creates a lookup for fixture difficulty from the fixtures data."""
    home_df = fixtures_df[['event', 'team_h', 'team_h_difficulty']].copy()
    home_df.rename(columns={'team_h': 'team', 'team_h_difficulty': 'difficulty'}, inplace=True)
    home_df['was_home'] = True

    away_df = fixtures_df[['event', 'team_a', 'team_a_difficulty']].copy()
    away_df.rename(columns={'team_a': 'team', 'team_a_difficulty': 'difficulty'}, inplace=True)
    away_df['was_home'] = False

    difficulty_lookup_df = pd.concat([home_df, away_df])
    difficulty_lookup_df.drop_duplicates(subset=['event', 'team'], keep='first', inplace=True)
    return difficulty_lookup_df.set_index(['event', 'team'])

def train_model():
    """
    Loads data, engineers features, performs a grid search for the best XGBoost
    hyperparameters, and saves the final model and feature list.
    """
    print("Loading historical data...")
    try:
        main_df = pd.read_csv("data/fpl_training.csv")
        fixtures_df = pd.read_csv("data/fixtures.csv")
        teams_df = pd.read_csv("data/teams.csv")
    except FileNotFoundError as e:
        print(f"Error: {e}. Please ensure all required data files are in the data/ directory.")
        return

    print("Performing feature engineering...")
    difficulty_lookup = create_fixture_difficulty_map(fixtures_df)
    name_to_id_map = teams_df.set_index('name')['id'].to_dict()

    def get_difficulty(row):
        team_id = name_to_id_map.get(row['player_team'])
        if team_id is None: return np.nan
        lookup_key = (row['round'], team_id)
        return difficulty_lookup.loc[lookup_key]['difficulty'] if lookup_key in difficulty_lookup.index else np.nan

    main_df['fixture_difficulty'] = main_df.apply(get_difficulty, axis=1)
    main_df.sort_values(by=['player_name', 'round'], inplace=True)
    main_df['form_proxy'] = main_df.groupby('player_name')['total_points'].transform(
        lambda x: x.shift(1).rolling(4, min_periods=1).mean()
    )
    main_df['ict_index_lagged'] = main_df.groupby('player_name')['ict_index'].shift(1)

    feature_columns = ['value', 'was_home', 'fixture_difficulty', 'form_proxy', 'ict_index_lagged']
    target_column = 'total_points'
    
    main_df.dropna(subset=feature_columns + [target_column], inplace=True)

    X = main_df[feature_columns]
    y = main_df[target_column]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    print("Starting hyperparameter grid search... (This may take a while)")
    param_grid = {
        'max_depth': [3, 5],
        'learning_rate': [0.05, 0.1],
        'n_estimators': [500, 1000],
        'subsample': [0.8, 1.0],
        'colsample_bytree': [0.8, 1.0]
    }
    xgb_reg = xgb.XGBRegressor(objective='reg:squarederror', random_state=42, n_jobs=-1)
    grid_search = GridSearchCV(
        estimator=xgb_reg, 
        param_grid=param_grid, 
        scoring='neg_root_mean_squared_error', 
        cv=3, 
        verbose=2
    )
    grid_search.fit(X_train, y_train)

    print(f"Best parameters found: {grid_search.best_params_}")
    model = grid_search.best_estimator_

    preds = model.predict(X_test)
    rmse = np.sqrt(mean_squared_error(y_test, preds))
    print(f"Model training complete. Validation RMSE with best model: {rmse:.4f}")

    model_filename = "fpl_model.xgb"
    features_filename = "model_features.json"
    print(f"Saving best model to {model_filename}...")
    model.save_model(model_filename)

    print(f"Saving feature list to {features_filename}...")
    with open(features_filename, 'w') as f:
        json.dump(feature_columns, f)
    
    print("\nTraining process complete.")

if __name__ == "__main__":
    train_model()
