import pandas as pd
import numpy as np
import xgboost as xgb
import json
import os
import asyncio
import aiohttp
from .fpl_data import get_fpl_data
from .fixture_analyzer import _build_fixture_matrix

# --- Load Model and Features ---
MODEL = None
MODEL_FEATURES = None
# Construct absolute paths to the model files
try:
    base_dir = os.path.dirname(os.path.abspath(__file__))
    MODEL_PATH = os.path.join(base_dir, '..', 'fpl_model.xgb')
    FEATURES_PATH = os.path.join(base_dir, '..', 'model_features.json')

    MODEL = xgb.Booster()
    MODEL.load_model(MODEL_PATH)
    with open(FEATURES_PATH, 'r') as f:
        MODEL_FEATURES = json.load(f)
except (xgb.core.XGBoostError, FileNotFoundError) as e:
    print(f"Warning: Could not load XGBoost model from {MODEL_PATH}. The agent will use a simple heuristic. Error: {e}")
    MODEL = None
    MODEL_FEATURES = None

async def _fetch_player_history(session, player_id):
    """Asynchronously fetches a single player's detailed history."""
    url = f"https://fantasy.premierleague.com/api/element-summary/{player_id}/"
    try:
        async with session.get(url) as response:
            response.raise_for_status()
            data = await response.json()
            return player_id, data.get('history', [])
    except aiohttp.ClientError as e:
        print(f"Error fetching history for player {player_id}: {e}")
        return player_id, []

async def _get_all_player_histories(player_ids):
    """Fetches histories for all provided player IDs concurrently."""
    async with aiohttp.ClientSession() as session:
        tasks = [_fetch_player_history(session, pid) for pid in player_ids]
        results = await asyncio.gather(*tasks)
        return {pid: history for pid, history in results}

def _regression_trend_prediction(player_history, k, next_gw_id, poly_degree: int = 1):
    """
    Fits a weighted polynomial regression model to the last k gameweeks.
    Includes safeguards against using a polynomial degree that is too high.
    """
    recent_gws = sorted([gw for gw in player_history if gw['round'] < next_gw_id], key=lambda x: x['round'], reverse=True)[:k]
    
    if len(recent_gws) < 2:
        return None

    # Safeguard: Ensure polynomial degree is not too high for the number of points
    safe_degree = min(poly_degree, len(recent_gws) - 1)
    if safe_degree < 1:
        safe_degree = 1 # At least linear

    gameweeks = np.array([gw['round'] for gw in recent_gws])
    points = np.array([gw['total_points'] for gw in recent_gws])

    # Give more weight to more recent gameweeks
    weights = np.arange(len(recent_gws), 0, -1)

    # Fit a weighted polynomial model
    try:
        coeffs = np.polyfit(gameweeks, points, safe_degree, w=weights)
    except np.linalg.LinAlgError:
        coeffs = np.polyfit(gameweeks, points, safe_degree)

    # Predict for the next gameweek
    poly_model = np.poly1d(coeffs)
    next_gw_pred = poly_model(next_gw_id)
    
    return max(0, next_gw_pred) # Ensure prediction is not negative

async def predict_expected_points_hybrid(k: int = 4, alpha: float = 0.9, poly_degree: int = 1):
    """
    Predicts expected points using a hybrid of an XGBoost model and a recent form regression.
    This version uses asynchronous calls to fetch player data concurrently.
    """
    # 1. Get base XGBoost predictions (this remains synchronous)
    xgb_results = predict_expected_points()
    if not xgb_results:
        return []

    fpl_data = get_fpl_data()
    if not fpl_data:
        return xgb_results

    def _get_next_gameweek(events):
        for event in events:
            if event.get('is_next'):
                return event['id']
        for event in events:
            if event.get('is_current'):
                return event['id'] + 1
        return None

    next_gw_id = _get_next_gameweek(fpl_data['events'])
    if not next_gw_id:
        return xgb_results

    # 2. Fetch all player histories concurrently
    player_ids = [p['id'] for p in xgb_results]
    all_histories = await _get_all_player_histories(player_ids)

    # 3. Iterate and apply hybrid logic with pre-fetched data
    hybrid_results = []
    for player in xgb_results:
        player_id = player['id']
        xgb_pred = player['expected_points']
        player_history = all_histories.get(player_id, [])
        
        reg_pred = _regression_trend_prediction(player_history, k, next_gw_id, poly_degree)

        if reg_pred is not None:
            final_xp = alpha * xgb_pred + (1 - alpha) * reg_pred
        else:
            final_xp = xgb_pred
        
        player['expected_points'] = round(final_xp, 2)
        hybrid_results.append(player)

    # 4. Sort by the new hybrid score
    hybrid_results.sort(key=lambda p: p['expected_points'], reverse=True)
    
    return hybrid_results

def predict_expected_points():
    """
    Predicts expected points (xP) for all players for the upcoming gameweeks.
    This tool uses a pre-trained XGBoost model.
    """
    try:
        fpl_data = get_fpl_data()
        if not fpl_data:
            return []

        players_df = pd.DataFrame(fpl_data['players'])
        
        if MODEL and MODEL_FEATURES:
            # --- 1. Prepare features required by the model ---
            stats_to_convert = ['form', 'ict_index', 'now_cost']
            for stat in stats_to_convert:
                players_df[stat] = pd.to_numeric(players_df[stat], errors='coerce')

            # --- Get Live Fixture Data ---
            def _get_next_gameweek(events):
                for event in events:
                    if event.get('is_next'):
                        return event['id']
                for event in events:
                    if event.get('is_current'):
                        return event['id'] + 1
                return None

            next_gw_id = _get_next_gameweek(fpl_data['events'])
            if not next_gw_id:
                raise ValueError("Could not determine next gameweek.")

            fixtures_df = pd.DataFrame(fpl_data['fixtures'])
            next_fixtures = fixtures_df[fixtures_df['event'] == next_gw_id]

            difficulty_map = {}
            was_home_map = {}
            for _, row in next_fixtures.iterrows():
                difficulty_map[row['team_h']] = row['team_h_difficulty']
                difficulty_map[row['team_a']] = row['team_a_difficulty']
                was_home_map[row['team_h']] = True
                was_home_map[row['team_a']] = False

            players_df['fixture_difficulty'] = players_df['team'].map(difficulty_map)
            players_df['was_home'] = players_df['team'].map(was_home_map)

            # Rename columns to match model's training columns
            rename_map = {
                'form': 'form_proxy',
                'ict_index': 'ict_index_lagged',
                'now_cost': 'value'
            }
            players_df.rename(columns=rename_map, inplace=True)

            for feature in MODEL_FEATURES:
                if feature not in players_df.columns:
                    players_df[feature] = 0
            
            players_df[MODEL_FEATURES] = players_df[MODEL_FEATURES].fillna(0)
            X_live = players_df[MODEL_FEATURES]
            
            # --- 2. Predict with XGBoost Model ---
            dmatrix_live = xgb.DMatrix(X_live)
            predictions = MODEL.predict(dmatrix_live)
            players_df['expected_points'] = np.round(predictions, 2)

        else:
            # Fallback heuristic
            players_df['expected_points'] = (
                pd.to_numeric(players_df['form'], errors='coerce').fillna(0) * 0.5 +
                pd.to_numeric(players_df['ict_index'], errors='coerce').fillna(0) * 0.5
            )

        # --- 3. Format and return results ---
        players_df['full_name'] = players_df['first_name'] + ' ' + players_df['second_name']
        teams_df = pd.DataFrame(fpl_data['teams'])
        positions_df = pd.DataFrame(fpl_data['element_types'])
        players_df = players_df.merge(teams_df[['id', 'name']], left_on='team', right_on='id', suffixes=('', '_team'))
        players_df.rename(columns={'name': 'team_name'}, inplace=True)
        players_df = players_df.merge(positions_df[['id', 'singular_name_short']], left_on='element_type', right_on='id', suffixes=('', '_pos'))
        players_df.rename(columns={'singular_name_short': 'position'}, inplace=True)

        # Rename 'value' back to 'now_cost' for consistent output
        players_df.rename(columns={'value': 'now_cost'}, inplace=True)

        result_df = players_df[[
            'id', 'full_name', 'team', 'team_name', 'element_type', 'position', 
            'now_cost', 'expected_points'
        ]].sort_values('expected_points', ascending=False).reset_index(drop=True)

        return result_df.to_dict('records')

    except Exception as e:
        print(f"Error in expected points predictor: {e}")
        return []