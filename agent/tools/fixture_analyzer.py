import pandas as pd
import numpy as np
from sklearn.decomposition import NMF
from itertools import combinations
from .fpl_data import get_fpl_data

def _get_next_gameweek(events):
    """Helper function to find the ID of the next gameweek."""
    for event in events:
        if event.get('is_next'):
            return event['id']
    for event in events:
        if event.get('is_current'):
            return event['id'] + 1
    return None

def _build_fixture_matrix(teams, fixtures, events, num_gameweeks=10):
    """Builds a normalized [Teams x Gameweeks] matrix of fixture difficulty."""
    next_gw = _get_next_gameweek(events)
    if next_gw is None:
        return None, None, None

    teams_df = pd.DataFrame(teams)
    fixtures_df = pd.DataFrame(fixtures)

    gameweeks = range(next_gw, next_gw + num_gameweeks)
    fixture_matrix = pd.DataFrame(index=teams_df['id'], columns=gameweeks)
    fixture_matrix.index.name = 'team_id'

    for team_id in teams_df['id']:
        for gw in gameweeks:
            team_fixture = fixtures_df[
                ((fixtures_df['team_h'] == team_id) | (fixtures_df['team_a'] == team_id)) &
                (fixtures_df['event'] == gw)
            ]
            if not team_fixture.empty:
                fixture = team_fixture.iloc[0]
                difficulty = fixture['team_h_difficulty'] if fixture['team_h'] == team_id else fixture['team_a_difficulty']
                normalized_score = 6 - difficulty
                fixture_matrix.loc[team_id, gw] = normalized_score
            else:
                fixture_matrix.loc[team_id, gw] = 0 # Blank GWs have a neutral score

    return fixture_matrix, teams_df, next_gw

def get_fixture_analysis(gameweek_range: int = 8, num_themes: int = 3):
    """
    Fetches FPL data and performs advanced fixture analysis using NMF.

    This single tool handles both data fetching and analysis to avoid data loss.
    It returns a simple difficulty ranking, NMF theme analysis, and rotation suggestions.

    Args:
        gameweek_range (int): The number of upcoming gameweeks to analyze.
        num_themes (int): The number of latent fixture themes to discover.

    Returns:
        dict: A dictionary containing 'team_difficulty_ranking', 'nmf_analysis',
              and 'rotation_suggestions', or None if an error occurs.
    """
    fpl_data = get_fpl_data()
    if not fpl_data or not all(k in fpl_data for k in ['events', 'teams', 'fixtures']):
        return None

    fixture_matrix, teams_df, next_gw = _build_fixture_matrix(
        fpl_data['teams'], fpl_data['fixtures'], fpl_data['events'], num_gameweeks=gameweek_range
    )

    # 1. Simple team difficulty ranking (for downstream tools)
    team_difficulty = fixture_matrix.sum(axis=1).to_frame('total_score').reset_index()
    team_difficulty = team_difficulty.merge(teams_df[['id', 'name']], left_on='team_id', right_on='id')
    team_difficulty = team_difficulty.sort_values('total_score', ascending=False)[['name', 'total_score']]

    # 2. NMF Analysis
    nmf = NMF(n_components=num_themes, init="nndsvd", random_state=42, max_iter=1000)
    W = nmf.fit_transform(fixture_matrix)  # Team loadings
    H = nmf.components_              # Fixture themes

    W_df = pd.DataFrame(W, index=fixture_matrix.index).merge(teams_df[['id', 'name']], left_index=True, right_on='id')

    nmf_analysis = []
    theme_champions = []
    for i in range(num_themes):
        theme_champion_row = W_df.sort_values(by=i, ascending=False).iloc[0]
        champion_name = theme_champion_row['name']
        theme_champions.append(champion_name)

        peak_gw = np.argmax(H[i]) + next_gw
        theme_desc = f"Theme {i + 1} (championed by {champion_name}) features a strong run of fixtures peaking around Gameweek {peak_gw}."
        
        strong_teams = W_df[W_df[i] > W_df[i].quantile(0.75)]['name'].tolist()

        nmf_analysis.append({
            "theme": f"Theme {i + 1}",
            "description": theme_desc,
            "strongest_team": champion_name,
            "other_strong_teams": strong_teams
        })

    # 3. Rotation Suggestions from NMF theme champions
    rotation_suggestions = []
    for team1, team2 in combinations(theme_champions, 2):
        if team1 != team2:
            rotation_suggestions.append(f"{team1} and {team2}")

    return {
        "team_difficulty_ranking": team_difficulty.to_dict('records'),
        "nmf_analysis": nmf_analysis,
        "rotation_suggestions": rotation_suggestions
    }
