import os
import requests
from .fpl_data import get_fpl_data

def get_my_fpl_team():
    """
    Fetches the user's current FPL squad, budget, and free transfers.

    This tool reads the user's manager ID from the .env file and hits the
    public FPL API endpoints to get their latest team data.

    Returns:
        dict: A dictionary containing 'squad_names', 'budget', and 'free_transfers',
              or None if an error occurs.
    """
    try:
        manager_id = os.getenv("FPL_MANAGER_ID")
        if not manager_id:
            print("Error: FPL_MANAGER_ID not found in .env file.")
            return None

        fpl_data = get_fpl_data()
        if not fpl_data:
            return None

        current_gw = None
        for event in fpl_data['events']:
            if event.get('is_current'):
                current_gw = event['id']
                break
        
        if not current_gw:
            for event in fpl_data['events']:
                if event.get('is_next'):
                    current_gw = event['id']
                    break

        if not current_gw:
            print("Error: Could not determine current gameweek.")
            return None

        picks_url = f"https://fantasy.premierleague.com/api/entry/{manager_id}/event/{current_gw}/picks/"
        response = requests.get(picks_url)
        response.raise_for_status()
        picks_data = response.json()

        squad_ids = [pick['element'] for pick in picks_data['picks']]
        
        player_map = {player['id']: player['web_name'] for player in fpl_data['players']}
        squad_names = [player_map.get(pid, "Unknown Player") for pid in squad_ids]

        budget = picks_data['entry_history']['bank'] / 10.0
        transfers_made = picks_data['entry_history']['event_transfers']
        
        free_transfers = 1 if transfers_made > 0 else 2

        return {
            "squad_names": squad_names,
            "budget": budget,
            "free_transfers": free_transfers
        }

    except Exception as e:
        print(f"Error fetching user FPL data: {e}")
        return None
