import requests

def get_fpl_data():
    """
    Fetches general FPL bootstrap data and fixture data from the official FPL API.

    This function retrieves key information needed for analysis, including:
    - All gameweeks (ID, deadlines, current/next status)
    - All players (cost, points, position, team, status, etc.)
    - All teams (name, strength, etc.)
    - All player position types (GK, DEF, MID, FWD)
    - All fixtures (upcoming games, home/away, difficulty)

    Returns:
        dict: A dictionary containing 'events', 'players', 'teams', 'element_types', and 'fixtures' data.
              Returns None if the API request fails.
    """
    try:
        bootstrap_url = "https://fantasy.premierleague.com/api/bootstrap-static/"
        fixtures_url = "https://fantasy.premierleague.com/api/fixtures/"

        bootstrap_response = requests.get(bootstrap_url)
        bootstrap_response.raise_for_status()  # Raise an exception for bad status codes
        bootstrap_data = bootstrap_response.json()

        fixtures_response = requests.get(fixtures_url)
        fixtures_response.raise_for_status()
        fixtures_data = fixtures_response.json()

        return {
            "events": bootstrap_data["events"],
            "players": bootstrap_data["elements"],
            "teams": bootstrap_data["teams"],
            "element_types": bootstrap_data["element_types"],
            "fixtures": fixtures_data
        }
    except requests.exceptions.RequestException as e:
        print(f"Error fetching FPL data: {e}")
        return None
