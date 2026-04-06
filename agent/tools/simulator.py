import pandas as pd
from thefuzz import process
from .expected_points import predict_expected_points_hybrid

async def compare_transfer_scenarios(current_squad_names: list[str], free_transfers: int, transfers_to_compare: list[dict]):
    """
    Compares several potential transfer scenarios based on player names for the next gameweek.
    Uses fuzzy matching to robustly identify players.
    """
    try:
        all_players_data = await predict_expected_points_hybrid()
        if not all_players_data:
            print("Error: Could not get player predictions for simulation.")
            return None
        
        all_players_df = pd.DataFrame(all_players_data)
        official_names = all_players_df['full_name'].tolist()
        name_to_id_map = all_players_df.set_index('full_name')['id'].to_dict()

        def get_id_from_name(name):
            best_match, score = process.extractOne(name, official_names)
            if score >= 75:
                return name_to_id_map[best_match]
            print(f"Warning: Could not find a confident match for player '{name}'. Skipping.")
            return None

        # Convert current squad names to IDs using fuzzy matching
        current_squad_ids = [get_id_from_name(name) for name in current_squad_names]
        current_squad_ids = [pid for pid in current_squad_ids if pid is not None]
        
        if len(current_squad_names) > 0 and len(current_squad_ids) / len(current_squad_names) < 0.8:
            print(f"Error: Could only find {len(current_squad_ids)}/{len(current_squad_names)} players. Aborting.")
            return None

        player_data = all_players_df.set_index('id').to_dict('index')
        current_squad_set = set(current_squad_ids)
        current_squad_xp = sum(player_data[p_id]['expected_points'] for p_id in current_squad_ids)

        results = []
        for scenario in transfers_to_compare:
            transfers_in_names = scenario.get('transfers_in', [])
            transfers_out_names = scenario.get('transfers_out', [])

            transfers_in_ids = [get_id_from_name(name) for name in transfers_in_names]
            transfers_out_ids = [get_id_from_name(name) for name in transfers_out_names]

            if None in transfers_in_ids or None in transfers_out_ids:
                print("Warning: A player in a scenario was not found. Skipping scenario.")
                continue

            if len(transfers_in_ids) != len(transfers_out_ids):
                continue

            new_squad_set = (current_squad_set - set(transfers_out_ids)).union(set(transfers_in_ids))
            if len(new_squad_set) != 15:
                continue

            num_transfers = len(transfers_in_ids)
            point_hit = max(0, (num_transfers - free_transfers)) * 4
            new_squad_xp = sum(player_data[p_id]['expected_points'] for p_id in new_squad_set)
            net_gain = (new_squad_xp - current_squad_xp) - point_hit

            results.append({
                "scenario_description": f"In: {', '.join(transfers_in_names)} / Out: {', '.join(transfers_out_names)}",
                "point_hit": point_hit,
                "net_expected_points_gain": round(net_gain, 2)
            })

        return sorted(results, key=lambda x: x['net_expected_points_gain'], reverse=True)

    except Exception as e:
        print(f"Error during scenario comparison: {e}")
        return None