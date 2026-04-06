import pandas as pd
import pulp
from .expected_points import predict_expected_points_hybrid
from thefuzz import process

async def optimize_squad(current_squad_names: list[str], budget: float, transfers_available: int):
    """
    Optimizes an FPL squad by suggesting transfers to maximize expected points.
    Uses fuzzy name matching to robustly identify players.

    Args:
        current_squad_names (list[str]): A list of the 15 player names in the user's current squad.
        budget (float): The user's remaining budget in the bank.
        transfers_available (int): The number of free transfers the user has.

    Returns:
        dict: A dictionary containing transfer suggestions and expected points gain.
    """
    try:
        # --- 1. Data Preparation ---
        all_players_data = await predict_expected_points_hybrid()
        if not all_players_data:
            print("Error: Could not get player predictions for optimization.")
            return None

        all_players_df = pd.DataFrame(all_players_data)
        
        # --- Fuzzy Name Matching ---
        official_names = all_players_df['full_name'].tolist()
        name_to_id = all_players_df.set_index('full_name')['id'].to_dict()
        
        current_squad_ids = []
        for name in current_squad_names:
            # Find the best match for the player's name
            best_match, score = process.extractOne(name, official_names)
            if score >= 75: # Using a confidence threshold
                player_id = name_to_id[best_match]
                current_squad_ids.append(player_id)
            else:
                print(f"Warning: Player '{name}' not found with high confidence. Skipping.")

        if len(current_squad_names) > 0 and len(current_squad_ids) / len(current_squad_names) < 0.8:
             print(f"Error: Could only find {len(current_squad_ids)}/{len(current_squad_names)} players. Aborting optimization.")
             return None

        player_data = all_players_df.set_index('id').to_dict('index')
        player_ids = list(player_data.keys())
        current_squad_set = set(current_squad_ids)

        current_squad_value = sum(player_data[p_id]['now_cost'] for p_id in current_squad_ids)
        total_budget = current_squad_value + budget

        # --- 2. Optimization Problem Definition ---
        prob = pulp.LpProblem("FPL_Squad_Optimization", pulp.LpMaximize)
        player_vars = pulp.LpVariable.dicts("player", player_ids, cat='Binary')

        prob += pulp.lpSum([player_data[i]['expected_points'] * player_vars[i] for i in player_ids]), "Total_Expected_Points"

        # --- 3. Constraints ---
        prob += pulp.lpSum([player_vars[i] for i in player_ids]) == 15, "Squad_Size"
        prob += pulp.lpSum([player_data[i]['now_cost'] * player_vars[i] for i in player_ids]) <= total_budget, "Budget"
        
        # Positional constraints
        prob += pulp.lpSum([player_vars[i] for i in player_ids if player_data[i]['element_type'] == 1]) == 2, "Goalkeepers"
        prob += pulp.lpSum([player_vars[i] for i in player_ids if player_data[i]['element_type'] == 2]) == 5, "Defenders"
        prob += pulp.lpSum([player_vars[i] for i in player_ids if player_data[i]['element_type'] == 3]) == 5, "Midfielders"
        prob += pulp.lpSum([player_vars[i] for i in player_ids if player_data[i]['element_type'] == 4]) == 3, "Forwards"

        # Team constraints (max 3 per team)
        team_ids = all_players_df['team'].unique()
        for t_id in team_ids:
            prob += pulp.lpSum([player_vars[i] for i in player_ids if player_data[i]['team'] == t_id]) <= 3, f"Team_{t_id}_Constraint"

        # Transfer constraint
        transfers_out = pulp.lpSum([1 - player_vars[p_id] for p_id in current_squad_ids])
        prob += transfers_out <= transfers_available, "Transfers_Constraint"

        # --- 4. Solve ---
        prob.solve(pulp.PULP_CBC_CMD(msg=0))

        if pulp.LpStatus[prob.status] != 'Optimal':
            print("Error: Optimal solution not found.")
            return None

        # --- 5. Extract and Format Results ---
        new_squad_ids = {i for i, var in player_vars.items() if var.varValue == 1}
        transfers_in_ids = [p for p in new_squad_ids if p not in current_squad_set]
        transfers_out_ids = [p for p in current_squad_set if p not in new_squad_ids]

        transfers_in_info = all_players_df[all_players_df['id'].isin(transfers_in_ids)][['full_name', 'now_cost']].to_dict('records')
        transfers_out_info = all_players_df[all_players_df['id'].isin(transfers_out_ids)][['full_name', 'now_cost']].to_dict('records')

        old_squad_xp = sum(player_data[p_id]['expected_points'] for p_id in current_squad_ids)
        new_squad_xp = pulp.value(prob.objective)
        points_gain = round(new_squad_xp - old_squad_xp, 2)

        return {
            "transfers_in": transfers_in_info,
            "transfers_out": transfers_out_info,
            "expected_points_gain": points_gain
        }

    except Exception as e:
        print(f"Error during squad optimization: {e}")
        return None