import pandas as pd
from tools.fpl_data import get_fpl_data

def main():
    """
    Fetches live FPL data and prints the column names for major data types.
    """
    print("Attempting to fetch live FPL data...")
    fpl_data = get_fpl_data()

    if not fpl_data:
        print("Failed to fetch FPL data.")
        return

    print("Data fetched successfully. Displaying available columns for each data type:")

    data_types_to_inspect = ['players', 'teams', 'fixtures', 'events']

    for data_type in data_types_to_inspect:
        if data_type in fpl_data and fpl_data[data_type]:
            # Get the first item to inspect its keys
            first_item = fpl_data[data_type][0]
            columns = list(first_item.keys())
            
            print(f"\n--- Columns for '{data_type}' ---")
            print(columns)
            print("-" * (20 + len(data_type)))
        else:
            print(f"\n--- No data found for '{data_type}' ---")


if __name__ == "__main__":
    main()