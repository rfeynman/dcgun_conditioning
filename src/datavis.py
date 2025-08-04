import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from datetime import timedelta
import os

def plot_data_from_files(file_definitions):
    """
    Reads data from multiple CSV files, processes it, and generates a two-panel plot
    with shared x-axis and dual y-axes for each panel.

    Args:
        file_definitions (list): A list of tuples, where each tuple contains
                                 (file_path, (start_percent, end_percent)).
    """
    # --- 1. Define all possible columns that might appear in the files ---
    # This helps in handling files where some columns might be missing.
    all_required_columns = [
        'Time',
        'glassmanDataXfer:hvPsVoltageMeasM',
        'gc1_diff',
        'gc2_diff',
        'gc3_diff',
        'gc4_diff',
        'GunCurrent.Avg',
        'peg-BL-cc:pressureM'
    ]

    all_data_frames = []
    last_end_time = timedelta(seconds=0)

    # --- 2. Loop through each file definition to read and process the data ---
    print("Processing files...")
    for file_path, percentages in file_definitions:
        try:
            # Read the current CSV file into a pandas DataFrame
            df = pd.read_csv(file_path)
            print(f"  - Successfully read {file_path}")

            # --- Slice the DataFrame based on the provided percentages ---
            start_percent, end_percent = percentages
            start_row = int(len(df) * start_percent / 100)
            end_row = int(len(df) * end_percent / 100)

            if start_row >= end_row:
                print(f"    - Warning: Invalid percentage range for {file_path}. Skipping file.")
                continue

            print(f"    - Using rows from index {start_row} to {end_row} ({start_percent}% to {end_percent}%).")
            # Slice the dataframe and reset the index so iloc[0] refers to the new start
            df = df.iloc[start_row:end_row].reset_index(drop=True)

            # --- Handle potentially missing columns ---
            # Check for each required column and add it as a column of NaNs if missing.
            for col in all_required_columns:
                if col not in df.columns:
                    print(f"    - Warning: Column '{col}' not found in {file_path}. Filling with NaN.")
                    df[col] = np.nan

            # --- 3. Process the 'Time' column to create a continuous timeline ---
            # Convert the 'Time' column from string to datetime objects
            df['Time'] = pd.to_datetime(df['Time'], errors='coerce')

            # Drop rows where time could not be parsed
            df.dropna(subset=['Time'], inplace=True)
            if df.empty:
                print(f"    - Warning: No valid timestamps found in the selected slice of {file_path}. Skipping.")
                continue

            # Calculate the time elapsed from the start of the current SLICED file
            time_delta = df['Time'] - df['Time'].iloc[0]

            # Create the continuous timeline by adding the duration of previous files
            df['CumulativeTime'] = time_delta + last_end_time

            # Update the last end time for the next file in the loop
            last_end_time = df['CumulativeTime'].iloc[-1] + timedelta(seconds=1)

            all_data_frames.append(df)

        except FileNotFoundError:
            print(f"  - Error: File not found at {file_path}. Skipping.")
        except Exception as e:
            print(f"  - Error processing {file_path}: {e}. Skipping.")

    if not all_data_frames:
        print("\nNo data was processed. Exiting.")
        return

    # --- 4. Combine all processed data into a single DataFrame ---
    print("\nCombining data from all files...")
    combined_df = pd.concat(all_data_frames, ignore_index=True)

    # Convert data columns to numeric, coercing errors to NaN
    for col in all_required_columns:
        if col != 'Time':
             combined_df[col] = pd.to_numeric(combined_df[col], errors='coerce')


    # --- 5. Calculate the values for plotting ---
    # Voltage in kV
    combined_df['Voltage_kV'] = combined_df['glassmanDataXfer:hvPsVoltageMeasM'] / 1000
    # Average Radiation
    radiation_cols = ['gc1_diff', 'gc2_diff', 'gc3_diff', 'gc4_diff']
    # Fill missing radiation data with 0 before calculating the mean
    combined_df['Radiation_Avg'] = combined_df[radiation_cols].fillna(0).mean(axis=1)


    # --- 6. Create the plots ---
    print("Generating plots...")
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(15, 10), sharex=True)
    fig.suptitle('Gun conditioning', fontsize=16)

    # Get the x-axis data in total seconds for plotting
    x_axis_seconds = combined_df['CumulativeTime'].dt.total_seconds()

    # --- Plot 1: Voltage and POF Current ---
    color1 = 'tab:blue'
    ax1.set_ylabel('Voltage [kV]', color=color1, fontsize=12)
    ax1.plot(x_axis_seconds, combined_df['Voltage_kV'], color=color1, label='Voltage')
    ax1.tick_params(axis='y', labelcolor=color1)
    ax1.grid(True, which='both', linestyle='--', linewidth=0.5)

    # Create a second y-axis for the first plot
    ax1_twin = ax1.twinx()
    color2 = 'tab:red'
    ax1_twin.set_ylabel('POF current [uA]', color=color2, fontsize=12)
    ax1_twin.plot(x_axis_seconds, combined_df['GunCurrent.Avg'], color=color2, label='POF Current')
    ax1_twin.tick_params(axis='y', labelcolor=color2)

    # --- Plot 2: Radiation and Vacuum ---
    color3 = 'tab:green'
    ax2.set_ylabel('Radiation', color=color3, fontsize=12)
    ax2.plot(x_axis_seconds, combined_df['Radiation_Avg'], color=color3, label='Radiation')
    ax2.tick_params(axis='y', labelcolor=color3)
    ax2.grid(True, which='both', linestyle='--', linewidth=0.5)

    # Create a second y-axis for the second plot
    ax2_twin = ax2.twinx()
    color4 = 'tab:purple'
    ax2_twin.set_ylabel('Vacuum [Torr]', color=color4, fontsize=12)
    ax2_twin.plot(x_axis_seconds, combined_df['peg-BL-cc:pressureM'], color=color4, label='Vacuum')
    ax2_twin.tick_params(axis='y', labelcolor=color4)
    # Use a logarithmic scale for vacuum pressure as it often spans several orders of magnitude
    ax2_twin.set_yscale('log')


    # --- 7. Format the shared X-axis ---
    # This function converts seconds into a "MM:SS" format for the tick labels
    def format_time(x, pos):
        minutes = int(x // 60)
        seconds = int(x % 60)
        return f'{minutes:02d}:{seconds:02d}'

    formatter = mticker.FuncFormatter(format_time)
    ax2.xaxis.set_major_formatter(formatter)
    ax2.set_xlabel('Time [Mins:Secs]', fontsize=12)

    # Improve layout and display the plot
    fig.tight_layout(rect=[0, 0, 1, 0.96]) # Adjust layout to make room for suptitle
    plt.show()
    print("\nPlot generation complete.")


# --- Main execution block ---
if __name__ == '__main__':
    # --- Define the directory where your data files are located ---
    data_directory = "/Users/wange/Coding/Python/ai_conditioning/gun_comm_data/gun_conditioning_comb"

    # --- Define the array of input files and their row percentages ---
    # Format: (filename, (start_percentage, end_percentage))
    input_file_definitions = [
        ("gun_voltage_10222020_hz_combined.csv",(10, 90)),
        ("gun_voltage_10232020_hz_combined.csv",(10, 78)),
        ("gun_voltage_10292020_hz_combined.csv",(35, 95)),
        ("gun_voltage_10302020_hz_combined.csv",(40, 70)),
        ("gun_voltage_11032020_hz_combined.csv",(10, 95)),
        ("gun_voltage_11042020_hz_combined.csv",(25, 90)),
        #("gun_voltage_11162020_hz_combined.csv",(10, 80)),
        ("gun_voltage_12182020_hz_combined.csv",(10,90)),
        ("gun_voltage_12222020_hz_combined.csv",(10,50)),
    ]

    # --- Construct the full file paths ---
    # This joins the directory path and filename for each file.
    full_file_paths_with_ranges = [
        (os.path.join(data_directory, fname), percentages)
        for fname, percentages in input_file_definitions
    ]

    # --- Call the main plotting function ---
    plot_data_from_files(full_file_paths_with_ranges)



