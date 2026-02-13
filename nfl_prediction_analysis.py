import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression
from fpdf import FPDF
import nflreadpy as nfl
import os

# --- Configuration ---
YEAR = 2025
HVPKOD_BASE_URL = "https://raw.githubusercontent.com/hvpkod/NFL-Data/main/NFL-data-Players"

# --- Data Loading ---

def get_projections(year):
    print(f"Fetching {year} Projections from hvpkod...")
    all_projections = []
    positions = ['QB', 'RB', 'WR', 'TE']
    
    # Iterate through weeks 1-18
    for week in range(1, 19): 
        for pos in positions:
            url = f"{HVPKOD_BASE_URL}/{year}/{week}/projected/{pos}_projected.csv"
            try:
                # Read CSV directly from URL
                df = pd.read_csv(url)
                df['Week'] = week
                df['Season'] = year
                
                # Rename columns to standardized format
                rename_map = {
                    'PlayerName': 'player_name',
                    'PlayerWeekProjectedPts': 'projected_points',
                    'PassingYDS': 'proj_pass_yds',
                    'PassingTD': 'proj_pass_td',
                    'PassingInt': 'proj_pass_int',
                    'RushingYDS': 'proj_rush_yds',
                    'RushingTD': 'proj_rush_td',
                    'ReceivingYDS': 'proj_rec_yds',
                    'ReceivingTD': 'proj_rec_td',
                    'ReceivingRec': 'proj_rec',
                    'Fum': 'proj_fumble'
                }
                
                # Check which columns exist before renaming
                available_cols = [c for c in rename_map.keys() if c in df.columns]
                df = df.rename(columns={k:v for k,v in rename_map.items() if k in available_cols})
                
                # Create 'player_name_clean' for merging
                if 'player_name' in df.columns:
                    df['player_name_clean'] = df['player_name'].astype(str).str.replace(r' (II|Jr\.|III|Sr\.)$', '', regex=True).str.replace('.', '', regex=False).str.lower().str.strip()
                
                # Ensure all necessary columns exist (fill with 0 if missing)
                stat_cols = ['proj_pass_yds', 'proj_pass_td', 'proj_pass_int',
                                 'proj_rush_yds', 'proj_rush_td', 'proj_rec_yds', 'proj_rec_td', 'proj_rec']
                
                # projected_points is already handled by rename or created if missing
                if 'projected_points' not in df.columns:
                    df['projected_points'] = 0

                for col in stat_cols:
                    if col not in df.columns:
                        df[col] = 0
                
                keep_cols = ['player_name_clean', 'Week', 'Season', 'Pos', 'Team', 'projected_points'] + stat_cols
                # Filter for existing columns only
                keep_cols = [c for c in keep_cols if c in df.columns]
                
                # Remove duplicates from keep_cols list just in case
                keep_cols = list(dict.fromkeys(keep_cols))

                all_projections.append(df[keep_cols])
                
            except Exception as e:
                continue

    if not all_projections:
        print("No projection data found.")
        return pd.DataFrame()
    
    final_df = pd.concat(all_projections, ignore_index=True)
    # Fill NaNs with 0 for stats
    final_df = final_df.fillna(0)
    return final_df

def get_actuals(year):
    print(f"Fetching {year} Actuals using nflreadpy...")
    try:
        # Load player stats for the season
        # nflreadpy uses 'load_player_stats'
        df_pl = nfl.load_player_stats(seasons=[year])
        
        # Check if empty (Polars)
        if df_pl.height == 0:
            print("  nflreadpy returned empty dataframe. Trying 2024 as fallback...")
            df_pl = nfl.load_player_stats(seasons=[2024])
            if df_pl.height == 0:
                return pd.DataFrame()
            print("  Using 2024 data instead.")

        # Convert to pandas
        df = df_pl.to_pandas()

        # Normalize names
        if 'player_display_name' in df.columns:
             df['player_name_clean'] = df['player_display_name'].astype(str).str.replace(r' (II|Jr\.|III|Sr\.)$', '', regex=True).str.replace('.', '', regex=False).str.lower().str.strip()
        
        # Rename for merging
        # nflreadpy cols: week, fantasy_points, fantasy_points_ppr, etc.
        df = df.rename(columns={
            'week': 'Week',
            'fantasy_points_ppr': 'actual_points'
        })
        
        return df
    except Exception as e:
        print(f"Error fetching actuals: {e}")
        return pd.DataFrame()

# --- Analysis & Reporting ---

def analyze_and_report(proj_df, act_df):
    print("Merging Data...")
    
    # Ensure types match for merging
    proj_df['Week'] = proj_df['Week'].astype(int)
    act_df['Week'] = act_df['Week'].astype(int)

    # Drop duplicates
    proj_df = proj_df.sort_values('projected_points', ascending=False).drop_duplicates(subset=['player_name_clean', 'Week'])
    act_df = act_df.sort_values('actual_points', ascending=False).drop_duplicates(subset=['player_name_clean', 'Week'])
    
    # Merge on Clean Name, Week
    merged = pd.merge(proj_df, act_df, 
                      on=['player_name_clean', 'Week'], 
                      how='inner', 
                      suffixes=('_proj', '_act'))
    
    # Filter out 0 projections (bench players) to reduce noise
    merged = merged[merged['projected_points'] > 1.0]
    
    if merged.empty:
        print("Error: No matched data after merging.")
        return

    print(f"Matched {len(merged)} player-weeks.")
    
    # 1. Correlation of Standard Projections
    corr = merged['projected_points'].corr(merged['actual_points'])
    print(f"Standard Projection Correlation: {corr:.4f}")
    
    # 2. Optimization (Weighted Average of Stats)
    features = ['proj_pass_yds', 'proj_pass_td', 'proj_pass_int',
                'proj_rush_yds', 'proj_rush_td', 'proj_rec_yds', 'proj_rec_td', 'proj_rec']
    target = 'actual_points'
    
    X = merged[features]
    y = merged[target]
    
    # Fit Linear Regression (without intercept to force stat-based scoring)
    reg = LinearRegression(fit_intercept=True) 
    reg.fit(X, y)
    
    weights = pd.Series(reg.coef_, index=features)
    intercept = reg.intercept_
    
    print("\nOptimal Weights (Derived from 2025 Actuals):")
    print(weights)
    print(f"Intercept: {intercept:.4f}")
    
    # Calculate "Optimized Projection"
    merged['optimized_projection'] = reg.predict(X)
    opt_corr = merged['optimized_projection'].corr(merged['actual_points'])
    print(f"Optimized Projection Correlation: {opt_corr:.4f}")
    
    # 3. Visualization
    plt.figure(figsize=(10, 6))
    # Sample down if too large for cleaner plot
    plot_data = merged.sample(min(2000, len(merged))) if len(merged) > 2000 else merged
    
    sns.scatterplot(x='projected_points', y='actual_points', data=plot_data, alpha=0.3, label=f'Standard (r={corr:.2f})')
    
    # Plot perfect line
    max_val = max(plot_data['actual_points'].max(), plot_data['projected_points'].max())
    plt.plot([0, max_val], [0, max_val], 'r--', label='Perfect Prediction')
    
    plt.title(f'NFL {YEAR} Projections vs Actuals')
    plt.xlabel('Projected Points (NFL.com)')
    plt.ylabel('Actual Points (PPR)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig('projection_correlation.png')
    
    # 4. PDF Report
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Arial", 'B', 16)
    pdf.cell(200, 10, txt=f"NFL {YEAR} Projection Analysis", ln=True, align='C')
    pdf.ln(10)
    
    pdf.set_font("Arial", size=12)
    pdf.cell(200, 10, txt=f"Data Points Analyzed: {len(merged)} player-weeks", ln=True)
    pdf.cell(200, 10, txt=f"Standard Projection Correlation: {corr:.4f}", ln=True)
    pdf.cell(200, 10, txt=f"Optimized Formula Correlation: {opt_corr:.4f}", ln=True)
    pdf.ln(10)
    
    pdf.set_font("Arial", 'B', 14)
    pdf.cell(200, 10, txt="Optimal Statistical Weights", ln=True)
    pdf.set_font("Arial", size=11)
    pdf.multi_cell(0, 10, txt="This formula adjusts the standard scoring values to better align with 2025 reality. For example, if passing yards are weighted higher than 0.04, it means passing was more valuable than standard scoring predicted.")
    pdf.ln(5)
    
    for stat, weight in weights.items():
        pdf.cell(200, 8, txt=f"  {stat}: {weight:.4f}", ln=True)
    
    pdf.cell(200, 8, txt=f"  Base Intercept: {intercept:.4f}", ln=True)
        
    pdf.ln(10)
    try:
        pdf.image('projection_correlation.png', x=10, y=130, w=180)
    except:
        pdf.cell(200, 10, txt="(Chart image missing)", ln=True)
    
    pdf.output("NFL_Projection_Analysis.pdf")
    merged.to_csv("nfl_projection_analysis_data.csv", index=False)
    print("\n--- Success ---")
    print("Report generated: NFL_Projection_Analysis.pdf")
    print("Data saved: nfl_projection_analysis_data.csv")

if __name__ == "__main__":
    # Ensure dependencies
    try:
        import nflreadpy
    except ImportError:
        print("Please install nflreadpy: pip install nflreadpy")
        exit()

    projections = get_projections(YEAR)
    actuals = get_actuals(YEAR)
    
    if not projections.empty and not actuals.empty:
        analyze_and_report(projections, actuals)
    else:
        print("Failed to load sufficient data.")
