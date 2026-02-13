import nflreadpy as nfl
import pandas as pd

try:
    df = nfl.load_player_stats(seasons=[2025])
    if df.empty:
        df = nfl.load_player_stats(seasons=[2024])
    print(df['position'].unique())
except Exception as e:
    print(e)
