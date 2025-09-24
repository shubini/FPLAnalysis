import requests
import pandas as pd

url = "https://fantasy.premierleague.com/api/bootstrap-static/"
data = requests.get(url).json()

players = pd.DataFrame(data["elements"])
teams = pd.DataFrame(data["teams"])

for col in players.columns:
    print(col)
data
players.sort_values("points_per_game", ascending=False, inplace=True)

print("\n\n")
print(players[["event_points"]].head())