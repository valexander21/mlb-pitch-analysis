from pybaseball import statcast_pitcher
import statsapi
import pandas as pd
from pathlib import Path

def get_team_pitchers(team, season=2025):
    '''fetches pitchers on a team's active roster
    Returns: pd.DataFrame of player name and id'''

    team_id = statsapi.lookup_team(team, season=season)[0]['id']
    roster = statsapi.get('team_roster', {'teamId':team_id, 
                                          'season':season, 
                                          'rosterType':'activeRoster'})
    pitchers = []

    for player in roster['roster']:
        if player['position']['abbreviation'] == "P":

            person = player['person']
            pitchers.append({'name': person['fullName'], 
                             'id': person['id']})
            
    pitchers_df = pd.DataFrame(pitchers)

    return pitchers_df


def get_pitcher_data(pitcher_name, pitcher_id, start_date, end_date):
    '''fetches pitcher stats based on unique id
    Returns: pd.DataFrame with stats and pitcher name'''

    # pitcher_id = get_pitcher_id(pitcher_name)

    df = statcast_pitcher(start_dt=start_date, end_dt=end_date, player_id=pitcher_id)
    df["pitcher_name"] = pitcher_name

    return df


def select_top_pitcher(pitchers, start, end, top_n):
    '''selects top n pitchers based on pitch count from all specific team's pitchers
    Returns: pd.DataFrame with stats, id, and pitch count for each top pitcher'''

    results = []

    for _, p in pitchers.iterrows():

        df = statcast_pitcher(start_dt=start, end_dt=end, player_id=p["id"])
        pitch_count = len(df)

        if pitch_count > 0:

            results.append({"name": p["name"],
                            "id": p["id"],
                            "pitch_count": pitch_count})

    ranked = pd.DataFrame(results)
    ranked = ranked.sort_values("pitch_count", ascending=False)

    return ranked.head(top_n)

def build_team_dataset(team, top_n, season=2025, start_date="2025-03-01", end_date="2025-09-30"):
    '''builds and saves final dataset of top n pitchers from desired team'''
    dfs = []
    pitchers = get_team_pitchers(team, season)

    top_pitchers = select_top_pitcher(pitchers, start_date, end_date, top_n)
    for _, pitcher in top_pitchers.iterrows():

        df = get_pitcher_data(pitcher_name=pitcher['name'], 
                              pitcher_id=pitcher['id'], 
                              start_date=start_date, 
                              end_date=end_date)

        dfs.append(df)

    combined = pd.concat(dfs, ignore_index=True)

    Path("data/raw").mkdir(parents=True, exist_ok=True)
    output_path = f"data/raw/{team.lower()}_pitching.csv"

    combined.to_csv(output_path, index=False)
    print(f'Saved to {output_path}')

    return output_path


if __name__ == "__main__":
    build_team_dataset('nyy')