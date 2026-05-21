
def pitch_arsenal_metrics(df):
    '''calculates whiff rate and hard hit rate from aggregated pitch data for each pitcher and pitch type'''

    grouped = (df.groupby(["pitcher_name", "pitch_name", 'pitch_type'])
               .agg(pitches=("pitch_type", "count"),
                    avg_velo=("release_speed", "mean"),
                    avg_spin=("release_spin_rate", "mean"),
                    whiffs=("is_whiff", "sum"),
                    swings=("is_swing", "sum"),
                    hard_hits=("is_hard_hit", "sum"), 
                    balls_in_play=('is_batted_ball', 'sum'))
                .reset_index())

    grouped["whiff_rate"] = (grouped["whiffs"] / grouped["swings"])

    grouped["hard_hit_rate"] = ( grouped["hard_hits"] / grouped["balls_in_play"])

    return grouped



def handedness_splits(df):
    '''calculates whiff rate and hard hit rate from aggregated pitch data for each pitcher and handedness'''

    grouped = (df.groupby(["pitcher_name", "stand"])
               .agg(pitches=("pitch_type", "count"),
                    whiffs=("is_whiff", "sum"),
                    swings=("is_swing", "sum"),
                    hard_hits=("is_hard_hit", "sum"),
                    avg_velo=("release_speed", "mean"))
                .reset_index())

    grouped["whiff_rate"] = (grouped["whiffs"] / grouped["swings"])

    grouped["hard_hit_rate"] = (grouped["hard_hits"] / grouped["pitches"])

    return grouped