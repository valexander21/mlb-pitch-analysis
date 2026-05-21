import src.variables as V

def preprocess(df):
    '''preprocesses the raw pitch data for modeling and metric calculations
    Returns: pd.DataFrame with engineered features and cleaned data'''

    df = df[V.PP_keep_cols].copy()

    df = df.dropna(subset=["pitch_type"])
    df = df.dropna(subset=['release_spin_rate'])
    df = df[df['pitch_type'] != "PO"]
    df = df[df['pitch_type'] != "UN"]

    df["is_swing"] = (df["description"].isin(V.SWING_EVENTS).astype(int))

    df["is_whiff"] = (df["description"].isin(V.WHIFF_EVENTS).astype(int))

    df["is_hard_hit"] = ((df["launch_speed"] >= 95).fillna(False).astype(int))
    
    df['is_batted_ball'] = ((df['launch_speed'].notna().astype(int)))

    df["pitch_name"] = (df["pitch_type"].map(V.PITCH_NAMES).fillna(df["pitch_type"]))

    df["count"] = (df["balls"].astype(str)+ "-" + df["strikes"].astype(str))

    return df