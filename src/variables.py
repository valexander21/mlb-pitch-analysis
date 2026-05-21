
######## PREPROCESS VARIABLES ########
SWING_EVENTS = {
    "swinging_strike",
    "swinging_strike_blocked",
    "foul",
    "hit_into_play",
    "foul_tip"}


WHIFF_EVENTS = {
    "swinging_strike",
    "swinging_strike_blocked"}

PITCH_NAMES = {
    "FF": "4-Seam Fastball",
    "SI": "Sinker",
    "FT": "2-Seam Fastball",
    "SL": "Slider",
    "FC": "Cutter",
    "CH": "Changeup",
    "CU": "Curveball",
    "KC": "Knuckle-Curve",
    "FS": "Splitter",
    "ST": "Sweeper", 
    "KN": "Knuckleball", 
    "EP": "Eephus", 
    "FA": "Fastball", 
    "CS": "Slow Curve", 
    "FO": "Forkball", 
    "SV": "Slurve"}


PP_keep_cols = [
        "pitcher_name",
        "pitch_type",
        "release_speed",
        "release_spin_rate",
        "plate_x",
        "plate_z",
        "events",
        "description",
        "stand",
        "balls",
        "strikes",
        "launch_speed",
        "launch_angle", 
        "release_pos_x", 
        "release_pos_z", 
        "pfx_x", 
        "pfx_z", 
        "release_extension"]


######## MODELING VARIABLES ########
FEATURE_COLS = [
        'release_speed', 'release_spin_rate',
        'plate_x', 'plate_z',
        'balls', 'strikes',
        'stand_R',
        "release_pos_x", "release_pos_z",
        "pfx_x", "pfx_z",
        "release_extension"
    ]

NUM_FEATURES = [
        'release_speed', 'release_spin_rate',
        'plate_x', 'plate_z',
        'balls', 'strikes',
        "release_pos_x", "release_pos_z",
        "pfx_x", "pfx_z",
        "release_extension"
    ]