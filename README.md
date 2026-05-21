# MLB Pitch Modeling & Whiff Probability Analysis

 This project assesses MLB pitcher arsenals using Statcast pitch-level data by performing pitch-specific whiff rate analysis and building visualizations. It also includes a machine learning pipeline to classify whiff probability based on batter handedness, along with strike zone heatmaps that break down pitch type specific whiff probability for LHB and RHB.  


## Components

- Automated MLB team pitcher ingestion using MLB Stats API + Statcast
- Pitch-level feature engineering
- Pitch-type one-hot encoding
- Whiff probability classification model
- Batter-handedness specific models (LHB/RHB)
- Dynamic pitch arsenal visualizations
- Strike zone whiff probability heatmaps


## Tech Stack

- Python
- pandas
- numpy
- scikit-learn
- matplotlib
- pybaseball
- MLB StatsAPI


## Project Layout

### 1. Ingestion
- Pull active roster MLB pitchers from MLB Stats API based on specific team and season
- Fetch Statcast pitch-level data using `pybaseball`
- Automatically filter pitchers by MLB pitch volume to get `top_n` pitchers

### 2. Preprocess and Metrics
- Clean missing pitch tracking values
- Engineer pitch features (`is_swing`, `whiff_rate`, etc)


### 3. Modeling Pipeline
- OHE pitch types
- Split by batter handedness
- Train whiff probability classification models
- Generate whiff probability over strike zone grids
- Evaluate pitch effectiveness by location

### 4. Visualization
- Pitch usage charts
- Whiff rate comparisons
- Strike zone heatmaps
- Pitch Arsenal level dashboards



## Example Model Features

Model inputs include:

- release speed (`release_speed`)
- release spin rate (`release_spin_rate`)
- horizontal/vertical movement (`pfx_x`, `pfx_z`)
- plate location (`plate_x`, `plate_z`)
- release position (`release_pos_x`, `release_pos_z`)
- extension (`release_extension`)
- count information (`balls`, `strikes`)
- batter handedness (`stand_R`)
- pitch type interactions (`pitch_type_FF`, `px_pitch_type_FF`, `pz_pitch_type_FF`)


## Example Usage
All analysis and modeling code can be run through mlb_pitcher.ipynb

1. Create and activate virtual environment
```
python -m venv .venv

source .venv/bin/activate or .venv/Scripts/activate (Windows)
```

2. Instal packages

```
pip install pybaseball statsapi pandas joblib scikit-learn matplotlib numpy jupyter
```
3. Open the notebook (.ipynb) and run all the cells


## Future Improvements

- Expand dataset to multiple seasons for better generalization and larger pitch samples
- Explore pitch sequence features to see how previous pitches influence swing and miss probabilities
- Interative visualizations or dashboards
- Extend prediction to other outcomes (hard/weak hit ball or called strikes)
