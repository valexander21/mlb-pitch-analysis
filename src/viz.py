import matplotlib.pyplot as plt
import math
import pandas as pd
import joblib
import numpy as np
import src.variables as V

######## METRIC VISUALIZATIONS ########
def plot_pitch_usage(metrics_df):
    '''plots the distribution of pitch types for each pitcher'''
    
    pivot = metrics_df.pivot_table(index="pitcher_name",
                                   columns="pitch_name",
                                   values="pitches",
                                   fill_value=0)

    pitch_order = pivot.sum().sort_values(ascending=False).index
    pivot = pivot[pitch_order]
    ax = pivot.plot(kind="bar", stacked=True, figsize=(10, 6))

    ax.set_title("Pitch Usage by Pitcher")
    ax.set_xlabel("Pitcher")
    ax.set_ylabel("Pitch Count")
    ax.tick_params(axis='x', rotation=45)

    ax.legend(title="Pitch Type", bbox_to_anchor=(1.05, 1), loc="upper left")

    plt.tight_layout()
    plt.show()


def plot_pitch_rates(metrics_df):
    '''plots the whiff rate for each pitch type and pitcher'''

    pitch_types = metrics_df["pitch_name"].unique()
    metrics_df = metrics_df.dropna(subset=['whiff_rate'])
    n = len(pitch_types)
    n_cols = 3
    n_rows = math.ceil(n / n_cols)

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(5 * n_cols, 4 * n_rows), sharey=True)
    axes = axes.flatten()

    for i, pitch_type in enumerate(pitch_types):
        ax = axes[i]

        pitch = metrics_df[(metrics_df["pitch_name"] == pitch_type) &
                           (metrics_df['whiff_rate'] > 0)].sort_values('whiff_rate', ascending=False)

        ax.bar(pitch["pitcher_name"],
               pitch['whiff_rate'], 
               width=0.4)

        
        ax.set_title(pitch_type)
        ax.set_ylabel('whiff_rate')
        ax.tick_params(axis='x', rotation=45)
        ax.tick_params(labelleft=True)

    for j in range(n, len(axes)):
        axes[j].axis("off")

    plt.tight_layout()
    plt.show()

def top_whiff_pitches(metrics_df,top_n):
    '''plots the top n pitches by whiff rate'''

    valid = metrics_df[metrics_df["swings"] >= 25].copy()

    valid = valid.sort_values("whiff_rate", ascending=False).head(top_n)

    labels = (valid["pitcher_name"] + " - " + valid["pitch_name"])

    plt.figure(figsize=(12, 6))
    plt.bar(labels, valid["whiff_rate"])

    plt.ylabel("Whiff Rate")
    plt.title("Top Swing-and-Miss Pitches")

    plt.tight_layout()
    plt.show()


def handedness_split_chart(splits_df):
    '''plots the whiff rate for each pitcher against LHB and RHB'''

    pivot = splits_df.pivot_table(index="pitcher_name",
                                  columns="stand",
                                  values="whiff_rate")

    pivot.plot(kind="bar", figsize=(10, 6))

    plt.title("Whiff Rate vs Batter Handedness")
    plt.ylabel("Whiff Rate")
    plt.xticks(rotation=45)

    plt.tight_layout()
    plt.show()


######## MODELING VISUALIZATIONS ########
def build_whiff_heatmap(model, df, pitcher, pitch_type, ax, stand_R, balls=0, strikes=2):
    '''builds a heatmap of whiff probabilities for a given pitcher and pitch type'''

    valid_df = df[(df['pitcher_name'] == pitcher) &
                  (df['pitch_type'] == pitch_type)].copy()

    if len(valid_df) < 200:
        print(f"not enough data for {pitch_type}")
        return

    ohe = joblib.load("model_comps/R_ohe.pkl")
    # model = joblib.load(model_file)

    x_bins = np.linspace(-2, 2, 30)
    z_bins = np.linspace(0, 5, 30)

    pitch_vec = ohe.transform(pd.DataFrame({"pitch_type": [pitch_type]}))
    pitch_cols = ohe.get_feature_names_out(['pitch_type'])

    grid = []

    for x in x_bins:
        for z in z_bins:

            row = {'release_speed': valid_df['release_speed'].mean(),
                   'release_spin_rate': valid_df['release_spin_rate'].mean(),
                   'plate_x': x,
                   'plate_z': z,
                   'balls': balls,
                   'strikes': strikes,
                   'stand_R': stand_R,
                   'release_pos_x': valid_df['release_pos_x'].mean(),
                   'release_pos_z': valid_df['release_pos_z'].mean(),
                   'pfx_x': valid_df['pfx_x'].mean(),
                   'pfx_z': valid_df['pfx_z'].mean(),
                   'release_extension': valid_df['release_extension'].mean()}

            # OHE
            for col, val in zip(pitch_cols, pitch_vec[0]):
                row[col] = val

            # interactions
            for col in pitch_cols:
                row[f"px_{col}"] = x * row[col]
                row[f"pz_{col}"] = z * row[col]

            grid.append(row)

    grid_df = pd.DataFrame(grid)
    # grid_df = grid_df.reindex(columns=X_cols, fill_value=0)
    grid_df = grid_df.reindex(columns=model.feature_names_in_, fill_value=0)

    probs = model.predict_proba(grid_df)[0:, 1]

    grid_df["whiff_prob"] = probs
    heatmap = grid_df.pivot_table(index="plate_z",
                                  columns="plate_x",
                                  values="whiff_prob")

    im = ax.imshow(heatmap, origin="lower", aspect="auto",
                    extent=[x_bins.min(), x_bins.max(), z_bins.min(), z_bins.max()])

    ax.set_title(f"{pitcher} - {pitch_type}")
    ax.set_xlabel("Plate X")
    ax.set_ylabel("Plate Z")


def pitcher_heatmap_arsenal(clean_df, pitch_arsenal_df, pitcher, model_lh, model_rh):
    '''builds heatmaps for each pitch in a pitcher's arsenal against LHB and RHB'''

    pitcher_df = pitch_arsenal_df[pitch_arsenal_df['pitcher_name'] == pitcher]
    pitches = list(pitcher_df['pitch_type'])

    n = len(pitches)
    ncols = 2
    # nrows = math.ceil(n / ncols)

    fig, axes = plt.subplots(nrows=n, ncols=ncols, figsize=(14, 5 * n))
    # axes = axes.flatten()

    for i, pitch in enumerate(pitches):


        ax_lh = axes[i, 0]
        ax_rh = axes[i, 1]
        build_whiff_heatmap(model_lh, clean_df, pitcher, pitch, 
                            ax=ax_lh, stand_R=0)
        build_whiff_heatmap(model_rh, clean_df, pitcher, pitch, 
                            ax=ax_rh, stand_R=1)
        
        ax_lh.set_title(f'{V.PITCH_NAMES[pitch]} vs LHB')
        ax_rh.set_title(f'{V.PITCH_NAMES[pitch]} vs RHB')

    for j in range(n, len(axes)):
        axes[j].axis("off")

    plt.tight_layout()
    plt.show()