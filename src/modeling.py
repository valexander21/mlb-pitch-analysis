import pandas as pd
import joblib
from pathlib import Path
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, accuracy_score, classification_report
import src.variables as V
# whiff prediction model

# release speed, release spin rate, plate x, plate z, balls, strikes, stand, pitch type
# label = is_whiff
PATH = 'model_comps'

def apply_ohe(df):
    ''''applies one-hot encoding to the pitch type column and creates interaction features with plate location
    Returns: df with ohe features and interaction features, 
            fitted ohe encoder, 
            list of ohe feature names, 
            list of interaction feature names'''

    ohe = OneHotEncoder(sparse_output=False, handle_unknown='ignore')
    pitch_encoded = ohe.fit_transform(df[['pitch_type']])
    pitch_ohe_cols = ohe.get_feature_names_out(['pitch_type'])

    pitch_df = pd.DataFrame(
        pitch_encoded,
        columns=pitch_ohe_cols,
        index=df.index)
    
    df = pd.concat([df, pitch_df], axis=1)
    
    for col in pitch_ohe_cols:
        df[f"px_{col}"] = df["plate_x"] * df[col]
        df[f"pz_{col}"] = df["plate_z"] * df[col]

    interaction_cols = (
        [f"px_{c}" for c in pitch_ohe_cols] +
        [f"pz_{c}" for c in pitch_ohe_cols]
    )
    # print(pitch_ohe_cols)

    return df, ohe, pitch_ohe_cols, interaction_cols

def apply_scaling(X_train, X_val, num_features):
    '''applies standard scaling to the numeric features
    Returns: scaled train and val data and fitted scaler'''
    scaler = StandardScaler()
    X_train[num_features] = scaler.fit_transform(X_train[num_features])
    X_val[num_features] = scaler.transform(X_val[num_features])
    return X_train, X_val, scaler


def preprocess_split(df, stand):
    '''preprocesses the data and splits into train and val sets
    Returns: train/val data and labels, list of feature columns'''

    df = df.copy()
    df = df[df['is_swing'] == 1].copy()

    # binary handedness
    df['stand_R'] = (df['stand'] == "R").astype(int)

    # ohe pitch type
    df, ohe, pitch_ohe_cols, interaction_cols = apply_ohe(df)

    # plate loc centering
    df["px_centered"] = df["plate_x"]
    df["pz_centered"] = df["plate_z"] - 2.5


    x_cols = V.FEATURE_COLS + list(pitch_ohe_cols) + interaction_cols


    X = df[x_cols]
    y = df['is_whiff']

    X_train, X_val, y_train, y_val = train_test_split(X, y,
                                                      test_size=0.2,
                                                      random_state=42,
                                                      stratify=y)
    
    X_train, X_val, scaler = apply_scaling(X_train, X_val, V.NUM_FEATURES)
    
    Path(PATH).mkdir(parents=True, exist_ok=True)
    joblib.dump(ohe, f'{PATH}/{stand}_ohe.pkl')
    joblib.dump(x_cols, f'{PATH}/feature_cols.pkl')
    joblib.dump(scaler, f'{PATH}/{stand}_scaler.pkl')

    return X_train, X_val, y_train, y_val, x_cols

def model_pipeline(clean_df, stand):
    stand_df = clean_df[clean_df['stand'] == stand]
    
    X_train, X_val, y_train, y_val, X_cols = preprocess_split(stand_df, stand)
    

    model = HistGradientBoostingClassifier(max_depth=5, learning_rate=0.05, max_iter=300, random_state=42)

    

    model.fit(X_train, y_train)
    joblib.dump(model, f'{PATH}/{stand}_model.pkl')

    y_pred = model.predict(X_val)
    y_proba = model.predict_proba(X_val)[:, 1]

    print(f"ROC-AUC: {roc_auc_score(y_val, y_proba)}")

    print(f'Accuracy: {accuracy_score(y_val, y_pred)}')

    print(classification_report(y_val, y_pred))


    return model


# coef_df = pd.DataFrame({
#     "feature": X.columns,
#     "coefficient": model.coef_[0]
# })

# coef_df = coef_df.sort_values("coefficient", ascending=False)


# coef_df.head(15)


# import matplotlib.pyplot as plt

# top = coef_df.head(10)

# plt.figure(figsize=(10, 6))
# plt.barh(top["feature"], top["coefficient"])
# plt.title("Top Drivers of Swing-and-Miss Probability")
# plt.gca().invert_yaxis()
# plt.tight_layout()
# plt.show()



# df_model["whiff_prob"] = model.predict_proba(X)[:, 1]

# df_model.groupby("pitch_type")["whiff_prob"].mean()