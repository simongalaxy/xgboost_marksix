import pandas as pd
import numpy as np
from xgboost import XGBRegressor

from sqlalchemy import create_engine

# ---------------------------------------------------------
# 1. Load historical Mark Six results
#    Expected columns: n1, n2, n3, n4, n5, n6, special
#  "Drawnno1"..."xDrawnno"
# ---------------------------------------------------------
uri="postgresql://neondb_owner:npg_tECd1u5eVvlW@ep-broad-salad-a1xmi4bn-pooler.ap-southeast-1.aws.neon.tech/marksix?sslmode=require&channel_binding=require"

# Create engine
engine = create_engine(uri)

# Example: read a full table
df = pd.read_sql("SELECT * FROM drawnresults", engine)
print(df.head(10))


# df = pd.read_csv("data-1769764523503.csv")

# Sort by date if needed
# df = df.sort_values("date")

# ---------------------------------------------------------
# 2. Create supervised learning dataset
#    Use previous K draws to predict the next draw
# ---------------------------------------------------------
WINDOW = 5   # number of past draws used as features

def make_supervised(df, window):
    rows = []
    for i in range(len(df) - window):
        past = df.iloc[i:i+window].values.flatten()
        target = df.iloc[i+window].values
        rows.append(np.concatenate([past, target]))
    
    feature_cols = []
    for w in range(window):
        for j in range(df.shape[1]):
            feature_cols.append(f"d{w+1}_n{j+1}")
    
    target_cols = [f"t_n{j+1}" for j in range(df.shape[1])]
    
    supervised = pd.DataFrame(rows, columns=feature_cols + target_cols)
    return supervised, feature_cols, target_cols

# supervised, feature_cols, target_cols = make_supervised(df[["n1","n2","n3","n4","n5","n6"]], WINDOW)
supervised, feature_cols, target_cols = make_supervised(df[["DrawnNo_1","DrawnNo_2","DrawnNo_3","DrawnNo_4","DrawnNo_5","DrawnNo_6"]], WINDOW)

X = supervised[feature_cols]
y = supervised[target_cols]

# ---------------------------------------------------------
# 3. Train one XGBoost model per ball
# ---------------------------------------------------------
models = {}

for col in target_cols:
    model = XGBRegressor(
        n_estimators=300,
        learning_rate=0.05,
        max_depth=5,
        subsample=0.9,
        colsample_bytree=0.9,
        objective="reg:squarederror"
    )
    model.fit(X, y[col])
    models[col] = model

# ---------------------------------------------------------
# 4. Predict next draw
# ---------------------------------------------------------
last_window = df[["DrawnNo_1","DrawnNo_2","DrawnNo_3","DrawnNo_4","DrawnNo_5","DrawnNo_6"]].tail(WINDOW).values.flatten().reshape(1, -1)

pred = []
for col in target_cols:
    value = models[col].predict(last_window)[0]
    pred.append(int(round(value)))

predicted_draw = sorted(pred)

print("Predicted Mark Six numbers:", predicted_draw)
