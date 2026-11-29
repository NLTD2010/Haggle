import os

os.environ["HF_HUB_OFFLINE"] = "1"
import torch
import pandas as pd
from tabicl import TabICLRegressor
import gc
import numpy as np

LABEL_COLS = ["project_id", "hours_spent", "log_hours", "hours_bucket"]
df_train = pd.read_csv("train.csv")
df_test = pd.read_csv("test.csv")
X_train, y_train = df_train.drop(columns=LABEL_COLS, errors = 'ignore'), df_train["hours_spent"]
X_test = df_test.drop(columns=LABEL_COLS, errors = 'ignore')

num_cols = X_train.select_dtypes(include=["number"]).columns

X_train[num_cols] = X_train[num_cols].astype(np.float32)
X_test[num_cols] = X_test[num_cols].astype(np.float32)

y_train = y_train.astype(np.float32)

regressor = TabICLRegressor(
    model_path="tabicl-regressor-v2-bf16.ckpt",
    allow_auto_download=False,
    kv_cache=False,
    device="cpu",
    use_amp=False,
    batch_size=1,
    offload_mode="auto",
)

regressor.fit(X_train, y_train)


chunk_size = 100
preds = []

with torch.inference_mode():
    for i in range(0, len(X_test), chunk_size):
        X_chunk = X_test.iloc[i : i + chunk_size]
        chunk_pred = regressor.predict(X_chunk)
        preds.append(chunk_pred)
        gc.collect()

y_pred = np.concatenate(preds, axis=0)

submission = pd.DataFrame({
    "project_id": df_test["project_id"],
    "hours_spent": np.clip(y_pred, 0.01, 140.7)
})
submission.to_csv("predictions.csv", index=False)
