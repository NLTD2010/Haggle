import os

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"

import torch
import pandas as pd
from tabicl import TabICLRegressor
import gc
import numpy as np

LABEL_COLS = ["project_id", "hours_spent", "log_hours", "hours_bucket"]
DROP_COLS = [
    "uses_game_engine", "url_is_live", "mentions_ai_api", "is_forked_from_template", "is_multiplayer",
    "is_clone_or_tutorial", "has_dockerfile", "has_database", "has_ci_config", "has_backend", "has_license",
    "num_3d_model_files", "num_font_files", "num_audio_files", "num_issues", "forks", "num_releases", "load_time_ms",
]

df_train = pd.read_csv("train.csv")
df_test = pd.read_csv("test.csv")
X_train, y_train = df_train.drop(columns=(LABEL_COLS + DROP_COLS), errors = 'ignore'), df_train["hours_spent"]
X_test = df_test.drop(columns=(LABEL_COLS + DROP_COLS), errors = 'ignore')

num_cols = X_train.select_dtypes(include=["number"]).columns

X_train[num_cols] = X_train[num_cols].astype(np.float32)
X_test[num_cols] = X_test[num_cols].astype(np.float32)

y_train = np.log1p(y_train).astype(np.float32)
del df_train
gc.collect()

regressor = TabICLRegressor(
    model_path="tabicl-regressor-v2-bf16.ckpt",
    allow_auto_download=False,
    n_estimators=2,
    kv_cache=False,
    device="cpu",
    n_jobs=2,
    use_amp=False,
    batch_size=1,
    offload_mode="cpu",
)

regressor.fit(X_train, y_train)

with torch.inference_mode():
    y_pred = regressor.predict(X_test)

SHIFT = -0.1
SCALE = 1.0
CENTER = float(y_train.mean())

y_pred = y_pred + SHIFT
y_pred = CENTER + SCALE * (y_pred - CENTER)

submission = pd.DataFrame({
    "project_id": df_test["project_id"],
    "hours_spent": np.clip(np.expm1(y_pred), 0.01, 140.7)
})
submission.to_csv("predictions.csv", index=False)
