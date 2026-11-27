from pathlib import Path
import json

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from xgboost import XGBRegressor

LABEL_COLS = ["project_id", "hours_spent", "log_hours", "hours_bucket"]
DROP_COLS = [
    "uses_game_engine", "url_is_live", "mentions_ai_api", "is_forked_from_template", "is_multiplayer",
    "is_clone_or_tutorial", "has_dockerfile", "has_database", "has_ci_config", "has_backend", "has_license",
    "num_3d_model_files", "num_font_files", "num_audio_files", "num_issues", "forks", "num_releases", "load_time_ms",
]


def ratio(a, b):
    return a / b.where(b > 0)
def count_true(frame):
    return frame.astype("Float64").sum(axis = 1, min_count = frame.shape[1])

def engineered(raw):
    changed = raw["lines_added_total"] + raw["lines_deleted_total"]
    log_loc = np.log1p(raw["lines_of_code"])
    log_commits = np.log1p(raw["num_commits"])
    text = lambda col: raw[col].astype("string")

    return pd.DataFrame({
        "log_num_commits": log_commits,
        "log_lines_of_code": log_loc,
        "log_added": np.log1p(raw["lines_added_total"]),
        "log_assets": np.log1p(raw["asset_size_mb"].fillna(0)),
        "log_readme": np.log1p(raw["readme_word_count"]),
        "log_loc_log_commits": log_loc * log_commits,
        "has_readme": raw["readme_word_count"].gt(0),

        "commits_per_active_day": raw["num_commits"] / (raw["active_commit_days"] + 1),
        "lines_of_code_per_file": raw["lines_of_code"] / (raw["num_source_files"] + 1),
        "readme_words_per_1000_code_lines": ratio(1000 * raw["readme_word_count"], raw["lines_of_code"]),
        "commits_per_author": ratio(raw["num_commits"], raw["num_commit_authors"]),
        "largest_commit_share": ratio(raw["max_lines_in_one_commit"], changed),
        "deleted_share_of_changed": ratio(raw["lines_deleted_total"], changed),
        "changed_per_current_line": ratio(changed, raw["lines_of_code"]),

        "asset_type_count": count_true(raw[["num_image_files", "num_audio_files", "num_3d_model_files", "num_font_files"]].astype("Float64").gt(0)),
        "engineering_signal_count": count_true(raw[["has_tests", "has_ci_config", "has_dockerfile", "has_backend", "has_database"]]),
        "code_after_first_share": 1 - raw["pct_code_in_first_commit"],

        "author_projects_rank": text("author_prior_projects").map({"0": 0, "1-2": 1, "3-5": 2, "6+": 3}),
        "author_account_age_rank": text("author_account_age_years").map({"<1": 0, "1-2": 1, "3-5": 2, "6+": 3}),

        "cat_lang": text("project_category") + " | " + text("primary_language"),
        "cat_host": text("project_category") + " | " + text("hosting_type"),
        "fw_lang": text("framework") + " | " + text("primary_language"),

    }, index=raw.index)

def feature_sets(data):
    raw = data.drop(columns = LABEL_COLS, errors = "ignore")
    selected = pd.concat([raw, engineered(raw)], axis = 1)
    return {
        "compact": selected.drop(columns=DROP_COLS, errors="ignore"),
        "selected": selected,
    }


def model_input(frame, family, category_cols=None, categories=None):
    df_tmp = frame.copy()
    if category_cols is None:
        category_cols = df_tmp.select_dtypes(include=["object", "string", "category", "bool"]).columns.tolist()

    num_cols = df_tmp.columns.difference(category_cols, sort=False)
    df_tmp[num_cols] = df_tmp[num_cols].astype("float64").replace([np.inf, -np.inf], np.nan)

    for col in category_cols:
        values = df_tmp[col].astype("string")
        if family == "cat":
            df_tmp[col] = values.fillna("__MISSING__").astype("object")
        else:
            levels = sorted(values.dropna().unique().tolist()) if categories is None else categories[col]
            df_tmp[col] = pd.Categorical(values, categories=pd.Index(levels, dtype=object))

    return df_tmp, category_cols


ROOT = Path(__file__).resolve().parent

with (ROOT / "schema.json").open(encoding="utf-8") as f:
    schema = json.load(f)

test = pd.read_csv("test.csv")
features = feature_sets(test)

cat = CatBoostRegressor()
cat.load_model(str(ROOT / "catboost.cbm"))
T_cat, _ = model_input(
    features[schema["cat"]["feature_set"]][schema["cat"]["columns"]],
    "cat", schema["cat"]["category_cols"]
)
pred_cat = np.clip(cat.predict(T_cat), schema["log_floor"], schema["log_cap"])

xgb = XGBRegressor(enable_categorical=True, n_jobs=4)
xgb.load_model(str(ROOT / "xgboost.ubj"))
T_xgb, _ = model_input(
    features[schema["xgb"]["feature_set"]][schema["xgb"]["columns"]],
    "xgb", schema["xgb"]["category_cols"], schema["xgb"]["categories"]
)
pred_xgb = np.clip(xgb.predict(T_xgb), schema["log_floor"], schema["log_cap"])

pred = 0.5 * pred_cat + 0.5 * pred_xgb

submission = pd.DataFrame({
    "project_id": test["project_id"],
    "hours_spent": np.expm1(np.clip(pred, schema["log_floor"], schema["log_cap"]))
})

submission.to_csv("predictions.csv", index=False)
