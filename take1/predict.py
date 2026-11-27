import numpy as np
import pandas as pd
import joblib

artifacts = joblib.load("models.pkl")
test = pd.read_csv("test.csv")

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
        'raw': raw,
        'selected': selected,
        'compact': selected.drop(columns = DROP_COLS, errors = 'ignore')
    }
def model_input(frame, family, category_cols=None):
    df_tmp = frame.copy()
    if category_cols is None:
        category_cols = df_tmp.select_dtypes(include=['object', 'string', 'category', 'bool']).columns.tolist()

    num_cols = df_tmp.columns.difference(category_cols)
    df_tmp[num_cols] = df_tmp[num_cols].astype("float64")

    if family == "catboost":
        df_tmp[category_cols] = df_tmp[category_cols].astype("string").fillna("__MISSING__").astype("object")
    else:
        df_tmp[category_cols] = df_tmp[category_cols].astype("string").astype("category")

    return df_tmp, category_cols

def linear_frame(frame, spec=None):
    if spec is None:
        cats = frame.select_dtypes(include=["object", "string", "category", "bool"]).columns.tolist()
        nums = [c for c in frame.columns if c not in cats]
        vals = frame[nums].astype(float)
        spec = {
            "cats": cats,
            "nums": nums,
            "log_cols": [c for c in nums if vals[c].min() >= 0 and vals[c].max() > 20],
            "na_cols": [c for c in nums if vals[c].isna().any()]
        }

    out = pd.DataFrame(index=frame.index)
    out[spec["nums"]] = frame[spec["nums"]].astype(float)
    out[spec["log_cols"]] = np.log1p(out[spec["log_cols"]])

    if spec["na_cols"]:
        na_df = frame[spec["na_cols"]].isna().astype(float).add_suffix("_na")
        out = pd.concat([out, na_df], axis=1)

    out[spec["cats"]] = frame[spec["cats"]].astype("string").fillna("__MISSING__").astype(str)
    return out, spec

features = feature_sets(test)

T_xgb, _ = model_input(
    features["raw"], "xgboost", artifacts["xgb_cats"]
)

T_cat, _ = model_input(
    features["compact"], "catboost", artifacts["cat_cats"]
)

T_linear, _ = linear_frame(
    features["selected"], artifacts["lin_spec"]
)

T_xgb = T_xgb[artifacts["xgb_columns"]]
T_cat = T_cat[artifacts["cat_columns"]]

T_xgb = T_xgb.astype(artifacts["xgb_dtypes"])
T_linear = artifacts["preprocessor"].transform(T_linear)

def ensemble_predict(models, X):
    preds = [model.predict(X) for model in models]
    preds = np.clip(preds, np.log1p(0.1), np.log1p(140.7))
    return np.mean(preds, axis=0)

pred_xgb = ensemble_predict(artifacts["xgb"], T_xgb)
pred_cat = ensemble_predict(artifacts["cat"], T_cat)
pred_mlp = ensemble_predict(artifacts["mlp"], T_linear)
pred_ridge = ensemble_predict([artifacts["ridge"]], T_linear)

predictions = np.column_stack([
    pred_xgb,
    pred_cat,
    pred_mlp,
    pred_ridge
])

pred = predictions @ artifacts["weights"]
pred += artifacts["intercept"]

raw_test, _ = linear_frame(
    features["raw"], artifacts["raw_spec"]
)

Z_test = artifacts["embedder"].transform(raw_test)

dist, idx = artifacts["nn"].kneighbors(Z_test)

dist = dist.ravel()
idx = idx.ravel()

pred = np.where(
    dist <= 1,
    0.3 * pred + 0.7 * artifacts["y"][idx],
    pred
)

pred = np.clip(pred, np.log1p(0.1), np.log1p(140.7))

submission = pd.DataFrame({
    "project_id": test["project_id"],
    "hours_spent": np.expm1(pred)
})

submission.to_csv("predictions.csv", index=False)