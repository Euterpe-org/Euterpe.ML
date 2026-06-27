"""
Model Training Script
=====================

Three training modes:
  --mode production   Train dual model (Model A/B) on all data → models/
  --mode evaluate     Hold out 20% for testing, reports metrics
  --mode hybrid       Train no-fast16 single model (best research model) → models/

Usage:
    uv run python train.py --mode production
    uv run python train.py --mode evaluate
    uv run python train.py --mode hybrid

Data notes:
    The target is a decimal difficulty rating. Label precision varies by level,
    and prediction quality degrades toward the lower levels accordingly:
      - Official charts: fine decimal community ratings exist only from Lv7 up;
        below Lv7 the rating is effectively the integer level (no fractional
        precision).
      - CP charts: decimal ratings exist at every level, but below ~Lv6 they
        are vague and ambiguous.
    These low-level charts are still used as training targets; their coarse or
    ambiguous labels are simply why accuracy is weaker at the bottom of the range.
"""

import argparse
import json
import os
import sys
import io

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, cross_val_predict
from sklearn.metrics import mean_absolute_error
import xgboost as xgb

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")

import functools
print = functools.partial(print, flush=True)

MODELS_DIR = "models"
DATASET_PATH = "data/datasets/dataset_luobozi_v6.json"
BAND_FEATURES_PATH = "models/band_specific_features.json"

DUAL_PARAMS = {
    "n_estimators": 800, "max_depth": 4, "learning_rate": 0.03,
    "subsample": 0.8, "colsample_bytree": 0.8, "random_state": 42, "n_jobs": -1,
}
HYBRID_PARAMS = {
    "n_estimators": 1200, "max_depth": 4, "learning_rate": 0.02,
    "subsample": 0.8, "colsample_bytree": 0.8, "random_state": 42, "n_jobs": -1,
}

V1_COMPOUND_PFX = (
    "cv_nps_", "fast16_nps_", "speed_mix_nps_", "phase_h_nps_",
    "lane_h_nps_", "trans_h_nps_", "type_h_nps_", "doubles_nps_",
    "gear_p_nps_", "density_spread_nps_", "max_lane_nps_",
    "air_nps_", "gnd_nps_", "fast24_nps_", "hold_nps_", "lane_switch_nps_",
    "phase_lane_nps_", "type_trans_nps_", "speed_cv_nps_", "chaos_nps_",
)
GOD_PFX = ("speed_pressure_", "complexity_", "reading_load_", "physical_demand_", "total_intensity_",)


def load_dual_data():
    """Load data for dual model (legacy)."""
    band = json.load(open(BAND_FEATURES_PATH, encoding="utf-8"))
    a_cols = band["model_a_features"]
    b_cols = band["model_b_features"]
    rows = json.load(open(DATASET_PATH, encoding="utf-8"))
    df = pd.DataFrame(rows)
    df = df[df["target_luobozi"].notna() & ~df["map_name"].str.contains("map5")].copy()
    return df, a_cols, b_cols


def load_hybrid_data():
    """Load data for hybrid model (v1+v2+v3, no-fast16)."""
    from features import extract_features as extract_v1
    from features_pattern import extract_features as extract_v2
    from features_god import extract_features as extract_v3
    from mdcp_parser import parse_mdcp_score

    off_old = json.load(open("data/datasets/dataset_luobozi_v6.json", encoding="utf-8"))
    tm = {r["map_name"]: r["target_luobozi"] for r in off_old if r.get("target_luobozi") is not None}
    sm = {r["map_name"]: r["song"] for r in off_old}
    rows = []

    for fname in sorted(os.listdir("data/official_charts")):
        if fname.startswith("_"):
            continue
        data = json.load(open(f"data/official_charts/{fname}", encoding="utf-8"))
        for m in data:
            mn = m["mapName"]
            if mn not in tm or "map5" in mn:
                continue
            f1 = extract_v1(m["notes"], m["bpm"])
            f2 = extract_v2(m["notes"], m["bpm"])
            f3 = extract_v3(m["notes"], m["bpm"])
            if not f1 or not f2 or not f3:
                continue
            merged = dict(f2)
            for k, v in f1.items():
                if any(k.startswith(p) for p in V1_COMPOUND_PFX):
                    merged[f"v1_{k}"] = v
            if "single_lane_max_x_nps" in f1:
                merged["v1_single_lane_max_x_nps"] = f1["single_lane_max_x_nps"]
            for k, v in f3.items():
                if any(k.startswith(p) for p in GOD_PFX):
                    merged[f"god_{k}"] = v
            merged["target"] = tm[mn]
            merged["song"] = sm.get(mn, "")
            merged["map_name"] = mn
            rows.append(merged)

    cb = os.environ.get("MDCP_EXPORTS_DIR", "data/mdcp/exports")
    cp_m = json.load(open("data/mdcp/matched_ratings_clean.json", encoding="utf-8"))
    for m in cp_m:
        fp = os.path.join(cb, m["export_file"])
        if not os.path.exists(fp):
            continue
        notes, bpm = parse_mdcp_score(open(fp, encoding="utf-8").read())
        if not notes:
            continue
        f1 = extract_v1(notes, bpm)
        f2 = extract_v2(notes, bpm)
        f3 = extract_v3(notes, bpm)
        if not f1 or not f2 or not f3:
            continue
        merged = dict(f2)
        for k, v in f1.items():
            if any(k.startswith(p) for p in V1_COMPOUND_PFX):
                merged[f"v1_{k}"] = v
        if "single_lane_max_x_nps" in f1:
            merged["v1_single_lane_max_x_nps"] = f1["single_lane_max_x_nps"]
        for k, v in f3.items():
            if any(k.startswith(p) for p in GOD_PFX):
                merged[f"god_{k}"] = v
        merged["target"] = m["target"]
        merged["song"] = m["name"]
        merged["map_name"] = m["export_id"]
        rows.append(merged)

    df = pd.DataFrame(rows).fillna(0)

    # Build feature set: v1 compound (no fast16) + god + v2 struct
    all_feat = [c for c in df.columns if c not in ("map_name", "song", "source", "target")]
    v1_nof16 = [c for c in all_feat if c.startswith("v1_") and "fast16_nps" not in c]
    god_feat = [c for c in all_feat if c.startswith("god_")]
    v2_struct = [c for c in all_feat if not c.startswith("v1_") and not c.startswith("god_")
                 and not any(c.startswith(p) for p in ("lane_h_", "trans_h_", "phase_h_"))
                 and "_r_r_" not in c and "_f_" not in c]
    feature_cols = sorted(set(v1_nof16 + god_feat + v2_struct))

    return df, feature_cols


def train_hybrid(df, feature_cols):
    """Train no-fast16 single model on all data."""
    print("=" * 60)
    print("MODE: HYBRID (no-fast16 single model, Official+CP)")
    print("=" * 60)

    y = df["target"].values
    g = df["song"].values
    X = df[feature_cols].fillna(0).values

    # Cross-validation metrics
    gkf = GroupKFold(n_splits=5)
    yp = cross_val_predict(xgb.XGBRegressor(**HYBRID_PARAMS), X, y, cv=gkf, groups=g)
    mae = mean_absolute_error(y, yp)

    print(f"\nCharts: {len(df)}, Features: {len(feature_cols)}")
    print(f"CV MAE: {mae:.4f}")
    for lv in [7, 8, 9, 10, 11, 12]:
        mask = (y >= lv) & (y < lv + 1)
        if mask.sum() > 0:
            print(f"  Lv.{lv}: {mean_absolute_error(y[mask], yp[mask]):.4f} (n={mask.sum()})")

    # Train on all data and save
    model = xgb.XGBRegressor(**HYBRID_PARAMS)
    model.fit(X, y)
    model.save_model(f"{MODELS_DIR}/model_hybrid.json")

    with open(f"{MODELS_DIR}/feature_columns_hybrid.json", "w") as f:
        json.dump(feature_cols, f, indent=2)

    meta = {
        "mode": "hybrid",
        "version": "no-fast16-v1+v2+v3",
        "model": {
            "file": "model_hybrid.json",
            "range": "all levels",
            "samples": len(y),
            "features": len(feature_cols),
            "cv_mae": round(mae, 4),
        },
        "feature_file": "feature_columns_hybrid.json",
        "params": HYBRID_PARAMS,
    }
    with open(f"{MODELS_DIR}/metadata.json", "w") as f:
        json.dump(meta, f, indent=2)

    print(f"\nModel saved: {MODELS_DIR}/model_hybrid.json ({len(feature_cols)} features)")
    print(f"Feature list: {MODELS_DIR}/feature_columns_hybrid.json")
    print(f"Metadata: {MODELS_DIR}/metadata.json")


def train_production(df, a_cols, b_cols):
    """Train dual model on all data (legacy)."""
    print("=" * 60)
    print("MODE: PRODUCTION (dual model, legacy)")
    print("=" * 60)

    df_h = df[df["target_luobozi"] >= 10.0].copy()
    X_h, y_h = df_h[a_cols].values, df_h["target_luobozi"].values
    model_a = xgb.XGBRegressor(**DUAL_PARAMS)
    model_a.fit(X_h, y_h)
    model_a.save_model(f"{MODELS_DIR}/model_a_10plus.json")
    print(f"\nModel A (Lv.10+): {len(y_h)} samples, {len(a_cols)} features")

    df_m = df[(df["target_luobozi"] >= 7.0) & (df["target_luobozi"] < 10.0)].copy()
    X_m, y_m = df_m[b_cols].values, df_m["target_luobozi"].values
    model_b = xgb.XGBRegressor(**DUAL_PARAMS)
    model_b.fit(X_m, y_m)
    model_b.save_model(f"{MODELS_DIR}/model_b_7to9.json")
    print(f"Model B (Lv.7-9): {len(y_m)} samples, {len(b_cols)} features")

    gkf = GroupKFold(n_splits=5)
    yp_h = cross_val_predict(xgb.XGBRegressor(**DUAL_PARAMS), X_h, y_h, cv=gkf, groups=df_h["song"].values)
    yp_m = cross_val_predict(xgb.XGBRegressor(**DUAL_PARAMS), X_m, y_m, cv=gkf, groups=df_m["song"].values)
    print(f"\nModel A CV MAE: {mean_absolute_error(y_h, yp_h):.4f}")
    print(f"Model B CV MAE: {mean_absolute_error(y_m, yp_m):.4f}")

    with open(f"{MODELS_DIR}/feature_columns_a.json", "w") as f:
        json.dump(a_cols, f, indent=2)
    with open(f"{MODELS_DIR}/feature_columns_b.json", "w") as f:
        json.dump(b_cols, f, indent=2)
    print(f"\nModels saved to {MODELS_DIR}/")


def train_evaluate(df, a_cols, b_cols):
    """Hold out 20% by song for evaluation (legacy dual model)."""
    print("=" * 60)
    print("MODE: EVALUATE (dual model, 80/20 holdout)")
    print("=" * 60)

    df_7p = df[df["target_luobozi"] >= 7.0].copy()
    y = df_7p["target_luobozi"].values
    groups = df_7p["song"].values

    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    train_idx, test_idx = next(gss.split(df_7p, y, groups))
    df_train, df_test = df_7p.iloc[train_idx], df_7p.iloc[test_idx]
    y_test = df_test["target_luobozi"].values

    print(f"\nTrain: {len(train_idx)} | Test: {len(test_idx)}")

    model_a = xgb.XGBRegressor(**DUAL_PARAMS)
    model_a.fit(df_train[df_train["target_luobozi"] >= 10][a_cols].values,
                df_train[df_train["target_luobozi"] >= 10]["target_luobozi"].values)
    model_b = xgb.XGBRegressor(**DUAL_PARAMS)
    model_b.fit(df_train[(df_train["target_luobozi"] >= 7) & (df_train["target_luobozi"] < 10)][b_cols].values,
                df_train[(df_train["target_luobozi"] >= 7) & (df_train["target_luobozi"] < 10)]["target_luobozi"].values)

    preds = np.zeros_like(y_test)
    for i in range(len(y_test)):
        if y_test[i] >= 10:
            preds[i] = model_a.predict(df_test.iloc[i:i+1][a_cols].values)[0]
        else:
            preds[i] = model_b.predict(df_test.iloc[i:i+1][b_cols].values)[0]

    mae = mean_absolute_error(y_test, preds)
    print(f"\nHoldout MAE: {mae:.4f}")
    print(f"Within ±0.5: {np.mean(np.abs(y_test - preds) <= 0.5) * 100:.1f}%")
    for lv in range(7, 13):
        mask = (y_test >= lv) & (y_test < lv + 1)
        if mask.sum() > 0:
            print(f"  Lv.{lv}: MAE={np.mean(np.abs(preds[mask] - y_test[mask])):.3f} (n={mask.sum()})")


def main():
    parser = argparse.ArgumentParser(description="Train difficulty prediction models")
    parser.add_argument("--mode", choices=["production", "evaluate", "hybrid"], default="hybrid",
                        help="hybrid: best single model. production/evaluate: legacy dual model.")
    args = parser.parse_args()

    if args.mode == "hybrid":
        print("Loading hybrid data (v1+v2+v3, Official+CP)...")
        df, feature_cols = load_hybrid_data()
        train_hybrid(df, feature_cols)
    else:
        df, a_cols, b_cols = load_dual_data()
        if args.mode == "production":
            train_production(df, a_cols, b_cols)
        else:
            train_evaluate(df, a_cols, b_cols)


if __name__ == "__main__":
    main()
