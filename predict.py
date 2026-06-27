"""
MuseDash Chart Difficulty Prediction Pipeline
=============================================

Supports two model architectures:
  - Hybrid (default): no-fast16 single model, MAE=0.2913, 398 features
  - Legacy dual: Model A (Lv.10+) + Model B (Lv.7-9) with routing

Auto-detects which model is available in models/ directory.

Usage:
    uv run python predict.py path/to/chart.mdm
    uv run python predict.py path/to/charts/ --batch
"""

import argparse
import json
import os
import re
import sys
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import xgboost as xgb

from features import extract_features
from bms_parser import parse_bms

MODELS_DIR = Path(__file__).parent / "models"


@dataclass
class PatternReport:
    """Detected design patterns in a chart."""
    alternating: float = 0.0    # #1 alternating (ABAB)
    spam: float = 0.0           # #2 same-lane spam
    spam_intensity: float = 0.0 # #2 length-squared weighted
    max_spam_len: int = 0       # #15 longest spam run
    consec_double: float = 0.0  # #3 consecutive doubles
    lock_hand: float = 0.0      # #4 opposite lane during hold
    inner_stuff: float = 0.0    # #5 same lane during hold
    fish_egg: float = 0.0       # #6 random dense AB mix
    sandwich_regular: float = 0.0   # #7 C+1+C
    sandwich_double: float = 0.0    # #8 C+2+C
    sandwich_triangle: float = 0.0  # #9 C+3~4 alternating+C
    sandwich_spam: float = 0.0      # #10 C+3~4 same+C
    sandwich_seamless: float = 0.0  # #14 no-gap sandwich
    tempo_irregular: float = 0.0    # #11 sudden speedup
    multi_press: float = 0.0       # #12 >2 simultaneous notes
    coincident_double: float = 0.0 # same-time cross-lane double
    gemini: float = 0.0            # yellow gemini double marker
    dual_spam: float = 0.0         # #16 dual-lane spam intensity
    gear_ratio: float = 0.0    # dodge notes
    ghost_ratio: float = 0.0   # hidden notes


@dataclass
class NoteBreakdown:
    """Absolute note counts by type."""
    active: int = 0         # playable notes (計入NPS)
    hold: int = 0           # long-press notes
    masher: int = 0         # rapid-tap notes
    ghost: int = 0          # invisible notes
    gear: int = 0           # dodge notes
    collectible: int = 0    # touch-to-collect (不計入NPS)
    visual: int = 0         # visual effects (不需操作)


@dataclass
class PredictionResult:
    """Complete prediction + analysis output for a single chart map."""
    chart_name: str
    difficulty_tier: int
    claimed_level: int | None

    # Prediction
    predicted_rating: float
    model_used: str

    # Basic stats
    bpm: float
    total_notes: int
    duration_seconds: float
    notes_per_second: float

    # Density analysis
    nps_2s_p90: float
    nps_2s_p95: float
    max_burst_1s: int
    single_lane_max: float

    # Note breakdown
    notes: NoteBreakdown

    # Patterns
    patterns: PatternReport

    # Lanes
    air_ratio: float
    lane_switch_ratio: float
    direction_ratio: float

    # Hold/masher time
    hold_ratio: float
    masher_time_ratio: float

    # All features (for debugging)
    all_features: dict = field(default_factory=dict, repr=False)


def load_models():
    """Load trained models. Auto-detects hybrid vs dual model."""
    hybrid_path = MODELS_DIR / "model_hybrid.json"
    if hybrid_path.exists():
        model = xgb.XGBRegressor()
        model.load_model(str(hybrid_path))
        cols = json.load(open(MODELS_DIR / "feature_columns_hybrid.json"))
        return "hybrid", model, cols
    else:
        model_a = xgb.XGBRegressor()
        model_a.load_model(str(MODELS_DIR / "model_a_10plus.json"))
        model_b = xgb.XGBRegressor()
        model_b.load_model(str(MODELS_DIR / "model_b_7to9.json"))
        a_cols = json.load(open(MODELS_DIR / "feature_columns_a.json"))
        b_cols = json.load(open(MODELS_DIR / "feature_columns_b.json"))
        return "dual", (model_a, model_b), (a_cols, b_cols)


def predict_chart(
    mdm_path: str,
    mode: str,
    models,
    cols,
) -> list[PredictionResult]:
    """Predict difficulty for all maps in a .mdm file."""
    """Predict difficulty for all maps in a .mdm file."""
    z = zipfile.ZipFile(mdm_path)
    info = json.loads(z.read("info.json").decode("utf-8-sig"))
    base_bpm = float(info.get("bpm", 0))

    results = []
    bms_files = sorted([f for f in z.namelist() if f.endswith(".bms")])

    for bms_name in bms_files:
        diff_match = re.search(r"map(\d+)", bms_name)
        if not diff_match:
            continue
        diff_num = int(diff_match.group(1))

        diff_key = f"difficulty{diff_num}"
        claimed = info.get(diff_key, "0")
        if claimed == "0" or claimed == "?":
            continue

        try:
            claimed_level = int(claimed)
        except ValueError:
            claimed_level = None

        bms_text = z.read(bms_name).decode("utf-8-sig")
        notes, bpm = parse_bms(bms_text, base_bpm)

        if not notes:
            continue

        features = extract_features(notes, bpm)
        if not features:
            continue

        # Predict
        if mode == "hybrid":
            # Hybrid: extract v1+v2+v3 features, single model
            from features_pattern import extract_features as extract_v2
            from features_god import extract_features as extract_v3
            f2 = extract_v2(notes, bpm) or {}
            f3 = extract_v3(notes, bpm) or {}
            merged = dict(f2)
            for k, v in features.items():
                for pfx in ("cv_nps_", "fast16_nps_", "speed_mix_nps_", "phase_h_nps_",
                             "lane_h_nps_", "trans_h_nps_", "type_h_nps_", "doubles_nps_",
                             "gear_p_nps_", "density_spread_nps_", "max_lane_nps_",
                             "air_nps_", "gnd_nps_", "fast24_nps_", "hold_nps_", "lane_switch_nps_",
                             "phase_lane_nps_", "type_trans_nps_", "speed_cv_nps_", "chaos_nps_"):
                    if k.startswith(pfx):
                        merged[f"v1_{k}"] = v
                        break
            if "single_lane_max_x_nps" in features:
                merged["v1_single_lane_max_x_nps"] = features["single_lane_max_x_nps"]
            for k, v in f3.items():
                for pfx in ("speed_pressure_", "complexity_", "reading_load_", "physical_demand_", "total_intensity_"):
                    if k.startswith(pfx):
                        merged[f"god_{k}"] = v
                        break
            x_vec = np.array([[merged.get(c, 0) for c in cols]])
            pred = float(models.predict(x_vec)[0])
            pred_a = pred
            pred_b = pred
            recommended = pred
            model_used = "Hybrid"
        else:
            # Dual model: route by claimed level
            model_a, model_b = models
            a_cols, b_cols = cols
            x_vec_a = np.array([[features.get(c, 0) for c in a_cols]])
            x_vec_b = np.array([[features.get(c, 0) for c in b_cols]])
            pred_a = float(model_a.predict(x_vec_a)[0])
            pred_b = float(model_b.predict(x_vec_b)[0])
            if claimed_level is not None and claimed_level >= 10:
                recommended = pred_a
                model_used = "A (Lv.10+)"
            else:
                recommended = pred_b
                model_used = "B (Lv.7-9)"

        chart_name = os.path.basename(mdm_path).replace(".mdm", "")

        patterns = PatternReport(
            alternating=features.get("alternating_ratio", 0),
            spam=features.get("spam_ratio", 0),
            spam_intensity=features.get("spam_intensity_ratio", 0),
            max_spam_len=features.get("max_spam_len_ratio", 0),
            consec_double=features.get("consec_double_ratio", 0),
            lock_hand=features.get("lock_hand_ratio", 0),
            inner_stuff=features.get("inner_stuff_ratio", 0),
            fish_egg=features.get("fish_egg_ratio", 0),
            sandwich_regular=features.get("sandwich_regular_ratio", 0),
            sandwich_double=features.get("sandwich_double_ratio", 0),
            sandwich_triangle=features.get("sandwich_triangle_ratio", 0),
            sandwich_spam=features.get("sandwich_spam_ratio", 0),
            sandwich_seamless=features.get("sandwich_seamless_ratio", 0),
            tempo_irregular=features.get("tempo_irregular_ratio", 0),
            multi_press=features.get("multi_press_ratio", 0),
            coincident_double=features.get("coincident_double_ratio", 0),
            gemini=features.get("gemini_ratio", 0),
            dual_spam=features.get("dual_spam_intensity_ratio", 0),
            gear_ratio=features.get("gear_ratio", 0),
            ghost_ratio=features.get("ghost_ratio", 0),
        )

        notes_breakdown = NoteBreakdown(
            active=features.get("total_notes", 0),
            hold=features.get("_hold_count", 0),
            masher=features.get("_masher_count", 0),
            ghost=features.get("_ghost_count", 0),
            gear=features.get("_gear_count", 0),
            collectible=features.get("_collectible_count", 0),
            visual=features.get("_visual_count", 0),
        )

        result = PredictionResult(
            chart_name=f"{chart_name}_{bms_name.replace('.bms', '')}",
            difficulty_tier=diff_num,
            claimed_level=claimed_level,
            predicted_rating=round(recommended, 2),
            model_used=model_used,
            bpm=bpm,
            total_notes=features.get("total_notes", 0),
            duration_seconds=features.get("duration", 0),
            notes_per_second=features.get("nps", 0),
            nps_2s_p90=features.get("nps_2s_p90", 0),
            nps_2s_p95=features.get("nps_2s_p95", 0),
            max_burst_1s=features.get("max_burst_1s", 0),
            single_lane_max=features.get("single_lane_max", 0),
            notes=notes_breakdown,
            patterns=patterns,
            air_ratio=features.get("air_ratio", 0),
            lane_switch_ratio=features.get("lane_switch_ratio", 0),
            direction_ratio=features.get("direction_ratio", 0),
            hold_ratio=features.get("hold_ratio", 0),
            masher_time_ratio=features.get("masher_time_ratio", 0),
            all_features=features,
        )
        results.append(result)

    return results


def format_result(r: PredictionResult) -> str:
    """Format a prediction result as human-readable text."""
    lines = []
    lines.append(f"{'=' * 60}")
    lines.append(f"Chart: {r.chart_name}")
    lines.append(f"{'=' * 60}")
    lines.append(f"")
    lines.append(f"  Claimed level:    {r.claimed_level}")
    lines.append(f"  Model used:       {r.model_used}")
    lines.append(f"")
    lines.append(f"  >>> PREDICTED RATING: {r.predicted_rating:.2f} <<<")
    lines.append(f"")
    lines.append(f"  --- Basic Stats ---")
    lines.append(f"  BPM:              {r.bpm:.1f}")
    lines.append(f"  Duration:         {r.duration_seconds:.1f}s")
    lines.append(f"  NPS (avg):        {r.notes_per_second:.1f}")
    lines.append(f"  NPS (2s p90):     {r.nps_2s_p90:.1f}")
    lines.append(f"  NPS (2s p95):     {r.nps_2s_p95:.1f}")
    lines.append(f"  Max burst (1s):   {r.max_burst_1s}")
    lines.append(f"  Single-lane max:  {r.single_lane_max:.1f}")
    lines.append(f"")
    lines.append(f"  --- Note Breakdown ---")
    n = r.notes
    lines.append(f"  Active:           {n.active:5d}  (playable)")
    lines.append(f"  Hold:             {n.hold:5d}  ({r.hold_ratio*100:.1f}%)")
    lines.append(f"  Masher:           {n.masher:5d}  (time: {r.masher_time_ratio*100:.1f}%)")
    lines.append(f"  Ghost:            {n.ghost:5d}  (hidden)")
    lines.append(f"  Gear:             {n.gear:5d}  (dodge)")
    lines.append(f"  Collectible:      {n.collectible:5d}  (touch)")
    lines.append(f"  Visual:           {n.visual:5d}  (effect)")
    lines.append(f"")
    lines.append(f"  --- Lanes ---")
    lines.append(f"  Air ratio:        {r.air_ratio*100:.1f}%")
    lines.append(f"  Lane switches:    {r.lane_switch_ratio*100:.1f}%")
    lines.append(f"  Direction notes:  {r.direction_ratio*100:.1f}%")
    lines.append(f"")
    lines.append(f"  --- Design Patterns ---")

    p = r.patterns
    pattern_list = [
        ("#1  Alternating (ABAB)", p.alternating),
        ("#2  Spam (same-lane)", p.spam),
        ("#2  Spam intensity", p.spam_intensity),
        ("#15 Max spam length", p.max_spam_len),
        ("#3  Consecutive doubles", p.consec_double),
        ("#4  Lock hand", p.lock_hand),
        ("#5  Inner stuff", p.inner_stuff),
        ("#6  Fish egg", p.fish_egg),
        ("#7  Regular sandwich", p.sandwich_regular),
        ("#8  Double sandwich", p.sandwich_double),
        ("#9  Triangle sandwich", p.sandwich_triangle),
        ("#10 Spam sandwich", p.sandwich_spam),
        ("#14 Seamless sandwich", p.sandwich_seamless),
        ("#11 Tempo irregular", p.tempo_irregular),
        ("#12 Multi-press (>2)", p.multi_press),
        ("#16 Dual-lane spam", p.dual_spam),
        ("    Coincident double", p.coincident_double),
        ("    Gemini double", p.gemini),
        ("    Gear (dodge)", p.gear_ratio),
        ("    Ghost (hidden)", p.ghost_ratio),
    ]

    for name, val in pattern_list:
        if isinstance(val, float) and val > 0.005:
            bar = "█" * min(int(val * 40), 40)
            lines.append(f"  {name:30s}  {val*100:5.1f}%  {bar}")
        elif isinstance(val, int) and val > 0:
            lines.append(f"  {name:30s}  {val:5d}")

    lines.append(f"")
    return "\n".join(lines)


def format_result_json(r: PredictionResult) -> dict:
    """Format a prediction result as JSON-serializable dict."""
    p = r.patterns
    return {
        "chart_name": r.chart_name,
        "difficulty_tier": r.difficulty_tier,
        "claimed_level": r.claimed_level,
        "prediction": {
            "rating": r.predicted_rating,
            "model": r.model_used,
        },
        "stats": {
            "bpm": r.bpm,
            "duration": round(r.duration_seconds, 1),
            "nps": round(r.notes_per_second, 2),
            "nps_2s_p90": round(r.nps_2s_p90, 2),
            "nps_2s_p95": round(r.nps_2s_p95, 2),
            "max_burst_1s": r.max_burst_1s,
            "single_lane_max": round(r.single_lane_max, 2),
        },
        "notes": {
            "active": r.notes.active,
            "hold": r.notes.hold,
            "hold_ratio": round(r.hold_ratio, 4),
            "masher": r.notes.masher,
            "masher_time_ratio": round(r.masher_time_ratio, 4),
            "ghost": r.notes.ghost,
            "gear": r.notes.gear,
            "collectible": r.notes.collectible,
            "visual": r.notes.visual,
        },
        "patterns": {
            "alternating": {"ratio": round(p.alternating, 4)},
            "spam": {"ratio": round(p.spam, 4), "intensity": round(p.spam_intensity, 4), "max_len": p.max_spam_len},
            "consec_double": {"ratio": round(p.consec_double, 4)},
            "lock_hand": {"ratio": round(p.lock_hand, 4)},
            "inner_stuff": {"ratio": round(p.inner_stuff, 4)},
            "fish_egg": {"ratio": round(p.fish_egg, 4)},
            "sandwich_regular": {"ratio": round(p.sandwich_regular, 4)},
            "sandwich_double": {"ratio": round(p.sandwich_double, 4)},
            "sandwich_triangle": {"ratio": round(p.sandwich_triangle, 4)},
            "sandwich_spam": {"ratio": round(p.sandwich_spam, 4)},
            "sandwich_seamless": {"ratio": round(p.sandwich_seamless, 4)},
            "tempo_irregular": {"ratio": round(p.tempo_irregular, 4)},
            "multi_press": {"ratio": round(p.multi_press, 4)},
            "coincident_double": {"ratio": round(p.coincident_double, 4)},
            "gemini_double": {"ratio": round(p.gemini, 4)},
            "dual_spam": {"intensity": round(p.dual_spam, 4)},
        },
        "lanes": {
            "air_ratio": round(r.air_ratio, 4),
            "lane_switch_ratio": round(r.lane_switch_ratio, 4),
            "direction_ratio": round(r.direction_ratio, 4),
        },
    }


def main():
    parser = argparse.ArgumentParser(
        description="Predict MuseDash chart difficulty rating from .mdm files"
    )
    parser.add_argument("path", help="Path to .mdm file or directory of .mdm files")
    parser.add_argument("--batch", action="store_true", help="Process all .mdm files in directory")
    parser.add_argument("--json", action="store_true", help="Output as JSON instead of text")
    parser.add_argument("--output", "-o", help="Write output to file instead of stdout")
    args = parser.parse_args()

    loaded = load_models()
    mode = loaded[0]
    models = loaded[1]
    cols = loaded[2]
    print(f"Using {mode} model", file=sys.stderr)

    if args.batch:
        mdm_files = sorted(Path(args.path).glob("*.mdm"))
    else:
        mdm_files = [Path(args.path)]

    all_results = []

    for mdm_path in mdm_files:
        try:
            results = predict_chart(str(mdm_path), mode, models, cols)
            all_results.extend(results)
        except Exception as e:
            print(f"Error processing {mdm_path}: {e}", file=sys.stderr)

    if args.json:
        output = json.dumps([format_result_json(r) for r in all_results], indent=2, ensure_ascii=False)
    else:
        output = "\n".join(format_result(r) for r in all_results)

    if args.output:
        with open(args.output, "w", encoding="utf-8") as f:
            f.write(output)
        print(f"Results written to {args.output}")
    else:
        sys.stdout.buffer.write(output.encode("utf-8"))
        sys.stdout.buffer.write(b"\n")


if __name__ == "__main__":
    main()
