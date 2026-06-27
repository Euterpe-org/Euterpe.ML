"""Build a unified, clean dataset from all sources.

Sources:
  1. Official MuseDash charts with luobozi community ratings (萝卜子定数)
  2. MDCP (CustomPlay) charts with MDCP community ratings

Output:
  data/unified/dataset.json — one row per chart, with:
    - source: "official" or "mdcp"
    - chart_id: unique identifier
    - song: song name
    - difficulty_tier: 1=萌新, 2=高手, 3=大触, 4=里谱 (official) or "master" (mdcp)
    - target: decimal difficulty rating (float)
    - rating_source: "luobozi" or "mdcp"
    - all extracted features
"""

import json
import os
import re
import sys
import io
import unicodedata

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")

OUTPUT_DIR = "data/datasets"
os.makedirs(OUTPUT_DIR, exist_ok=True)

FEATURE_KEYS = None  # Will be set from first dataset loaded


def get_feature_keys(row: dict) -> list[str]:
    """Extract feature keys (everything that's not metadata)."""
    skip = {
        "map_name", "song", "map_number", "target_luobozi",
        "target_mdcp", "mdcp_id", "section", "claimed_level", "composer",
    }
    return [k for k in row.keys() if k not in skip]


def load_official() -> list[dict]:
    """Load official charts with luobozi ratings."""
    rows = json.load(open("data/datasets/dataset_luobozi_v6.json", encoding="utf-8"))

    tier_names = {1: "萌新", 2: "高手", 3: "大触", 4: "里谱", 5: "Special"}
    results = []

    for r in rows:
        target = r.get("target_luobozi")
        if target is None:
            continue

        map_name = r["map_name"]
        # Skip map5 (special)
        if "map5" in map_name:
            continue

        map_num = r.get("map_number", 0)
        song = r.get("song", "")

        global FEATURE_KEYS
        if FEATURE_KEYS is None:
            FEATURE_KEYS = get_feature_keys(r)

        features = {k: r.get(k, 0) for k in FEATURE_KEYS}

        results.append({
            "source": "official",
            "chart_id": map_name,
            "song": song,
            "difficulty_tier": map_num,
            "difficulty_name": tier_names.get(map_num, str(map_num)),
            "target": float(target),
            "rating_source": "luobozi",
            **features,
        })

    return results


def norm_name(s: str) -> str:
    """Normalize song name for matching."""
    if not s:
        return ""
    s = unicodedata.normalize("NFKC", s)
    s = s.lower().strip()
    s = re.sub(r"[^a-z0-9\u3000-\u9fff\u30a0-\u30ff\u3040-\u309f\uff00-\uffef]", "", s)
    return s


def load_mdcp() -> list[dict]:
    """Load MDCP charts matched with MDCP decimal ratings."""
    features = json.load(open("data/datasets/dataset_mdcp.json", encoding="utf-8"))
    ratings = json.load(open("data/mdcp/mdcp_ratings.json", encoding="utf-8"))

    # Build rating lookup by normalized name
    rating_by_name = {}
    for r in ratings:
        n = norm_name(r["name"])
        if n and n not in rating_by_name:
            rating_by_name[n] = r

    global FEATURE_KEYS
    if FEATURE_KEYS is None and features:
        FEATURE_KEYS = get_feature_keys(features[0])

    results = []
    for f in features:
        n = norm_name(f.get("song", ""))
        rating_entry = rating_by_name.get(n)
        if rating_entry is None:
            continue

        rating = rating_entry["rating"]
        if rating <= 0:
            continue

        feat_vals = {k: f.get(k, 0) for k in FEATURE_KEYS}

        results.append({
            "source": "mdcp",
            "chart_id": f["map_name"],
            "song": f.get("song", ""),
            "difficulty_tier": 3,  # MDCP charts are typically "master" equivalent
            "difficulty_name": "master",
            "target": float(rating),
            "rating_source": "mdcp",
            **feat_vals,
        })

    return results


def main():
    print("Loading official charts...")
    official = load_official()
    print(f"  {len(official)} entries")

    print("Loading MDCP charts...")
    mdcp = load_mdcp()
    print(f"  {len(mdcp)} entries")

    # Combine
    unified = official + mdcp
    print(f"\nTotal unified: {len(unified)}")

    # Stats
    from collections import Counter
    print("\nBy source:")
    src_counts = Counter(r["source"] for r in unified)
    for src, cnt in src_counts.items():
        print(f"  {src}: {cnt}")

    print("\nBy integer level:")
    lv_counts = Counter((r["source"], int(r["target"])) for r in unified)
    all_lvs = sorted(set(int(r["target"]) for r in unified))
    print(f"{'Lv':>5s} {'Official':>10s} {'MDCP':>10s} {'Total':>10s}")
    for lv in all_lvs:
        o = lv_counts.get(("official", lv), 0)
        m = lv_counts.get(("mdcp", lv), 0)
        print(f"  {lv:2d}   {o:10d} {m:10d} {o + m:10d}")
    print(f"{'Sum':>5s} {src_counts['official']:10d} {src_counts.get('mdcp', 0):10d} {len(unified):10d}")

    # Feature list
    print(f"\nFeature columns: {len(FEATURE_KEYS)}")

    # Save
    out_path = os.path.join(OUTPUT_DIR, "dataset.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(unified, f, ensure_ascii=False, indent=2)
    print(f"\nSaved to {out_path}")

    # Save feature column list
    with open(os.path.join(OUTPUT_DIR, "feature_columns.json"), "w") as f:
        json.dump(FEATURE_KEYS, f, indent=2)

    # Save summary
    summary = {
        "total": len(unified),
        "sources": dict(src_counts),
        "feature_count": len(FEATURE_KEYS),
        "level_range": [min(r["target"] for r in unified), max(r["target"] for r in unified)],
        "level_distribution": {
            str(lv): lv_counts.get(("official", lv), 0) + lv_counts.get(("mdcp", lv), 0)
            for lv in all_lvs
        },
    }
    with open(os.path.join(OUTPUT_DIR, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print("Done.")


if __name__ == "__main__":
    main()
