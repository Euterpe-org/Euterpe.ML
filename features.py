"""Feature extraction: per-window compound NPS-superposition features.

Design principles:
- All features must be extractable from BOTH official JSON and MDMC BMS
- Non-playable notes (visual effects, animations) are filtered out
- Special note types (Gear, Ghost, Masher, short Hold) get dedicated handling
- Time-series analysis captures density distribution, not just averages
- Pattern detection includes temporal clustering, not just ratios

Feature count: ~96 total
- NPS windowed stats: 1s/2s/5s/10s × {max,p50,p75,p90,p95,p99,std} = 28 features
- Basic stats: bpm, total_notes, duration, nps, intervals, air/lane/ratios = ~22
- Pattern ratios + ×nps interactions + density_max = ~37
- Engineered interactions: nps_active, masher_pressure, peak_ratio, total×peak, fast_ratio = 5
"""

import json
import math
from collections import Counter
from pathlib import Path

import numpy as np

OUTPUT_DIR = Path("data/mappings")

# ============================================================
# Note type classification (by ibms_id)
# ============================================================
# Active playable: player must hit/hold/mash these with precise timing
_ACTIVE_IBMS = {
    "01", "02", "03", "04", "05", "06", "07", "08", "09",  # Small/Medium
    "0A", "0B",  # Large
    "0C", "0D",  # Raider, Hammer
    "0E",  # Gemini
    "0F",  # Hold
    "0G",  # Masher
    "0I", "0J",  # Upside-down Raider/Hammer
    "11", "12",  # Boss Melee
    "13", "14", "15",  # Boss Projectile (player must hit)
    "16", "17",  # Boss Masher
    "21",  # Ghost (hidden note, player must hit — harder than normal)
    "30", "31", "32", "33",  # Medium Bullet
    "34", "35", "36", "37",  # Small Bullet
    "38", "39", "3A", "3B",  # Large Bullet
    "3C", "3D", "3E", "3F",  # Boss Bullet
    "3G", "3H", "3I",  # Extra Bullet
    "40", "41", "42",  # April fools
    "M0", "M1", "M2", "M5", "M6", "M7", "MA", "MB", "MC", "MD", "ME", "MF", "MG", "MH", "MI", "MJ", "MK", "ML",
}
# Collectibles: touch to collect, no timing needed — only lane-switch matters
_COLLECTIBLE_IBMS = {"20", "23"}  # PItem, Note
# Combined for filtering purposes
_PLAYABLE_IBMS = _ACTIVE_IBMS | _COLLECTIBLE_IBMS
# Gear: must dodge, not hit
_GEAR_IBMS = {"0H", "18"}
# Ghost: playable but hidden, harder
_GHOST_IBMS = {"21"}
# Directional: non-horizontal entry
_DIRECTIONAL_IBMS = {"02", "03", "05", "06", "08", "09", "0I", "0J"}
# Gemini
_GEMINI_IBMS = {"0E"}
# Masher
_MASHER_IBMS = {"0G", "16", "17"}
# Hold
_HOLD_IBMS = {"0F"}
# Heart: ignore
_HEART_IBMS = {"22"}

# Short hold threshold (seconds) — below this, treat as tap note
_TAP_HOLD_THRESHOLD = 0.05

# Caches
_speed_cache = None
_ibms_cache = None


def _get_speed_map() -> dict[str, int]:
    global _speed_cache
    if _speed_cache is None:
        _speed_cache = {k: int(v) for k, v in json.load(open(OUTPUT_DIR / "notedata_uid_speed.json")).items()}
    return _speed_cache


def _get_ibms_map() -> dict[str, str]:
    global _ibms_cache
    if _ibms_cache is None:
        _ibms_cache = json.load(open(OUTPUT_DIR / "notedata_uid_ibms.json"))
    return _ibms_cache


# ============================================================
# Main feature extraction
# ============================================================
def extract_features(notes: list[dict], bpm: float) -> dict | None:
    if not notes or bpm <= 0:
        return None

    ibms_map = _get_ibms_map()
    speed_map = _get_speed_map()

    # ── Step 1: Filter and classify notes ──
    playable = []       # Active notes that require precise timing
    collectibles = []   # Touch-to-collect, only lane-switch matters
    gear_count = 0
    ghost_count = 0
    visual_effect_count = 0
    masher_occupied_ranges = []  # [(start, end), ...]

    gear_notes = []  # [{t, p}] for gear notes (dodge obstacles)

    for n in notes:
        cd = n.get("configData", {})
        uid = cd.get("note_uid", "")
        if not uid:
            continue
        ibms = cd["ibms"] if cd.get("ibms") is not None else ibms_map.get(uid, "")

        # Skip heart
        if ibms in _HEART_IBMS:
            continue

        # Gear: count separately and track timing
        if ibms in _GEAR_IBMS:
            gear_count += 1
            gear_notes.append({"t": cd.get("time", 0), "p": cd.get("pathway", 0)})
            continue

        # Collectible: track separately, don't mix into NPS/pattern calculations
        if ibms in _COLLECTIBLE_IBMS:
            if not n.get("isLongPressing", False) and not n.get("isLongPressEnd", False):
                collectibles.append({
                    "t": cd.get("time", 0),
                    "p": cd.get("pathway", 0),
                })
            continue

        # Active playable check
        if ibms not in _ACTIVE_IBMS:
            visual_effect_count += 1
            continue

        # Ghost flag
        is_ghost = ibms in _GHOST_IBMS

        # Hold: check if tap-hold (length < threshold)
        length = cd.get("length", 0)
        is_hold_start = ibms in _HOLD_IBMS and length > _TAP_HOLD_THRESHOLD
        is_tap_hold = ibms in _HOLD_IBMS and 0 < length <= _TAP_HOLD_THRESHOLD

        # Masher: track occupied time
        is_masher_start = ibms in _MASHER_IBMS and length > 0
        if is_masher_start:
            t = cd.get("time", 0)
            masher_occupied_ranges.append((t, t + length))

        # Skip hold/masher tick notes (generated by game, not real notes)
        if n.get("isLongPressing", False) or n.get("isLongPressEnd", False):
            continue

        playable.append({
            "t": cd.get("time", 0),
            "p": cd.get("pathway", 0),  # 0=ground, 1=air
            "uid": uid,
            "ibms": ibms,
            "length": length,
            "is_hold": is_hold_start,
            "is_tap_hold": is_tap_hold,
            "is_masher": is_masher_start,
            "is_gemini": ibms in _GEMINI_IBMS,
            "is_ghost": is_ghost,
            "is_directional": ibms in _DIRECTIONAL_IBMS,
            "speed": cd["speed"] if cd.get("speed") is not None else speed_map.get(uid, 1),
        })

    playable.sort(key=lambda x: x["t"])
    total = len(playable)
    if total < 10:
        return None

    times = [n["t"] for n in playable]
    duration = times[-1] - times[0]
    if duration <= 0:
        return None

    # ── Step 2: Time clustering → events (15ms tolerance) ──
    TIME_TOL = 0.015
    events = []
    cluster = [playable[0]]
    for n in playable[1:]:
        if n["t"] - cluster[-1]["t"] <= TIME_TOL:
            cluster.append(n)
        else:
            events.append(_make_event(cluster))
            cluster = [n]
    events.append(_make_event(cluster))
    ne = len(events)

    # ── Step 3: Basic features ──
    nps = total / duration

    intervals = [times[i] - times[i - 1] for i in range(1, len(times)) if times[i] > times[i - 1]]
    if intervals:
        avg_interval = np.mean(intervals)
        min_interval = min(intervals)
        interval_var = np.var(intervals)
        interval_p10 = np.percentile(intervals, 10)  # 10th percentile = sustained fast pace
    else:
        avg_interval = min_interval = interval_var = interval_p10 = 1.0

    pathways = [n["p"] for n in playable]
    air_ratio = sum(1 for p in pathways if p == 1) / total
    lane_switches = sum(1 for i in range(1, len(pathways)) if pathways[i] != pathways[i - 1])
    lane_switch_ratio = lane_switches / (total - 1)

    # Hold/masher ratios
    hold_count = sum(1 for n in playable if n["is_hold"])
    masher_count = sum(1 for n in playable if n["is_masher"])
    hold_ratio = hold_count / total
    masher_ratio = masher_count / total
    masher_total_time = sum(end - start for start, end in masher_occupied_ranges)
    masher_time_ratio = masher_total_time / duration

    # Gemini vs coincident double
    gemini_count = sum(1 for n in playable if n["is_gemini"])
    coincident_count = sum(1 for ev in events if ev["type"] == "C" and not ev["has_gemini"])
    gemini_ratio = gemini_count / total
    coincident_double_ratio = coincident_count / max(ne, 1)

    # Special notes
    ghost_ratio = sum(1 for n in playable if n["is_ghost"]) / total
    gear_ratio = gear_count / (total + gear_count) if (total + gear_count) > 0 else 0
    direction_ratio = sum(1 for n in playable if n["is_directional"]) / total

    # Speed changes
    speeds = [n["speed"] for n in playable if not n["is_hold"] and not n["is_masher"]]
    speed_changes = sum(1 for i in range(1, len(speeds)) if speeds[i] != speeds[i - 1] and speeds[i] > 0 and speeds[i - 1] > 0)
    speed_change_ratio = speed_changes / max(len(speeds) - 1, 1)

    # Visual effect density (binned for tree models)
    visual_density = visual_effect_count / duration

    # ── Step 4: Windowed NPS analysis (1s, 2s, 5s, 10s) ──
    nps_stats = {}
    for window in [1, 2, 5, 10]:
        window_nps = _windowed_nps(times, duration, window)
        wname = f"nps_{window}s"
        if window_nps:
            nps_stats[f"{wname}_max"] = max(window_nps)
            nps_stats[f"{wname}_p50"] = np.percentile(window_nps, 50)
            nps_stats[f"{wname}_p75"] = np.percentile(window_nps, 75)
            nps_stats[f"{wname}_p90"] = np.percentile(window_nps, 90)
            nps_stats[f"{wname}_p95"] = np.percentile(window_nps, 95)
            nps_stats[f"{wname}_p99"] = np.percentile(window_nps, 99)
            nps_stats[f"{wname}_std"] = np.std(window_nps)
        else:
            nps_stats[f"{wname}_max"] = nps
            nps_stats[f"{wname}_p50"] = nps
            nps_stats[f"{wname}_p75"] = nps
            nps_stats[f"{wname}_p90"] = nps
            nps_stats[f"{wname}_p95"] = nps
            nps_stats[f"{wname}_p99"] = nps
            nps_stats[f"{wname}_std"] = 0

    # ── Step 4b: NPS-superposition features (validated via per-band Spearman analysis) ──
    # Each signal is fused with NPS: signal_nps = nps × (1 + signal_value)
    # Validated discrimination rates: cv (73%), fast16 (89% at Lv.7-8),
    # speed_mix (77% at Lv.11+), phase_h (67%), lane_h, trans_h, etc.
    beat_duration = 60.0 / bpm
    gear_time_list = [g["t"] for g in gear_notes]
    superposition_stats = _compute_nps_superposition(
        playable, gear_time_list, beat_duration, ibms_map, speed_map
    )

    # ── Step 5: Busy/rest segment analysis ──
    # Busy = NPS > 3 in 2s windows, Rest = NPS <= 2
    window_nps_2s = _windowed_nps(times, duration, 2)
    if window_nps_2s:
        busy_threshold = max(3, nps * 0.5)  # adaptive threshold
        busy_segments = []
        rest_segments = []
        in_busy = False
        seg_start = 0
        for i, wnps in enumerate(window_nps_2s):
            t_pos = times[0] + i * 1.0  # 1s step
            if wnps > busy_threshold:
                if not in_busy:
                    if i > 0:
                        rest_segments.append(t_pos - seg_start)
                    seg_start = t_pos
                    in_busy = True
            else:
                if in_busy:
                    busy_segments.append(t_pos - seg_start)
                    seg_start = t_pos
                    in_busy = False
        if in_busy:
            busy_segments.append(times[-1] - seg_start)
        else:
            rest_segments.append(times[-1] - seg_start)

        busy_ratio = sum(busy_segments) / duration if busy_segments else 0
        busy_max = max(busy_segments) if busy_segments else 0
        rest_min = min(rest_segments) if rest_segments else duration
        busy_rest_balance = (np.mean(busy_segments) / np.mean(rest_segments)) if busy_segments and rest_segments and np.mean(rest_segments) > 0 else 0
    else:
        busy_ratio = busy_max = busy_rest_balance = 0
        rest_min = duration

    # ── Step 6: Difficulty curve ──
    mid = len(times) // 2
    if mid > 0 and (len(times) - mid) > 0:
        first_half_dur = times[mid] - times[0]
        second_half_dur = times[-1] - times[mid]
        nps_first = mid / first_half_dur if first_half_dur > 0 else 0
        nps_second = (len(times) - mid) / second_half_dur if second_half_dur > 0 else 0
        difficulty_backload = nps_second / nps_first if nps_first > 0 else 1.0
    else:
        difficulty_backload = 1.0

    # Sustained pressure: longest stretch where rolling 2s NPS stays above threshold
    sustained_pressure = _sustained_pressure(times, duration, nps, masher_occupied_ranges)

    # ── Step 7: Burst analysis ──
    # 1-second burst
    max_burst_1s = _max_burst(times, 1.0)
    max_burst_05s = _max_burst(times, 0.5)  # half-second micro-burst

    # ── Step 8: Pattern detection ──
    seq = [ev["type"] for ev in events]

    # #1 Alternating
    alt_notes, alt_runs = _detect_runs_alternating(seq)
    # #2 Spam (纵连)
    spam_notes, spam_runs, max_spam = _detect_runs_same(seq, events)
    spam_intensity = sum(r * r for r in spam_runs) / total if total > 0 else 0
    # #3 Consecutive doubles
    consec_dbl_notes, consec_dbl_runs = _detect_runs_char(seq, "C", min_len=3)
    dual_spam_intensity = sum(r * r for r in consec_dbl_runs if r >= 8) / total if total > 0 else 0
    # #4 Lock hand + #5 Inner stuff
    lock_hand, inner_stuff = _detect_hold_interactions(events)
    # #6 Fish egg
    fish_egg_notes = _detect_fish_egg(events)
    # #7-10, #14 Sandwich
    sw_regular, sw_double, sw_triangle, sw_spam, sw_seamless = _detect_sandwiches(events)
    # #11 Tempo irregular
    tempo_irreg = _detect_tempo_irregular(events)
    # #12-13 Multi-press
    multi_press = sum(1 for ev in events if ev["note_count"] > 2)

    # ── Step 9: Pattern temporal analysis (top patterns get density_max) ──
    pattern_density = {}
    # For each pattern, compute 5s-window max density
    for pname, pnote_count, pnote_indices in [
        ("alternating", alt_notes, _get_pattern_times(events, seq, _is_in_alternating_run)),
        ("spam", spam_notes, _get_pattern_times(events, seq, _is_in_spam_run)),
        ("fish_egg", fish_egg_notes, None),  # already counted globally
        ("sandwich_triangle", sw_triangle, None),
        ("lock_hand", lock_hand, None),
    ]:
        if pnote_indices and len(pnote_indices) > 0:
            wd = _windowed_count(pnote_indices, duration, times[0], 5)
            pattern_density[f"{pname}_density_max"] = max(wd) if wd else 0
        else:
            pattern_density[f"{pname}_density_max"] = 0

    # ── Step 10: Assemble all features ──
    base = {
        "bpm": bpm,
        "total_notes": total,
        "duration": round(duration, 3),
        "nps": round(nps, 4),
        "avg_interval": round(avg_interval, 6),
        "min_interval": round(min_interval, 6),
        "interval_variance": round(interval_var, 6),
        "interval_p10": round(interval_p10, 6),
        "air_ratio": round(air_ratio, 4),
        "lane_switch_ratio": round(lane_switch_ratio, 4),
        "hold_ratio": round(hold_ratio, 4),
        "masher_ratio": round(masher_ratio, 4),
        "masher_time_ratio": round(masher_time_ratio, 4),
        "gemini_ratio": round(gemini_ratio, 4),
        "coincident_double_ratio": round(coincident_double_ratio, 4),
        "ghost_ratio": round(ghost_ratio, 4),
        "gear_ratio": round(gear_ratio, 4),
        "direction_ratio": round(direction_ratio, 4),
        "speed_change_ratio": round(speed_change_ratio, 4),
        "visual_density": round(visual_density, 4),
        "max_burst_1s": max_burst_1s,
        "max_burst_05s": max_burst_05s,
        # Collectible features (separate from active NPS)
        "collectible_ratio": round(len(collectibles) / (total + len(collectibles)), 4) if (total + len(collectibles)) > 0 else 0,
        # Absolute note counts (for analysis output, not used by model)
        "_hold_count": hold_count,
        "_masher_count": masher_count,
        "_ghost_count": sum(1 for n in playable if n["is_ghost"]),
        "_gear_count": gear_count,
        "_collectible_count": len(collectibles),
        "_visual_count": visual_effect_count,
    }

    # Windowed NPS
    for k, v in nps_stats.items():
        base[k] = round(v, 4)

    # Busy/rest
    base["busy_ratio"] = round(busy_ratio, 4)
    base["busy_max_duration"] = round(busy_max, 2)
    base["rest_min_duration"] = round(rest_min, 2)
    base["busy_rest_balance"] = round(busy_rest_balance, 4)
    base["difficulty_backload"] = round(difficulty_backload, 4)
    base["sustained_pressure"] = round(sustained_pressure, 2)

    # Pattern ratios
    patterns = {
        "alternating": alt_notes / total if total > 0 else 0,
        "spam": spam_notes / total if total > 0 else 0,
        "spam_intensity": spam_intensity,
        "max_spam_len": max_spam,
        "consec_double": consec_dbl_notes / total if total > 0 else 0,
        "dual_spam_intensity": dual_spam_intensity,
        "lock_hand": lock_hand / total if total > 0 else 0,
        "inner_stuff": inner_stuff / total if total > 0 else 0,
        "fish_egg": fish_egg_notes / total if total > 0 else 0,
        "sandwich_regular": sw_regular / total if total > 0 else 0,
        "sandwich_double": sw_double / total if total > 0 else 0,
        "sandwich_triangle": sw_triangle / total if total > 0 else 0,
        "sandwich_spam": sw_spam / total if total > 0 else 0,
        "sandwich_seamless": sw_seamless / total if total > 0 else 0,
        "tempo_irregular": tempo_irreg / max(ne - 1, 1),
        "multi_press": multi_press / max(ne, 1),
    }

    for k, v in patterns.items():
        base[f"{k}_ratio"] = round(v, 4) if isinstance(v, float) else v

    # Pattern × nps interactions
    for k, v in patterns.items():
        base[f"{k}_x_nps"] = round(v * nps, 4)

    # Pattern density max (top patterns)
    for k, v in pattern_density.items():
        base[k] = round(v, 2)

    # ── New features: manual chart analysis + luobozi methodology ──

    # --- Rhythm regularity: fraction of intervals within 10% of median ---
    if intervals:
        median_interval = float(np.median(intervals))
        if median_interval > 0:
            rhythm_regularity = sum(
                1 for iv in intervals if abs(iv - median_interval) / median_interval <= 0.10
            ) / len(intervals)
        else:
            rhythm_regularity = 0.0
    else:
        rhythm_regularity = 0.0

    # --- Single-lane NPS in 2s windows (ground=0, air=1 separately) ---
    ground_times = [t for t, p in zip(times, pathways) if p == 0]
    air_times    = [t for t, p in zip(times, pathways) if p == 1]

    def _lane_window_nps(lane_times: list[float], window: float = 2.0) -> list[float]:
        if len(lane_times) < 2:
            return []
        t_start = times[0]
        t_end = times[-1]
        results = []
        t = t_start
        while t + window <= t_end + 0.001:
            count = sum(1 for tt in lane_times if t <= tt < t + window)
            results.append(count / window)
            t += 1.0
        return results

    ground_nps_2s = _lane_window_nps(ground_times)
    air_nps_2s    = _lane_window_nps(air_times)
    all_lane_nps  = ground_nps_2s + air_nps_2s

    if all_lane_nps:
        single_lane_max  = float(max(all_lane_nps))
        single_lane_p90  = float(np.percentile(all_lane_nps, 90))
    else:
        single_lane_max = nps
        single_lane_p90 = nps

    # --- Overlap ratio: fraction of time-clustered events with >1 note ---
    overlap_event_count = sum(1 for ev in events if ev["note_count"] > 1)
    overlap_ratio = overlap_event_count / max(ne, 1)

    # --- Overlap density max: 5s window max density of multi-note events ---
    overlap_times = [ev["t"] for ev in events if ev["note_count"] > 1]
    if overlap_times:
        ov_wd = _windowed_count(overlap_times, duration, times[0], 5)
        overlap_density_max = float(max(ov_wd)) if ov_wd else 0.0
    else:
        overlap_density_max = 0.0

    # --- Gear density max: 5s window max density of gear notes ---
    gear_times = [g["t"] for g in gear_notes]
    if gear_times:
        gear_wd = _windowed_count(gear_times, duration, times[0], 5)
        gear_density_max = float(max(gear_wd)) if gear_wd else 0.0
    else:
        gear_density_max = 0.0

    # --- Gear concurrent NPS: NPS in 5s windows that contain >=1 gear note ---
    if gear_times:
        gear_concurrent_nps_vals = []
        t = times[0]
        while t + 5.0 <= times[-1] + 0.001:
            has_gear = any(t <= gt < t + 5.0 for gt in gear_times)
            if has_gear:
                w_count = sum(1 for tt in times if t <= tt < t + 5.0)
                gear_concurrent_nps_vals.append(w_count / 5.0)
            t += 1.0
        gear_concurrent_nps = float(np.mean(gear_concurrent_nps_vals)) if gear_concurrent_nps_vals else 0.0
    else:
        gear_concurrent_nps = 0.0

    gear_nps_pressure = gear_density_max * gear_concurrent_nps

    # --- Beat division analysis (luobozi methodology) ---
    beat_duration = 60.0 / bpm  # seconds per beat
    if intervals and beat_duration > 0:
        beats_per_interval = [iv / beat_duration for iv in intervals]
        fast_16_count  = sum(1 for b in beats_per_interval if b < 0.29)
        fast_24_count  = sum(1 for b in beats_per_interval if b < 0.21)
        n_intervals    = len(intervals)
        fast_16_ratio  = fast_16_count / n_intervals
        fast_24_ratio  = fast_24_count / n_intervals

        # Longest consecutive run of 16th-or-faster intervals
        max_fast_streak = 0
        cur_streak = 0
        for b in beats_per_interval:
            if b < 0.29:
                cur_streak += 1
                max_fast_streak = max(max_fast_streak, cur_streak)
            else:
                cur_streak = 0
    else:
        fast_16_ratio  = 0.0
        fast_24_ratio  = 0.0
        max_fast_streak = 0

    bpm_fast_pressure = (bpm / 200.0) * fast_16_ratio

    if 110 <= bpm <= 170:
        slow_roll_pressure = ((170.0 - bpm) / 60.0) * fast_16_ratio
    else:
        slow_roll_pressure = 0.0

    # Store new base features
    base["rhythm_regularity"]   = round(rhythm_regularity, 4)
    base["single_lane_max"]     = round(single_lane_max, 4)
    base["single_lane_p90"]     = round(single_lane_p90, 4)
    base["overlap_ratio"]       = round(overlap_ratio, 4)
    base["overlap_density_max"] = round(overlap_density_max, 4)
    base["gear_density_max"]    = round(gear_density_max, 4)
    base["gear_concurrent_nps"] = round(gear_concurrent_nps, 4)
    base["gear_nps_pressure"]   = round(gear_nps_pressure, 4)
    base["fast_16_ratio"]       = round(fast_16_ratio, 4)
    base["fast_24_ratio"]       = round(fast_24_ratio, 4)
    base["max_fast_streak"]     = max_fast_streak
    base["bpm_fast_pressure"]   = round(bpm_fast_pressure, 4)
    base["slow_roll_pressure"]  = round(slow_roll_pressure, 4)

    # × nps interactions for new features
    for feat in [
        "rhythm_regularity", "single_lane_max", "single_lane_p90",
        "overlap_ratio", "overlap_density_max",
        "gear_density_max", "gear_concurrent_nps", "gear_nps_pressure",
        "fast_16_ratio", "fast_24_ratio", "bpm_fast_pressure", "slow_roll_pressure",
    ]:
        base[f"{feat}_x_nps"] = round(base[feat] * nps, 4)

    # ── NPS-superposition windowed features ──
    for k, v in superposition_stats.items():
        base[k] = round(v, 4)

    # ── Engineered interaction features (proven helpful) ──
    # nps_active: NPS excluding masher-occupied time
    base["nps_active"] = round(nps * (1.0 - min(masher_time_ratio, 0.9)), 4)
    # masher pressure: NPS × masher_time_ratio (contribution of mashing to total demand)
    base["nps_masher_pressure"] = round(nps * masher_time_ratio, 4)
    # peak NPS relative to overall NPS (how spikey vs sustained)
    nps_2s_p90 = nps_stats.get("nps_2s_p90", nps)
    base["nps_peak_ratio_2s"] = round(nps_2s_p90 / (nps + 1e-6), 4)
    # total notes × 5s-p90 NPS / duration: overall difficulty volume
    nps_5s_p90 = nps_stats.get("nps_5s_p90", nps)
    base["total_x_peak_nps"] = round(total * nps_5s_p90 / (duration + 1e-6), 4)
    # interval fast ratio: how much faster the fast notes are than the average
    base["interval_fast_ratio"] = round(avg_interval / (interval_p10 + 1e-6), 4)

    return base


# ============================================================
# NPS-superposition feature computation
# ============================================================
def _shannon_entropy(counts: list[int]) -> float:
    """Shannon entropy in bits."""
    total = sum(counts)
    if total == 0:
        return 0.0
    return -sum(
        (c / total) * math.log2(c / total)
        for c in counts if c > 0
    )


def _compute_nps_superposition(
    playable: list[dict],
    gear_times: list[float],
    beat_dur: float,
    ibms_map: dict,
    speed_map: dict,
) -> dict:
    """Compute NPS-superposition features: each signal fused with NPS.

    Validated via per-band Spearman correlation analysis on 1099 charts.
    Signals replace raw NPS percentiles — tree models ignore standalone
    features when raw NPS exists, but are forced to use enriched NPS
    variants when raw NPS is absent.
    """
    times = [n["t"] for n in playable]
    if len(times) < 10:
        return {}

    results = {}

    for window in [1, 2, 5, 10]:
        step = max(0.5, window / 4)
        lists: dict[str, list[float]] = {
            "cv_nps": [],               # rhythm irregularity × NPS (r=0.343 avg)
            "fast16_nps": [],            # 16th note fraction × NPS (r=0.307, best at Lv.7-8)
            "speed_mix_nps": [],         # speed type diversity × NPS (r=0.317, r=0.77 at Lv.11!)
            "phase_h_nps": [],           # beat phase entropy × NPS (r=0.300)
            "lane_h_nps": [],            # lane entropy × NPS (r=0.301)
            "trans_h_nps": [],           # transition entropy × NPS (r=0.282)
            "type_h_nps": [],            # note type entropy × NPS
            "doubles_nps": [],           # coincident double density × NPS
            "gear_p_nps": [],            # gear proximity pressure × NPS
            "density_spread_nps": [],    # density spread × NPS (r=0.311)
            "air_nps": [],               # air lane NPS
            "gnd_nps": [],               # ground lane NPS
            "max_lane_nps": [],          # max single-lane NPS
            "fast24_nps": [],            # 24th note or faster × NPS
            "hold_nps": [],              # hold density × NPS (hold-heavy charts)
            "lane_switch_nps": [],       # lane transition rate × NPS
            "phase_lane_nps": [],        # rhythm syncopation × lane chaos × NPS
            "type_trans_nps": [],        # note type diversity × transition complexity × NPS
            "speed_cv_nps": [],          # speed diversity × rhythm irregularity × NPS
            "chaos_nps": [],             # comprehensive all-entropy chaos × NPS
        }

        t = times[0]
        while t + window <= times[-1]:
            wn = [n for n in playable if t <= n["t"] < t + window]
            if len(wn) < 2:
                t += step
                continue
            nps_w = len(wn) / window
            wt = sorted(n["t"] for n in wn)
            wiv = [wt[i] - wt[i - 1] for i in range(1, len(wt)) if wt[i] > wt[i - 1]]
            wp = [n["p"] for n in wn]
            air_c = sum(1 for p in wp if p == 1)
            gnd_c = len(wp) - air_c

            # cv_nps: rhythm irregularity
            cv = float(np.std(wiv)) / (float(np.mean(wiv)) + 1e-6) if len(wiv) >= 2 else 0
            lists["cv_nps"].append(nps_w * (1 + min(cv, 2)))

            # fast16_nps: fraction of intervals at 16th note speed or faster
            fast16_frac = (
                sum(1 for iv in wiv if iv <= beat_dur * 0.26) / len(wiv) if wiv else 0
            )
            lists["fast16_nps"].append(nps_w * (1 + fast16_frac))

            # speed_mix_nps: diversity of scroll speeds in window
            w_speeds = set(n["speed"] for n in wn)
            lists["speed_mix_nps"].append(nps_w * (1 + len(w_speeds) / 3.0))

            # phase_h_nps: beat phase entropy (syncopation)
            phases = [
                int(((n["t"] % beat_dur) / beat_dur * 8) % 8) for n in wn
            ]
            h_phase = _shannon_entropy(list(Counter(phases).values())) / 3.0
            lists["phase_h_nps"].append(nps_w * (1 + h_phase))

            # lane_h_nps: lane diversity
            lists["lane_h_nps"].append(nps_w * (1 + _shannon_entropy([air_c, gnd_c])))

            # trans_h_nps: event transition entropy
            TOL = 0.015
            sorted_wn = sorted(wn, key=lambda n: n["t"])
            clusters: list[list[dict]] = [[sorted_wn[0]]]
            for n in sorted_wn[1:]:
                if n["t"] - clusters[-1][-1]["t"] <= TOL:
                    clusters[-1].append(n)
                else:
                    clusters.append([n])
            events = []
            for cl in clusters:
                lanes = set(n["p"] for n in cl)
                if len(lanes) > 1:
                    events.append("C")
                elif 1 in lanes:
                    events.append("A")
                else:
                    events.append("G")
            trans_counts: dict[tuple, int] = {}
            for i in range(1, len(events)):
                key = (events[i - 1], events[i])
                trans_counts[key] = trans_counts.get(key, 0) + 1
            h_trans = _shannon_entropy(list(trans_counts.values())) if trans_counts else 0
            lists["trans_h_nps"].append(nps_w * (1 + h_trans))

            # type_h_nps: note type diversity
            ibms_codes = [n["ibms"] if n.get("ibms") is not None else ibms_map.get(n["uid"], "") for n in wn]
            ibms_counts = Counter(ibms_codes)
            h_type = _shannon_entropy(list(ibms_counts.values()))
            lists["type_h_nps"].append(nps_w * (1 + h_type / 2.0))

            # doubles_nps: coincident double density
            n_doubles = sum(1 for c in clusters if len(c) >= 2)
            lists["doubles_nps"].append(nps_w * (1 + n_doubles / max(len(clusters), 1)))

            # gear_p_nps: gear proximity pressure
            gc = [gt for gt in gear_times if t <= gt < t + window]
            prox = sum(
                sum(1 for at in wt if 0.015 < abs(at - gt) <= 0.3)
                for gt in gc
            )
            lists["gear_p_nps"].append(prox / window + nps_w * len(gc) / window * 0.3)

            # density_spread_nps: note distribution unevenness
            n_q = 4
            q_dur = window / n_q
            q_counts = [
                sum(1 for n in wn if t + j * q_dur <= n["t"] < t + (j + 1) * q_dur)
                for j in range(n_q)
            ]
            spread = float(np.std(q_counts)) / (float(np.mean(q_counts)) + 1e-6)
            lists["density_spread_nps"].append(nps_w * (1 + spread))

            # per-lane NPS
            lists["air_nps"].append(air_c / window)
            lists["gnd_nps"].append(gnd_c / window)
            lists["max_lane_nps"].append(max(air_c, gnd_c) / window)

            # fast24_nps: 24th note or faster intervals × NPS
            fast24_frac = (
                sum(1 for iv in wiv if iv <= beat_dur * 0.18) / len(wiv) if wiv else 0
            )
            lists["fast24_nps"].append(nps_w * (1 + fast24_frac))

            # hold_nps: hold note density × NPS
            hold_c = sum(1 for n in wn if n.get("is_hold", False))
            lists["hold_nps"].append(nps_w * (1 + hold_c / max(len(wn), 1)))

            # Cross-entropy compound features: pairwise entropy interactions × NPS
            # These capture situations where MULTIPLE complexity dimensions are high simultaneously
            h_lane = _shannon_entropy([air_c, gnd_c])
            speed_div = len(w_speeds) / 3.0
            doubles_frac = n_doubles / max(len(clusters), 1)
            # Rhythm + lane chaos (syncopated rhythms across both lanes)
            lists["phase_lane_nps"].append(nps_w * (1 + h_phase) * (1 + h_lane))
            # Note type diversity + transition complexity
            lists["type_trans_nps"].append(nps_w * (1 + h_type / 2.0) * (1 + h_trans))
            # Speed diversity + rhythm unpredictability
            lists["speed_cv_nps"].append(nps_w * (1 + speed_div) * (1 + min(cv, 2)))
            # Everything at once: comprehensive chaos score
            lists["chaos_nps"].append(nps_w * (1 + h_phase + h_lane + h_trans + h_type / 2.0 + speed_div + cv))

            # lane_switch_nps: lane transitions × NPS
            sorted_wn_p = [n["p"] for n in sorted(wn, key=lambda n: n["t"])]
            switches = sum(1 for i in range(1, len(sorted_wn_p)) if sorted_wn_p[i] != sorted_wn_p[i-1])
            lists["lane_switch_nps"].append(nps_w * (1 + switches / max(len(wn) - 1, 1)))

            t += step

        wname = f"{window}s"
        for name, vals in lists.items():
            if not vals:
                continue
            for pct in [75, 90, 95]:
                results[f"{name}_{wname}_p{pct}"] = float(np.percentile(vals, pct))

    return results


# ============================================================
# Helper functions
# ============================================================
def _make_event(cluster: list[dict]) -> dict:
    lanes = set(n["p"] for n in cluster)
    has_gemini = any(n["is_gemini"] for n in cluster)
    if len(lanes) > 1:
        etype = "C"
    elif 1 in lanes:
        etype = "A"
    else:
        etype = "B"
    return {
        "t": cluster[0]["t"],
        "type": etype,
        "lanes": lanes,
        "has_gemini": has_gemini,
        "is_hold_tick": False,  # we already filtered these out
        "hold_start": any(n["is_hold"] for n in cluster),
        "hold_length": max((n["length"] for n in cluster if n["is_hold"]), default=0),
        "masher_start": any(n["is_masher"] for n in cluster),
        "masher_length": max((n["length"] for n in cluster if n["is_masher"]), default=0),
        "note_count": len(cluster),
    }


def _windowed_nps(times: list[float], duration: float, window: float) -> list[float]:
    if not times or duration <= window:
        return []
    results = []
    step = 1.0  # 1-second step
    t_start = times[0]
    t_end = times[-1]
    t = t_start
    while t + window <= t_end + 0.001:
        count = sum(1 for tt in times if t <= tt < t + window)
        results.append(count / window)
        t += step
    return results


def _windowed_count(event_times: list[float], duration: float, t0: float, window: float) -> list[float]:
    if not event_times:
        return []
    results = []
    step = 1.0
    t = t0
    while t + window <= t0 + duration + 0.001:
        count = sum(1 for tt in event_times if t <= tt < t + window)
        results.append(count / window)
        t += step
    return results


def _max_burst(times: list[float], window: float) -> int:
    if not times:
        return 0
    best = 0
    j = 0
    for i in range(len(times)):
        while j < len(times) and times[j] - times[i] <= window:
            j += 1
        best = max(best, j - i)
    return best


def _sustained_pressure(times: list[float], duration: float, avg_nps: float,
                         masher_ranges: list[tuple]) -> float:
    """Longest stretch where 2s rolling NPS stays above threshold, accounting for masher occupancy."""
    if not times or duration < 2:
        return 0
    threshold = max(4, avg_nps * 0.7)
    wnps = _windowed_nps(times, duration, 2.0)
    if not wnps:
        return 0

    best = 0
    current = 0
    for i, v in enumerate(wnps):
        if v >= threshold:
            current += 1
        else:
            # Check if this "rest" is actually masher-occupied
            t_pos = times[0] + i * 1.0
            is_masher = any(s <= t_pos <= e for s, e in masher_ranges)
            if is_masher:
                current += 1  # masher = still busy
            else:
                best = max(best, current)
                current = 0
    best = max(best, current)
    return best  # in seconds (1 unit = 1 second step)


def _detect_runs_alternating(seq: list[str]) -> tuple[int, list[int]]:
    total = 0
    runs = []
    run = 1
    for i in range(1, len(seq)):
        if seq[i] != "C" and seq[i - 1] != "C" and seq[i] != seq[i - 1]:
            run += 1
        else:
            if run >= 4:
                runs.append(run)
                total += run
            run = 1
    if run >= 4:
        runs.append(run)
        total += run
    return total, runs


def _detect_runs_same(seq: list[str], events: list[dict]) -> tuple[int, list[int], int]:
    total = 0
    runs = []
    run = 1
    for i in range(1, len(seq)):
        if seq[i] == seq[i - 1] and seq[i] in ("A", "B"):
            run += 1
        else:
            if run >= 4:
                runs.append(run)
                total += run
            run = 1
    if run >= 4:
        runs.append(run)
        total += run
    return total, runs, max(runs) if runs else 0


def _detect_runs_char(seq: list[str], char: str, min_len: int = 3) -> tuple[int, list[int]]:
    total = 0
    runs = []
    run = 1
    for i in range(1, len(seq)):
        if seq[i] == char and seq[i - 1] == char:
            run += 1
        else:
            if run >= min_len:
                runs.append(run)
                total += run
            run = 1
    if run >= min_len:
        runs.append(run)
        total += run
    return total, runs


def _detect_hold_interactions(events: list[dict]) -> tuple[int, int]:
    lock_hand = 0
    inner_stuff = 0
    active_holds = []  # [(end_time, lane)]
    for ev in events:
        active_holds = [(et, ln) for et, ln in active_holds if et > ev["t"]]
        # Check interactions BEFORE adding this event's hold/masher
        # (Bug 3 fix: evaluate even if this event starts a hold/masher)
        if active_holds:
            for _, hold_lane in active_holds:
                for lane in ev["lanes"]:
                    if lane == hold_lane:
                        inner_stuff += 1
                    else:
                        lock_hand += 1
        # Track both hold AND masher as hand-occupying (Bug 2 fix)
        if ev["hold_start"] and ev["hold_length"] > 0:
            for lane in ev["lanes"]:
                active_holds.append((ev["t"] + ev["hold_length"], lane))
        if ev["masher_start"] and ev["masher_length"] > 0:
            for lane in ev["lanes"]:
                active_holds.append((ev["t"] + ev["masher_length"], lane))
    return lock_hand, inner_stuff


def _detect_fish_egg(events: list[dict]) -> int:
    total = 0
    current = []
    for ev in events:
        if ev["type"] in ("A", "B") and not ev["masher_start"] and ev["hold_length"] == 0:
            if current and (ev["t"] - current[-1]["t"]) < 0.35:
                current.append(ev)
            else:
                total += _check_fish_egg(current)
                current = [ev]
        else:
            total += _check_fish_egg(current)
            current = []
    total += _check_fish_egg(current)
    return total


def _check_fish_egg(seg: list[dict]) -> int:
    if len(seg) < 8:
        return 0
    types = set(ev["type"] for ev in seg)
    if len(types) < 2:
        return 0
    seq = "".join(ev["type"] for ev in seg)
    # Reject pure alternating
    if all(seq[i] != seq[i + 1] for i in range(len(seq) - 1)):
        return 0
    # Reject if contains long same-lane runs (>=4)
    run = 1
    for i in range(1, len(seq)):
        if seq[i] == seq[i - 1]:
            run += 1
            if run >= 4:
                return 0
        else:
            run = 1
    return len(seg)


def _detect_sandwiches(events: list[dict]) -> tuple[int, int, int, int, int]:
    regular = double = triangle = spam = seamless = 0
    c_indices = [i for i, ev in enumerate(events) if ev["type"] == "C"]
    for di in range(1, len(c_indices)):
        prev_ci = c_indices[di - 1]
        curr_ci = c_indices[di]
        gap_events = events[prev_ci + 1: curr_ci]
        gap_types = [e["type"] for e in gap_events if e["type"] in ("A", "B")]
        if not gap_types or len(gap_types) >= 5:
            continue

        # Seamless check
        all_times = [events[prev_ci]["t"]] + [e["t"] for e in gap_events] + [events[curr_ci]["t"]]
        gap_intervals = [all_times[i + 1] - all_times[i] for i in range(len(all_times) - 1)]
        is_seamless = False
        if gap_intervals and min(gap_intervals) > 0:
            is_seamless = max(gap_intervals) / min(gap_intervals) < 1.5

        count = 2 + len(gap_types)
        if len(gap_types) == 1:
            regular += count
        elif len(gap_types) == 2:
            double += count
        else:
            is_alt = all(gap_types[i] != gap_types[i + 1] for i in range(len(gap_types) - 1))
            is_same = len(set(gap_types)) == 1
            if is_alt:
                triangle += count
            elif is_same:
                spam += count
            else:
                triangle += count

        if is_seamless:
            seamless += count

    return regular, double, triangle, spam, seamless


def _detect_tempo_irregular(events: list[dict]) -> int:
    ne = len(events)
    if ne < 5:
        return 0
    intervals = [events[i]["t"] - events[i - 1]["t"] for i in range(1, ne) if events[i]["t"] > events[i - 1]["t"]]
    if len(intervals) < 5:
        return 0

    count = 0
    WINDOW = 8
    for i in range(len(intervals)):
        start = max(0, i - WINDOW)
        end = min(len(intervals), i + WINDOW + 1)
        window = sorted(intervals[start:end])
        local_median = window[len(window) // 2]
        if local_median > 0 and intervals[i] < local_median * 0.6:
            count += 1
    return count


def _is_in_alternating_run(seq: list[str], idx: int) -> bool:
    """Check if position idx is part of an alternating run >= 4."""
    # Look backward and forward
    start = idx
    while start > 0 and seq[start] != "C" and seq[start - 1] != "C" and seq[start] != seq[start - 1]:
        start -= 1
    end = idx
    while end < len(seq) - 1 and seq[end] != "C" and seq[end + 1] != "C" and seq[end] != seq[end + 1]:
        end += 1
    return (end - start + 1) >= 4


def _is_in_spam_run(seq: list[str], idx: int) -> bool:
    if seq[idx] not in ("A", "B"):
        return False
    start = idx
    while start > 0 and seq[start - 1] == seq[idx]:
        start -= 1
    end = idx
    while end < len(seq) - 1 and seq[end + 1] == seq[idx]:
        end += 1
    return (end - start + 1) >= 4


def _get_pattern_times(events: list[dict], seq: list[str], check_fn) -> list[float]:
    return [events[i]["t"] for i in range(len(events)) if check_fn(seq, i)]
