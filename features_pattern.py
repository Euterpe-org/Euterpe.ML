"""Pattern-based feature extraction: 3ms clustering, baseline-relative patterns.

Architecture:
  Layer 0: Note classification (ACTIVE/GEAR/COLLECT/SKIP)
  Layer 1: Trim, 3ms clustering, rhythm baseline
  Layer 2: Pattern marking (priority-based, mutually exclusive)
  Layer 3: Sandwich detection (C-event pairing)
  Layer 4: Hold/Masher interaction
  Layer 5: Independent patterns (tempo irregular, multi-press, minefield)
  Layer 6: Windowed triple-fusion features (pattern × NPS × entropy)
  Layer 7: Feature assembly

Design principles:
  - All patterns relative to rhythm baseline (no absolute thresholds)
  - Priority system prevents overlapping counts
  - Every non-universal feature fused with time window + NPS + entropy
  - Trim: first to last interactive note (playable + gear, excluding collectible)
  - 3ms clustering (down from 15ms)
  - Ghost = active tap with higher difficulty (tracked separately)
  - Masher has no lane distinction for interactions
"""

import json
import math
from collections import Counter
from pathlib import Path

import numpy as np

OUTPUT_DIR = Path("data/mappings")

# ============================================================
# Note type classification (by ibms_id) — same as v1
# ============================================================
_ACTIVE_IBMS = {
    "01", "02", "03", "04", "05", "06", "07", "08", "09",
    "0A", "0B", "0C", "0D", "0E", "0F", "0G",
    "0I", "0J",
    "11", "12", "13", "14", "15", "16", "17",
    "21",
    "30", "31", "32", "33", "34", "35", "36", "37",
    "38", "39", "3A", "3B", "3C", "3D", "3E", "3F",
    "3G", "3H", "3I",
    "40", "41", "42",
    "M0", "M1", "M2", "M5", "M6", "M7", "MA", "MB", "MC", "MD",
    "ME", "MF", "MG", "MH", "MI", "MJ", "MK", "ML",
}
_COLLECTIBLE_IBMS = {"20", "23"}
_GEAR_IBMS = {"0H", "18"}
_GHOST_IBMS = {"21"}
_DIRECTIONAL_IBMS = {"02", "03", "05", "06", "08", "09", "0I", "0J"}
_GEMINI_IBMS = {"0E"}
_MASHER_IBMS = {"0G", "16", "17"}
_HOLD_IBMS = {"0F"}
_HEART_IBMS = {"22"}

_TAP_HOLD_THRESHOLD = 0.05
_CLUSTER_TOLERANCE = 0.003  # 3ms
_FAST_RATIO = 0.75   # interval < baseline * 0.75 → FAST
_SLOW_RATIO = 1.25   # interval > baseline * 1.25 → SLOW

# Speed/ibms map caches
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
# Layer 0: Note classification
# ============================================================
def _classify_notes(notes: list[dict], bpm: float):
    """Classify raw notes into playable/gear/collectible/visual_effect."""
    ibms_map = _get_ibms_map()
    speed_map = _get_speed_map()

    playable = []
    gear_notes = []
    collectibles = []
    visual_effect_count = 0
    masher_ranges = []

    for n in notes:
        cd = n.get("configData", {})
        uid = cd.get("note_uid", "")
        if not uid:
            continue
        ibms = cd["ibms"] if cd.get("ibms") is not None else ibms_map.get(uid, "")

        if ibms in _HEART_IBMS:
            continue
        if ibms in _GEAR_IBMS:
            gear_notes.append({
                "t": cd.get("time", 0),
                "p": cd.get("pathway", 0),
                "ibms": ibms,
            })
            continue
        if ibms in _COLLECTIBLE_IBMS:
            if not n.get("isLongPressing", False) and not n.get("isLongPressEnd", False):
                collectibles.append({
                    "t": cd.get("time", 0),
                    "p": cd.get("pathway", 0),
                })
            continue
        if ibms not in _ACTIVE_IBMS:
            visual_effect_count += 1
            continue

        length = cd.get("length", 0)
        is_hold_start = ibms in _HOLD_IBMS and length > _TAP_HOLD_THRESHOLD
        is_tap_hold = ibms in _HOLD_IBMS and 0 < length <= _TAP_HOLD_THRESHOLD
        is_masher_start = ibms in _MASHER_IBMS and length > 0

        if is_masher_start:
            t = cd.get("time", 0)
            masher_ranges.append((t, t + length))

        if n.get("isLongPressing", False) or n.get("isLongPressEnd", False):
            continue

        speed = cd["speed"] if cd.get("speed") is not None else speed_map.get(uid, 1)

        playable.append({
            "t": cd.get("time", 0),
            "p": cd.get("pathway", 0),
            "uid": uid,
            "ibms": ibms,
            "length": length,
            "speed": speed,
            "is_hold": is_hold_start,
            "is_tap_hold": is_tap_hold,
            "is_masher": is_masher_start,
            "is_gemini": ibms in _GEMINI_IBMS,
            "is_ghost": ibms in _GHOST_IBMS,
            "is_directional": ibms in _DIRECTIONAL_IBMS,
        })

    playable.sort(key=lambda x: x["t"])
    gear_notes.sort(key=lambda x: x["t"])

    return playable, gear_notes, collectibles, visual_effect_count, masher_ranges


# ============================================================
# Layer 1: Trim, Clustering, Baseline
# ============================================================
def _compute_trim(playable: list[dict], gear_notes: list[dict]) -> tuple[float, float, float]:
    """Compute trimmed duration based on first/last interactive note."""
    interactive_times = [n["t"] for n in playable] + [n["t"] for n in gear_notes]
    # Include hold/masher end times
    for n in playable:
        if n["is_hold"] and n["length"] > 0:
            interactive_times.append(n["t"] + n["length"])
        if n["is_masher"] and n["length"] > 0:
            interactive_times.append(n["t"] + n["length"])

    if not interactive_times:
        return 0, 0, 0

    t_start = min(interactive_times)
    t_end = max(interactive_times)
    duration = t_end - t_start
    return t_start, t_end, duration


def _cluster_events(playable: list[dict]) -> list[dict]:
    """Cluster notes within 3ms into events."""
    if not playable:
        return []

    events = []
    cluster = [playable[0]]

    for n in playable[1:]:
        if n["t"] - cluster[-1]["t"] <= _CLUSTER_TOLERANCE:
            cluster.append(n)
        else:
            events.append(_make_event(cluster))
            cluster = [n]
    events.append(_make_event(cluster))

    return events


def _make_event(cluster: list[dict]) -> dict:
    lanes = set(n["p"] for n in cluster)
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
        "has_gemini": any(n["is_gemini"] for n in cluster),
        "has_ghost": any(n["is_ghost"] for n in cluster),
        "hold_start": any(n["is_hold"] for n in cluster),
        "hold_length": max((n["length"] for n in cluster if n["is_hold"]), default=0),
        "masher_start": any(n["is_masher"] for n in cluster),
        "masher_length": max((n["length"] for n in cluster if n["is_masher"]), default=0),
        "note_count": len(cluster),
        "notes": cluster,
        "pattern": None,  # filled in Layer 2
    }


def _compute_baseline(events: list[dict]) -> float:
    """Compute rhythm baseline interval (mode of event intervals)."""
    if len(events) < 5:
        return 0.5  # fallback

    intervals = []
    for i in range(1, len(events)):
        d = events[i]["t"] - events[i - 1]["t"]
        if d > 0:
            intervals.append(d)

    if len(intervals) < 5:
        return 0.5

    # Remove extreme short (< 5th percentile)
    p5 = np.percentile(intervals, 5)
    filtered = [iv for iv in intervals if iv >= p5]
    if not filtered:
        filtered = intervals

    # Bin into 10ms buckets, find mode
    bin_size = 0.01
    bins = Counter(round(iv / bin_size) for iv in filtered)
    mode_bin = bins.most_common(1)[0][0]
    baseline = mode_bin * bin_size

    return max(baseline, 0.02)  # minimum 20ms


def _classify_intervals(events: list[dict], baseline: float) -> list[str]:
    """Classify each inter-event interval as FAST/NORMAL/SLOW."""
    classes = []
    fast_thresh = baseline * _FAST_RATIO
    slow_thresh = baseline * _SLOW_RATIO

    for i in range(1, len(events)):
        d = events[i]["t"] - events[i - 1]["t"]
        if d <= fast_thresh:
            classes.append("FAST")
        elif d >= slow_thresh:
            classes.append("SLOW")
        else:
            classes.append("NORMAL")

    return classes


# ============================================================
# Layer 2: Pattern marking (priority-based)
# ============================================================
def _mark_patterns(events: list[dict], interval_classes: list[str]):
    """Mark each event with its pattern type. Priority-based, mutually exclusive."""
    n = len(events)
    if n == 0:
        return

    seq = [ev["type"] for ev in events]
    marked = [False] * n  # True if event is already claimed by a pattern

    # --- Priority 1: Dual spam (fast consecutive C) ---
    _mark_runs(events, marked, seq, interval_classes,
               match_fn=lambda i: seq[i] == "C",
               speed_req="FAST", min_len=2, pattern_name="DUAL_SPAM")

    # --- Priority 2: Spam (fast consecutive same-lane) ---
    for lane in ("A", "B"):
        _mark_runs(events, marked, seq, interval_classes,
                   match_fn=lambda i, l=lane: seq[i] == l,
                   speed_req="FAST", min_len=2, pattern_name="SPAM")

    # --- Priority 3: Seamless alternating (fast A↔B ≥4) ---
    _mark_alternating(events, marked, seq, interval_classes,
                      speed_req="FAST", min_len=4, pattern_name="SEAMLESS_ALT")

    # --- Priority 4: Normal alternating (normal A↔B ≥4) ---
    _mark_alternating(events, marked, seq, interval_classes,
                      speed_req="NORMAL", min_len=4, pattern_name="ALT")

    # --- Priority 5: Consecutive doubles (normal C ≥3) ---
    _mark_runs(events, marked, seq, interval_classes,
               match_fn=lambda i: seq[i] == "C",
               speed_req="NORMAL", min_len=3, pattern_name="CONSEC_DOUBLE")

    # --- Priority 5b: Pair doubles (normal C =2) ---
    _mark_runs(events, marked, seq, interval_classes,
               match_fn=lambda i: seq[i] == "C",
               speed_req="NORMAL", min_len=2, max_len=2, pattern_name="PAIR_DOUBLE")

    # --- Priority 6: Fish egg (≥4 mixed A/B, not already marked) ---
    _mark_fish_egg(events, marked, seq, interval_classes)


def _mark_runs(events, marked, seq, interval_classes,
               match_fn, speed_req, min_len, pattern_name, max_len=None):
    """Mark consecutive runs matching criteria."""
    n = len(events)
    i = 0
    while i < n:
        if marked[i] or not match_fn(i):
            i += 1
            continue

        # Start a run
        run_start = i
        run_end = i + 1

        while run_end < n:
            if marked[run_end] or not match_fn(run_end):
                break
            # Check interval speed
            iv_idx = run_end - 1
            if iv_idx < len(interval_classes) and interval_classes[iv_idx] != speed_req:
                if speed_req == "FAST" and interval_classes[iv_idx] == "NORMAL":
                    break  # strict: must be fast
                if speed_req == "NORMAL" and interval_classes[iv_idx] == "SLOW":
                    break
            run_end += 1

        run_len = run_end - run_start

        if max_len is not None and run_len != max_len:
            i = run_end
            continue

        if run_len >= min_len:
            # Determine sub-type for SPAM
            for j in range(run_start, run_end):
                if pattern_name == "SPAM":
                    if run_len == 2:
                        events[j]["pattern"] = "SPAM_2"
                    elif run_len == 3:
                        events[j]["pattern"] = "SPAM_3"
                    else:
                        events[j]["pattern"] = "SPAM_4PLUS"
                else:
                    events[j]["pattern"] = pattern_name
                marked[j] = True

        i = run_end


def _mark_alternating(events, marked, seq, interval_classes,
                      speed_req, min_len, pattern_name):
    """Mark alternating A↔B runs."""
    n = len(events)
    i = 0
    while i < n:
        if marked[i] or seq[i] == "C":
            i += 1
            continue

        run_start = i
        run_end = i + 1

        while run_end < n:
            if marked[run_end] or seq[run_end] == "C":
                break
            if seq[run_end] == seq[run_end - 1]:
                break
            iv_idx = run_end - 1
            if iv_idx < len(interval_classes):
                if speed_req == "FAST" and interval_classes[iv_idx] != "FAST":
                    break
                if speed_req == "NORMAL" and interval_classes[iv_idx] not in ("NORMAL", "FAST"):
                    break
            run_end += 1

        run_len = run_end - run_start
        if run_len >= min_len:
            for j in range(run_start, run_end):
                events[j]["pattern"] = pattern_name
                marked[j] = True

        i = run_end


def _mark_fish_egg(events, marked, seq, interval_classes):
    """Mark fish egg segments (≥4 mixed A/B, not already claimed)."""
    n = len(events)
    current = []

    def _flush(seg):
        if len(seg) < 4:
            return
        types = set(events[j]["type"] for j in seg)
        if len(types) < 2:
            return
        # Check not pure alternating
        s = "".join(events[j]["type"] for j in seg)
        if all(s[k] != s[k + 1] for k in range(len(s) - 1)):
            return
        # Check no long same-lane run ≥4
        run = 1
        for k in range(1, len(s)):
            if s[k] == s[k - 1]:
                run += 1
                if run >= 4:
                    return
            else:
                run = 1
        # Mark
        for j in seg:
            events[j]["pattern"] = "FISH_EGG"
            marked[j] = True

    for i in range(n):
        if marked[i] or events[i]["type"] == "C":
            _flush(current)
            current = []
            continue
        if events[i]["masher_start"] or events[i]["hold_length"] > 0:
            _flush(current)
            current = []
            continue
        if current:
            d = events[i]["t"] - events[current[-1]]["t"]
            if d < 0.35:
                current.append(i)
            else:
                _flush(current)
                current = [i]
        else:
            current = [i]

    _flush(current)


# ============================================================
# Layer 3: Sandwich detection
# ============================================================
def _detect_sandwiches(events: list[dict], baseline: float):
    """Detect sandwich patterns between C events.

    Prerequisite: the two C events must be close (total span < baseline × 6).
    Same-lane gaps are allowed — they form spam_sandwich.
    """
    results = {
        "regular": 0, "oblique": 0, "triangle": 0,
        "spam_sandwich": 0, "seamless": 0, "irregular": 0,
    }

    c_indices = [i for i, ev in enumerate(events) if ev["type"] == "C"]

    for di in range(1, len(c_indices)):
        prev_ci = c_indices[di - 1]
        curr_ci = c_indices[di]

        # Time distance prerequisite: C events must be close
        time_span = events[curr_ci]["t"] - events[prev_ci]["t"]
        if baseline > 0 and time_span > baseline * 6:
            continue

        gap_events = events[prev_ci + 1: curr_ci]
        gap_types = [e["type"] for e in gap_events if e["type"] in ("A", "B")]

        if not gap_types or len(gap_types) >= 5:
            continue

        # Compute gap intervals
        all_times = [events[prev_ci]["t"]] + [e["t"] for e in gap_events] + [events[curr_ci]["t"]]
        gap_intervals = [all_times[k + 1] - all_times[k] for k in range(len(all_times) - 1)]

        count = 2 + len(gap_types)

        # Classify sandwich type
        if len(gap_types) == 1:
            sw_type = "regular"
        elif len(gap_types) == 2:
            if gap_types[0] != gap_types[1]:
                sw_type = "oblique"  # cross-lane
            else:
                sw_type = "spam_sandwich"  # same-lane gap=2
        else:
            is_alt = all(gap_types[k] != gap_types[k + 1] for k in range(len(gap_types) - 1))
            is_same = len(set(gap_types)) == 1
            if is_alt:
                sw_type = "triangle"
            elif is_same:
                sw_type = "spam_sandwich"
            else:
                sw_type = "triangle"

        # Seamless check: gap intervals < baseline
        is_seamless = False
        if gap_intervals and all(iv > 0 for iv in gap_intervals):
            avg_gap = np.mean(gap_intervals)
            if avg_gap < baseline:
                is_seamless = True

        # Irregular check: gap intervals uneven
        is_irregular = False
        if len(gap_intervals) >= 2:
            gap_std = np.std(gap_intervals)
            gap_mean = np.mean(gap_intervals)
            if gap_mean > 0 and gap_std / gap_mean > 0.3:
                is_irregular = True

        # Apply mutual exclusion: seamless ∩ regular → seamless only
        if is_seamless and sw_type == "regular":
            results["seamless"] += count
        else:
            results[sw_type] += count
            if is_seamless:
                results["seamless"] += count

        if is_irregular:
            results["irregular"] += count

    return results


# ============================================================
# Layer 4: Hold/Masher interaction
# ============================================================
def _detect_hold_interactions(events: list[dict]) -> tuple[int, int]:
    """Detect lock_hand and inner_stuff patterns."""
    lock_hand = 0
    inner_stuff = 0
    active_occupations = []  # [(end_time, lane, type)]

    for ev in events:
        # Clean expired
        active_occupations = [(et, ln, tp) for et, ln, tp in active_occupations if et > ev["t"]]

        # Evaluate interactions
        if active_occupations:
            for _, occ_lane, occ_type in active_occupations:
                for lane in ev["lanes"]:
                    if occ_type == "HOLD":
                        if lane == occ_lane:
                            inner_stuff += 1
                        else:
                            lock_hand += 1
                    elif occ_type == "MASHER":
                        # Masher has no lane distinction → always lock_hand
                        lock_hand += 1

        # Add new occupations
        if ev["hold_start"] and ev["hold_length"] > 0:
            for lane in ev["lanes"]:
                active_occupations.append((ev["t"] + ev["hold_length"], lane, "HOLD"))
        if ev["masher_start"] and ev["masher_length"] > 0:
            for lane in ev["lanes"]:
                active_occupations.append((ev["t"] + ev["masher_length"], lane, "MASHER"))

    return lock_hand, inner_stuff


# ============================================================
# Layer 5: Independent patterns
# ============================================================
def _detect_tempo_irregular(events: list[dict]) -> int:
    """Detect sudden speedup sections."""
    ne = len(events)
    if ne < 5:
        return 0
    intervals = [events[i]["t"] - events[i - 1]["t"]
                 for i in range(1, ne) if events[i]["t"] > events[i - 1]["t"]]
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


def _detect_minefield(playable: list[dict], gear_notes: list[dict],
                      t_start: float, t_end: float) -> float:
    """Detect minefield: ground gear with high time coverage, no air activity."""
    duration = t_end - t_start
    if duration < 3:
        return 0

    window = 3.0
    step = 0.5
    grid_size = 0.05  # 50ms grid

    ground_gears = [g["t"] for g in gear_notes if g["p"] == 0]
    air_playable_times = [(n["t"], n["t"] + max(n["length"], 0))
                          for n in playable if n["p"] == 1]

    minefield_time = 0
    t = t_start
    while t + window <= t_end + 0.001:
        # Gear coverage in this window
        gears_in_window = [g for g in ground_gears if t <= g < t + window]
        if not gears_in_window:
            t += step
            continue

        # Check if air has any activity in this window
        air_active = any(s < t + window and e > t for s, e in air_playable_times)
        if air_active:
            t += step
            continue

        # Compute gear time coverage
        n_grids = int(window / grid_size)
        covered = set()
        for g in gears_in_window:
            grid_idx = int((g - t) / grid_size)
            covered.add(min(grid_idx, n_grids - 1))

        coverage = len(covered) / n_grids
        if coverage > 0.6:
            minefield_time += step

        t += step

    return minefield_time / duration if duration > 0 else 0


# ============================================================
# Layer 6: Windowed triple-fusion features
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


def _windowed_nps(times: list[float], duration: float, t_start: float, window: float) -> list[float]:
    if not times or duration <= window:
        return []
    results = []
    t = t_start
    t_end = t_start + duration
    while t + window <= t_end + 0.001:
        count = sum(1 for tt in times if t <= tt < t + window)
        results.append(count / window)
        t += 1.0
    return results


def _busy_rest(wnps: list[float], avg_nps: float, duration: float):
    if not wnps:
        return 0, 0, duration, 0
    threshold = max(3, avg_nps * 0.5)
    busy_segs = []
    rest_segs = []
    in_busy = False
    seg_start = 0
    for i, v in enumerate(wnps):
        if v > threshold:
            if not in_busy:
                if i > 0:
                    rest_segs.append(i - seg_start)
                seg_start = i
                in_busy = True
        else:
            if in_busy:
                busy_segs.append(i - seg_start)
                seg_start = i
                in_busy = False
    if in_busy:
        busy_segs.append(len(wnps) - seg_start)
    else:
        rest_segs.append(len(wnps) - seg_start)
    busy_ratio = sum(busy_segs) / len(wnps) if wnps else 0
    busy_max = max(busy_segs) if busy_segs else 0
    rest_min = min(rest_segs) if rest_segs else len(wnps)
    balance = (np.mean(busy_segs) / np.mean(rest_segs)) if busy_segs and rest_segs and np.mean(rest_segs) > 0 else 0
    return busy_ratio, busy_max, rest_min, balance


def _sustained_pressure(times, duration, t_start, avg_nps, masher_ranges):
    if not times or duration < 2:
        return 0
    threshold = max(4, avg_nps * 0.7)
    wnps = _windowed_nps(times, duration, t_start, 2.0)
    if not wnps:
        return 0
    best = 0
    current = 0
    for i, v in enumerate(wnps):
        if v >= threshold:
            current += 1
        else:
            t_pos = t_start + i * 1.0
            is_masher = any(s <= t_pos <= e for s, e in masher_ranges)
            if is_masher:
                current += 1
            else:
                best = max(best, current)
                current = 0
    return max(best, current)


def _compute_windowed_features(playable: list[dict], events: list[dict],
                                gear_notes: list[dict], baseline: float,
                                masher_ranges: list[tuple],
                                t_start: float, duration: float, bpm: float):
    """Compute windowed triple-fusion features.

    EVERY non-universal signal is fused: signal × NPS × (1 + entropy).
    Base signals (NPS, entropy) are also output raw for the model.
    """
    if not playable or duration <= 0:
        return {}

    times = [n["t"] for n in playable]
    beat_dur = 60.0 / bpm if bpm > 0 else 0.5
    ground_gears = [g["t"] for g in gear_notes if g["p"] == 0]

    results = {}

    for window in [1, 2, 5]:
        step = max(0.5, window / 4)

        # Raw base signals (output as-is)
        raw = {
            "nps": [], "lane_h": [], "trans_h": [], "phase_h": [],
        }
        # Raw pattern signals (unfused, let tree decide)
        raw_pattern_sigs = {
            "spam_r": [], "alt_r": [], "seamless_alt_r": [], "fish_egg_r": [],
            "dual_spam_r": [], "consec_dbl_r": [],
            "ghost_r": [], "gear_r": [], "lock_hand_r": [], "inner_stuff_r": [],
            "sandwich_r": [], "seamless_sw_r": [], "baseline_dev_r": [],
        }
        # Fused signals (signal × NPS × (1 + trans_entropy))
        fused_sigs = {
            # Pattern density
            "spam": [], "alt": [], "seamless_alt": [], "fish_egg": [],
            "dual_spam": [], "consec_dbl": [],
            # Ghost / gear / speed
            "ghost": [], "gear": [], "speed_mix": [], "density_spread": [],
            # Hold/masher interaction density (per window)
            "lock_hand": [], "inner_stuff": [],
            # Sandwich density (C pairs in window)
            "sandwich": [], "seamless_sw": [],
            # Baseline deviation
            "baseline_dev": [],
            # Minefield (ground gear coverage when air is empty)
            "minefield": [],
        }

        t = t_start
        while t + window <= t_start + duration + 0.001:
            # Window notes (excluding masher for density)
            wn = [n for n in playable if t <= n["t"] < t + window
                  and not n["is_masher"]]
            # Window events
            we = [e for e in events if t <= e["t"] < t + window]
            # Window gears
            wg = [g for g in gear_notes if t <= g["t"] < t + window]

            if len(wn) < 2:
                t += step
                continue

            nps_w = len(wn) / window

            # === Base signals ===
            wp = [n["p"] for n in wn]
            air_c = sum(1 for p in wp if p == 1)
            gnd_c = len(wp) - air_c
            lane_h = _shannon_entropy([air_c, gnd_c])

            trans_h = 0
            if len(we) >= 2:
                tc = Counter()
                for k in range(1, len(we)):
                    tc[(we[k - 1]["type"], we[k]["type"])] += 1
                trans_h = _shannon_entropy(list(tc.values()))

            phase_h = 0
            if beat_dur > 0:
                phases = [int(((n["t"] % beat_dur) / beat_dur * 8) % 8) for n in wn]
                phase_h = _shannon_entropy(list(Counter(phases).values())) / 3.0

            raw["nps"].append(nps_w)
            raw["lane_h"].append(lane_h)
            raw["trans_h"].append(trans_h)
            raw["phase_h"].append(phase_h)

            # Fusion multiplier
            fuse = nps_w * (1 + trans_h)

            # === Pattern density ===
            pc = Counter(e.get("pattern") for e in we if e.get("pattern"))
            tw = max(len(we), 1)
            spam_raw = (pc.get("SPAM_2", 0) + pc.get("SPAM_3", 0) + pc.get("SPAM_4PLUS", 0)) / tw
            alt_raw = pc.get("ALT", 0) / tw
            salt_raw = pc.get("SEAMLESS_ALT", 0) / tw
            fe_raw = pc.get("FISH_EGG", 0) / tw
            ds_raw = pc.get("DUAL_SPAM", 0) / tw
            cd_raw = (pc.get("CONSEC_DOUBLE", 0) + pc.get("PAIR_DOUBLE", 0)) / tw

            fused_sigs["spam"].append(spam_raw * fuse)
            fused_sigs["alt"].append(alt_raw * fuse)
            fused_sigs["seamless_alt"].append(salt_raw * fuse)
            fused_sigs["fish_egg"].append(fe_raw * fuse)
            fused_sigs["dual_spam"].append(ds_raw * fuse)
            fused_sigs["consec_dbl"].append(cd_raw * fuse)
            raw_pattern_sigs["spam_r"].append(spam_raw)
            raw_pattern_sigs["alt_r"].append(alt_raw)
            raw_pattern_sigs["seamless_alt_r"].append(salt_raw)
            raw_pattern_sigs["fish_egg_r"].append(fe_raw)
            raw_pattern_sigs["dual_spam_r"].append(ds_raw)
            raw_pattern_sigs["consec_dbl_r"].append(cd_raw)

            # === Ghost / Gear ===
            ghost_c = sum(1 for n in wn if n["is_ghost"])
            ghost_raw = ghost_c / max(len(wn), 1)
            gear_raw = len(wg) / window
            fused_sigs["ghost"].append(ghost_raw * fuse)
            fused_sigs["gear"].append(gear_raw * fuse)
            raw_pattern_sigs["ghost_r"].append(ghost_raw)
            raw_pattern_sigs["gear_r"].append(gear_raw)

            # === Speed mix ===
            w_speeds = set(n["speed"] for n in wn)
            fused_sigs["speed_mix"].append(len(w_speeds) / 3.0 * fuse)

            # === Density spread ===
            n_q = 4
            q_dur = window / n_q
            q_counts = [sum(1 for n in wn if t + j * q_dur <= n["t"] < t + (j + 1) * q_dur)
                        for j in range(n_q)]
            spread = float(np.std(q_counts)) / (float(np.mean(q_counts)) + 1e-6)
            fused_sigs["density_spread"].append(spread * fuse)

            # === Lock hand / inner stuff (windowed) ===
            active_occ = []
            lh_w = 0
            is_w = 0
            for ev in we:
                active_occ = [(et, ln, tp) for et, ln, tp in active_occ if et > ev["t"]]
                for _, ol, ot in active_occ:
                    for lane in ev["lanes"]:
                        if ot == "HOLD":
                            if lane == ol: is_w += 1
                            else: lh_w += 1
                        elif ot == "MASHER":
                            lh_w += 1
                if ev["hold_start"] and ev["hold_length"] > 0:
                    for lane in ev["lanes"]:
                        active_occ.append((ev["t"] + ev["hold_length"], lane, "HOLD"))
                if ev["masher_start"] and ev["masher_length"] > 0:
                    for lane in ev["lanes"]:
                        active_occ.append((ev["t"] + ev["masher_length"], lane, "MASHER"))
            lh_raw = lh_w / tw
            is_raw = is_w / tw
            fused_sigs["lock_hand"].append(lh_raw * fuse)
            fused_sigs["inner_stuff"].append(is_raw * fuse)
            raw_pattern_sigs["lock_hand_r"].append(lh_raw)
            raw_pattern_sigs["inner_stuff_r"].append(is_raw)

            # === Sandwich density (C-pairs in window) ===
            c_in_window = [e for e in we if e["type"] == "C"]
            sw_count = 0
            seamless_sw_count = 0
            for di in range(1, len(c_in_window)):
                prev_t = c_in_window[di - 1]["t"]
                curr_t = c_in_window[di]["t"]
                gap = [e for e in we if prev_t < e["t"] < curr_t and e["type"] in ("A", "B")]
                if 1 <= len(gap) <= 4:
                    sw_count += 1
                    # Check seamless
                    all_t = [prev_t] + [e["t"] for e in gap] + [curr_t]
                    ivs = [all_t[k + 1] - all_t[k] for k in range(len(all_t) - 1)]
                    if ivs and np.mean(ivs) < baseline:
                        seamless_sw_count += 1
            sw_raw = sw_count / tw
            ssw_raw = seamless_sw_count / tw
            fused_sigs["sandwich"].append(sw_raw * fuse)
            fused_sigs["seamless_sw"].append(ssw_raw * fuse)
            raw_pattern_sigs["sandwich_r"].append(sw_raw)
            raw_pattern_sigs["seamless_sw_r"].append(ssw_raw)

            # === Baseline deviation ===
            if len(we) >= 2:
                w_intervals = [we[k]["t"] - we[k - 1]["t"] for k in range(1, len(we))
                               if we[k]["t"] > we[k - 1]["t"]]
                if w_intervals:
                    dev = sum(max(0, baseline - iv) for iv in w_intervals) / len(w_intervals) / baseline
                    fused_sigs["baseline_dev"].append(dev * fuse)
                    raw_pattern_sigs["baseline_dev_r"].append(dev)
                else:
                    fused_sigs["baseline_dev"].append(0)
                    raw_pattern_sigs["baseline_dev_r"].append(0)
            else:
                fused_sigs["baseline_dev"].append(0)
                raw_pattern_sigs["baseline_dev_r"].append(0)

            # === Minefield (ground gear coverage, no air activity) ===
            gears_w = [g for g in ground_gears if t <= g < t + window]
            air_active_w = any(n["p"] == 1 for n in wn)
            if gears_w and not air_active_w:
                n_grids = max(int(window / 0.05), 1)
                covered = set(min(int((g - t) / 0.05), n_grids - 1) for g in gears_w)
                cov = len(covered) / n_grids
                fused_sigs["minefield"].append(cov * fuse)
            else:
                fused_sigs["minefield"].append(0)

            t += step

        # === Output percentiles ===
        wname = f"{window}s"
        # Raw base signals
        for sig_name, vals in raw.items():
            if not vals: continue
            for pct in [75, 90, 95]:
                results[f"{sig_name}_{wname}_p{pct}"] = float(np.percentile(vals, pct))

        # Fused signals (signal × NPS × (1+entropy))
        for sig_name, vals in fused_sigs.items():
            if not vals: continue
            for pct in [75, 90, 95]:
                results[f"{sig_name}_f_{wname}_p{pct}"] = float(np.percentile(vals, pct))

        # Also output RAW (unfused) percentiles for pattern signals
        # Let tree model decide whether to use raw or fused
        for sig_name, vals in raw_pattern_sigs.items():
            if not vals: continue
            for pct in [75, 90, 95]:
                results[f"{sig_name}_r_{wname}_p{pct}"] = float(np.percentile(vals, pct))

    # Add 10s window NPS only (longer window for sustained difficulty)
    non_masher_times = [n["t"] for n in playable if not n["is_masher"]]
    wnps_10 = _windowed_nps(non_masher_times, duration, t_start, 10)
    if wnps_10:
        for pct in [75, 90, 95]:
            results[f"nps_10s_p{pct}"] = float(np.percentile(wnps_10, pct))

    return results


# ============================================================
# Layer 7: Feature assembly
# ============================================================
def extract_features(notes: list[dict], bpm: float) -> dict | None:
    """Extract all features from a list of notes."""
    if not notes or bpm <= 0:
        return None

    # --- Layer 0: Classify ---
    playable, gear_notes, collectibles, visual_effect_count, masher_ranges = \
        _classify_notes(notes, bpm)

    total = len(playable)
    if total < 10:
        return None

    # --- Layer 1: Trim, cluster, baseline ---
    t_start, t_end, duration = _compute_trim(playable, gear_notes)
    if duration <= 0:
        return None

    events = _cluster_events(playable)
    ne = len(events)
    if ne < 5:
        return None

    baseline = _compute_baseline(events)
    interval_classes = _classify_intervals(events, baseline)

    # --- Layer 2: Pattern marking ---
    _mark_patterns(events, interval_classes)

    # --- Layer 3: Sandwiches ---
    sandwiches = _detect_sandwiches(events, baseline)

    # --- Layer 4: Hold/Masher interaction ---
    lock_hand, inner_stuff = _detect_hold_interactions(events)

    # --- Layer 5: Independent patterns ---
    tempo_irreg = _detect_tempo_irregular(events)
    multi_press = sum(1 for ev in events if ev["note_count"] > 2)
    minefield = _detect_minefield(playable, gear_notes, t_start, t_end)

    # --- Layer 6: Windowed features ---
    windowed = _compute_windowed_features(
        playable, events, gear_notes, baseline, masher_ranges,
        t_start, duration, bpm)

    # --- Basic stats ---
    times = [n["t"] for n in playable]
    intervals = [times[i] - times[i - 1] for i in range(1, len(times)) if times[i] > times[i - 1]]
    pathways = [n["p"] for n in playable]

    nps = total / duration
    air_ratio = sum(1 for p in pathways if p == 1) / total
    lane_switches = sum(1 for i in range(1, len(pathways)) if pathways[i] != pathways[i - 1])

    # --- Structural features (proven in v1, chart-shape descriptors) ---
    # Burst (excluding masher)
    non_masher_times = [n["t"] for n in playable if not n["is_masher"]]
    max_burst_1s = _max_burst(non_masher_times, 1.0)
    max_burst_05s = _max_burst(non_masher_times, 0.5)

    # Busy/rest analysis
    window_nps_2s = _windowed_nps(non_masher_times, duration, t_start, 2)
    busy_ratio, busy_max, rest_min, busy_rest_balance = _busy_rest(window_nps_2s, nps, duration)

    # Difficulty backload
    mid = len(times) // 2
    if mid > 0 and (len(times) - mid) > 0:
        first_half_dur = times[mid] - times[0]
        second_half_dur = times[-1] - times[mid]
        nps_first = mid / first_half_dur if first_half_dur > 0 else 0
        nps_second = (len(times) - mid) / second_half_dur if second_half_dur > 0 else 0
        difficulty_backload = nps_second / nps_first if nps_first > 0 else 1.0
    else:
        difficulty_backload = 1.0

    # Sustained pressure
    sustained = _sustained_pressure(non_masher_times, duration, t_start, nps, masher_ranges)

    # Rhythm regularity
    if intervals:
        median_iv = float(np.median(intervals))
        rhythm_regularity = sum(1 for iv in intervals if median_iv > 0 and abs(iv - median_iv) / median_iv <= 0.10) / len(intervals) if median_iv > 0 else 0
    else:
        rhythm_regularity = 0

    # Beat division analysis
    beat_dur = 60.0 / bpm if bpm > 0 else 0.5
    if intervals and beat_dur > 0:
        beats_per_iv = [iv / beat_dur for iv in intervals]
        fast_16 = sum(1 for b in beats_per_iv if b < 0.29) / len(intervals)
        fast_24 = sum(1 for b in beats_per_iv if b < 0.21) / len(intervals)
    else:
        fast_16 = fast_24 = 0

    hold_count = sum(1 for n in playable if n["is_hold"])
    masher_count = sum(1 for n in playable if n["is_masher"])
    masher_total_time = sum(end - start for start, end in masher_ranges)
    ghost_count = sum(1 for n in playable if n["is_ghost"])
    gemini_count = sum(1 for n in playable if n["is_gemini"])
    direction_count = sum(1 for n in playable if n["is_directional"])

    gear_count = len(gear_notes)
    speeds = [n["speed"] for n in playable if not n["is_hold"] and not n["is_masher"]]
    speed_changes = sum(1 for i in range(1, len(speeds))
                        if speeds[i] != speeds[i - 1] and speeds[i] > 0 and speeds[i - 1] > 0)

    # Pattern counts
    pattern_counts = Counter(ev["pattern"] for ev in events if ev["pattern"])

    # --- Assemble ---
    base = {
        # Universal
        "bpm": bpm,
        "total_notes": total,
        "duration": round(duration, 3),
        "baseline_interval": round(baseline, 4),
        "nps": round(nps, 4),
        "avg_interval": round(np.mean(intervals), 6) if intervals else 1.0,
        "min_interval": round(min(intervals), 6) if intervals else 1.0,
        "interval_variance": round(np.var(intervals), 6) if intervals else 0,
        "interval_p10": round(np.percentile(intervals, 10), 6) if intervals else 1.0,

        # Ratios
        "air_ratio": round(air_ratio, 4),
        "lane_switch_ratio": round(lane_switches / max(total - 1, 1), 4),
        "hold_ratio": round(hold_count / total, 4),
        "masher_ratio": round(masher_count / total, 4),
        "masher_time_ratio": round(masher_total_time / duration, 4),
        "ghost_ratio": round(ghost_count / total, 4),
        "gemini_ratio": round(gemini_count / total, 4),
        "gear_ratio": round(gear_count / (total + gear_count), 4) if (total + gear_count) > 0 else 0,
        "direction_ratio": round(direction_count / total, 4),
        "speed_change_ratio": round(speed_changes / max(len(speeds) - 1, 1), 4),
        "visual_density": round(visual_effect_count / duration, 4),
        "collectible_ratio": round(len(collectibles) / (total + len(collectibles)), 4) if (total + len(collectibles)) > 0 else 0,

        # Pattern ratios (count of events with pattern / total events)
        "spam_2_ratio": round(pattern_counts.get("SPAM_2", 0) / max(ne, 1), 4),
        "spam_3_ratio": round(pattern_counts.get("SPAM_3", 0) / max(ne, 1), 4),
        "spam_4plus_ratio": round(pattern_counts.get("SPAM_4PLUS", 0) / max(ne, 1), 4),
        "alt_ratio": round(pattern_counts.get("ALT", 0) / max(ne, 1), 4),
        "seamless_alt_ratio": round(pattern_counts.get("SEAMLESS_ALT", 0) / max(ne, 1), 4),
        "dual_spam_ratio": round(pattern_counts.get("DUAL_SPAM", 0) / max(ne, 1), 4),
        "consec_double_ratio": round(pattern_counts.get("CONSEC_DOUBLE", 0) / max(ne, 1), 4),
        "pair_double_ratio": round(pattern_counts.get("PAIR_DOUBLE", 0) / max(ne, 1), 4),
        "fish_egg_ratio": round(pattern_counts.get("FISH_EGG", 0) / max(ne, 1), 4),

        # Sandwich ratios
        "sandwich_regular_ratio": round(sandwiches["regular"] / max(total, 1), 4),
        "sandwich_oblique_ratio": round(sandwiches["oblique"] / max(total, 1), 4),
        "sandwich_triangle_ratio": round(sandwiches["triangle"] / max(total, 1), 4),
        "sandwich_spam_ratio": round(sandwiches["spam_sandwich"] / max(total, 1), 4),
        "sandwich_seamless_ratio": round(sandwiches["seamless"] / max(total, 1), 4),
        "sandwich_irregular_ratio": round(sandwiches["irregular"] / max(total, 1), 4),

        # Interaction ratios
        "lock_hand_ratio": round(lock_hand / max(total, 1), 4),
        "inner_stuff_ratio": round(inner_stuff / max(total, 1), 4),

        # Independent patterns
        "tempo_irregular_ratio": round(tempo_irreg / max(ne - 1, 1), 4),
        "multi_press_ratio": round(multi_press / max(ne, 1), 4),
        "minefield_ratio": round(minefield, 4),

        # Structural (proven in v1)
        "max_burst_1s": max_burst_1s,
        "max_burst_05s": max_burst_05s,
        "busy_ratio": round(busy_ratio, 4),
        "busy_max_duration": round(busy_max, 2),
        "rest_min_duration": round(rest_min, 2),
        "busy_rest_balance": round(busy_rest_balance, 4),
        "difficulty_backload": round(difficulty_backload, 4),
        "sustained_pressure": round(sustained, 2),
        "rhythm_regularity": round(rhythm_regularity, 4),
        "fast_16_ratio": round(fast_16, 4),
        "fast_24_ratio": round(fast_24, 4),
    }

    # Windowed triple-fusion features
    for k, v in windowed.items():
        base[k] = round(v, 4)

    return base
