"""God features: compressed per-window difficulty dimension scores.

Core principle: NO raw NPS, NO raw entropy, NO raw pattern signals.
The model gets ONLY fused difficulty scores — compressed scalars that
each capture a different dimension of difficulty within time windows.

God features per window:
  1. speed_pressure:  How fast × how diverse the speed
  2. complexity:      Pattern density × rhythm unpredictability
  3. reading_load:    Entropy × ghost/visual interference × baseline deviation
  4. physical_demand: Lock-hand + inner-stuff + sandwich density × NPS
  5. total_intensity: The grand unified difficulty score

Each god feature = one scalar per window step → take percentiles.
Model has NO escape route — must learn from these compressed signals.
"""

import json
import math
from collections import Counter
from pathlib import Path

import numpy as np

OUTPUT_DIR = Path("data/mappings")

# Import all classification constants and helpers from v2
from features_pattern import (
    _ACTIVE_IBMS, _COLLECTIBLE_IBMS, _GEAR_IBMS, _GHOST_IBMS,
    _DIRECTIONAL_IBMS, _GEMINI_IBMS, _MASHER_IBMS, _HOLD_IBMS, _HEART_IBMS,
    _TAP_HOLD_THRESHOLD, _CLUSTER_TOLERANCE, _FAST_RATIO, _SLOW_RATIO,
    _get_speed_map, _get_ibms_map,
    _classify_notes, _compute_trim, _cluster_events, _make_event,
    _compute_baseline, _classify_intervals,
    _mark_patterns, _detect_sandwiches, _detect_hold_interactions,
    _detect_tempo_irregular, _detect_minefield,
    _max_burst, _windowed_nps, _busy_rest, _sustained_pressure,
    _shannon_entropy,
)


def _compute_god_features(playable, events, gear_notes, baseline,
                           masher_ranges, t_start, duration, bpm):
    """Compute god features: compressed difficulty scores per window.

    No raw signals escape. Only fused difficulty dimensions.
    """
    if not playable or duration <= 0:
        return {}

    beat_dur = 60.0 / bpm if bpm > 0 else 0.5
    ground_gears = [g["t"] for g in gear_notes if g["p"] == 0]
    results = {}

    for window in [1, 2, 5]:
        step = max(0.5, window / 4)

        god = {
            "speed_pressure": [],   # NPS × speed_diversity × (1 + baseline_dev)
            "complexity": [],       # pattern_density × phase_entropy × NPS
            "reading_load": [],     # (ghost + gear + visual_interference) × trans_entropy × NPS
            "physical_demand": [],  # (lock_hand + inner_stuff + sandwich) × NPS × lane_entropy
            "total_intensity": [],  # grand unified: all dimensions compressed
        }

        t = t_start
        while t + window <= t_start + duration + 0.001:
            wn = [n for n in playable if t <= n["t"] < t + window and not n["is_masher"]]
            we = [e for e in events if t <= e["t"] < t + window]
            wg = [g for g in gear_notes if t <= g["t"] < t + window]

            if len(wn) < 2:
                t += step
                continue

            nps_w = len(wn) / window
            tw = max(len(we), 1)

            # --- Entropies ---
            wp = [n["p"] for n in wn]
            air_c = sum(1 for p in wp if p == 1)
            gnd_c = len(wp) - air_c
            lane_h = _shannon_entropy([air_c, gnd_c])

            trans_h = 0
            if len(we) >= 2:
                tc = Counter()
                for k in range(1, len(we)):
                    tc[(we[k-1]["type"], we[k]["type"])] += 1
                trans_h = _shannon_entropy(list(tc.values()))

            phase_h = 0
            if beat_dur > 0:
                phases = [int(((n["t"] % beat_dur) / beat_dur * 8) % 8) for n in wn]
                phase_h = _shannon_entropy(list(Counter(phases).values())) / 3.0

            # --- Pattern density ---
            pc = Counter(e.get("pattern") for e in we if e.get("pattern"))
            pattern_dns = sum(pc.values()) / tw

            # --- Speed diversity ---
            w_speeds = set(n["speed"] for n in wn)
            speed_div = len(w_speeds) / 3.0

            # --- Baseline deviation ---
            baseline_dev = 0
            if len(we) >= 2 and baseline > 0:
                w_ivs = [we[k]["t"] - we[k-1]["t"] for k in range(1, len(we)) if we[k]["t"] > we[k-1]["t"]]
                if w_ivs:
                    baseline_dev = sum(max(0, baseline - iv) for iv in w_ivs) / len(w_ivs) / baseline

            # --- Ghost/gear density ---
            ghost_dns = sum(1 for n in wn if n["is_ghost"]) / max(len(wn), 1)
            gear_dns = len(wg) / window

            # --- Lock hand / inner stuff (windowed) ---
            active_occ = []
            lh_w = is_w = 0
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
            interaction_dns = (lh_w + is_w) / tw

            # --- Sandwich density ---
            c_in = [e for e in we if e["type"] == "C"]
            sw_dns = 0
            for di in range(1, len(c_in)):
                gap = [e for e in we if c_in[di-1]["t"] < e["t"] < c_in[di]["t"] and e["type"] in ("A","B")]
                if 1 <= len(gap) <= 4:
                    sw_dns += 1
            sw_dns /= tw

            # === GOD FEATURES ===

            # 1. Speed pressure: how fast × how varied × how much above baseline
            speed_pressure = nps_w * (1 + speed_div) * (1 + baseline_dev)

            # 2. Complexity: patterns × rhythm unpredictability × density
            complexity = pattern_dns * (1 + phase_h) * nps_w

            # 3. Reading load: things that make it hard to READ the chart
            reading_load = (ghost_dns + gear_dns * 0.5 + trans_h * 0.3) * nps_w

            # 4. Physical demand: things that strain your hands
            physical_demand = (interaction_dns + sw_dns) * nps_w * (1 + lane_h)

            # 5. Total intensity: the grand unified score
            # Use log-space to prevent any single dimension from dominating
            total = (
                math.log1p(speed_pressure) +
                math.log1p(complexity) +
                math.log1p(reading_load) +
                math.log1p(physical_demand)
            )
            total_intensity = math.exp(total / 4)  # geometric mean in log space

            god["speed_pressure"].append(speed_pressure)
            god["complexity"].append(complexity)
            god["reading_load"].append(reading_load)
            god["physical_demand"].append(physical_demand)
            god["total_intensity"].append(total_intensity)

            t += step

        wname = f"{window}s"
        for gname, vals in god.items():
            if not vals:
                continue
            for pct in [50, 75, 90, 95, 99]:
                results[f"{gname}_{wname}_p{pct}"] = float(np.percentile(vals, pct))
            results[f"{gname}_{wname}_max"] = float(max(vals))
            results[f"{gname}_{wname}_std"] = float(np.std(vals))

    return results


def extract_features(notes: list[dict], bpm: float) -> dict | None:
    """Extract features using god-feature approach."""
    if not notes or bpm <= 0:
        return None

    playable, gear_notes, collectibles, visual_effect_count, masher_ranges = \
        _classify_notes(notes, bpm)

    total = len(playable)
    if total < 10:
        return None

    t_start, t_end, duration = _compute_trim(playable, gear_notes)
    if duration <= 0:
        return None

    events = _cluster_events(playable)
    ne = len(events)
    if ne < 5:
        return None

    baseline = _compute_baseline(events)
    interval_classes = _classify_intervals(events, baseline)
    _mark_patterns(events, interval_classes)

    sandwiches = _detect_sandwiches(events, baseline)
    lock_hand, inner_stuff = _detect_hold_interactions(events)
    tempo_irreg = _detect_tempo_irregular(events)
    multi_press = sum(1 for ev in events if ev["note_count"] > 2)
    minefield = _detect_minefield(playable, gear_notes, t_start, t_end)

    # Structural features
    times = [n["t"] for n in playable]
    intervals = [times[i] - times[i-1] for i in range(1, len(times)) if times[i] > times[i-1]]
    pathways = [n["p"] for n in playable]
    nps = total / duration

    non_masher_times = [n["t"] for n in playable if not n["is_masher"]]
    max_burst_1s = _max_burst(non_masher_times, 1.0)
    max_burst_05s = _max_burst(non_masher_times, 0.5)
    wnps_2s = _windowed_nps(non_masher_times, duration, t_start, 2)
    busy_ratio, busy_max, rest_min, busy_rest_balance = _busy_rest(wnps_2s, nps, duration)

    mid = len(times) // 2
    if mid > 0 and (len(times) - mid) > 0:
        fh = times[mid] - times[0]
        sh = times[-1] - times[mid]
        difficulty_backload = (((len(times)-mid)/sh) / (mid/fh)) if fh > 0 and sh > 0 and mid/fh > 0 else 1.0
    else:
        difficulty_backload = 1.0

    sustained = _sustained_pressure(non_masher_times, duration, t_start, nps, masher_ranges)

    beat_dur = 60.0 / bpm if bpm > 0 else 0.5
    if intervals and beat_dur > 0:
        beats_per_iv = [iv / beat_dur for iv in intervals]
        fast_16 = sum(1 for b in beats_per_iv if b < 0.29) / len(intervals)
        fast_24 = sum(1 for b in beats_per_iv if b < 0.21) / len(intervals)
    else:
        fast_16 = fast_24 = 0

    if intervals:
        median_iv = float(np.median(intervals))
        rhythm_reg = sum(1 for iv in intervals if median_iv > 0 and abs(iv-median_iv)/median_iv <= 0.10) / len(intervals) if median_iv > 0 else 0
    else:
        rhythm_reg = 0

    # Pattern counts for global ratios (supplementary, not primary)
    pattern_counts = Counter(ev["pattern"] for ev in events if ev["pattern"])

    # God features
    god = _compute_god_features(
        playable, events, gear_notes, baseline, masher_ranges,
        t_start, duration, bpm)

    # === Assembly ===
    base = {
        # Universal (minimal set)
        "bpm": bpm,
        "total_notes": total,
        "duration": round(duration, 3),
        "baseline_interval": round(baseline, 4),

        # Structural (proven chart-shape descriptors)
        "max_burst_1s": max_burst_1s,
        "max_burst_05s": max_burst_05s,
        "busy_ratio": round(busy_ratio, 4),
        "busy_max_duration": round(busy_max, 2),
        "rest_min_duration": round(rest_min, 2),
        "difficulty_backload": round(difficulty_backload, 4),
        "sustained_pressure": round(sustained, 2),
        "rhythm_regularity": round(rhythm_reg, 4),
        "fast_16_ratio": round(fast_16, 4),
        "fast_24_ratio": round(fast_24, 4),
        "minefield_ratio": round(minefield, 4),

        # Global ratios (supplementary context, not the main signal)
        "hold_ratio": round(sum(1 for n in playable if n["is_hold"]) / total, 4),
        "masher_time_ratio": round(sum(e-s for s,e in masher_ranges) / duration, 4),
        "gear_ratio": round(len(gear_notes) / (total + len(gear_notes)), 4) if (total + len(gear_notes)) > 0 else 0,
        "collectible_ratio": round(len(collectibles) / (total + len(collectibles)), 4) if (total + len(collectibles)) > 0 else 0,
        "visual_density": round(visual_effect_count / duration, 4),
        "tempo_irregular_ratio": round(tempo_irreg / max(ne-1, 1), 4),
    }

    # God features (THE primary signals)
    for k, v in god.items():
        base[k] = round(v, 4)

    return base
