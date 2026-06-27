"""Parse Muse Dash CustomPlay exported score files into note dicts for extract_features().

v2: Full audit-verified mapping (2026-03-22)
- 66 note types classified, every one manually verified via gameplay context
- punch_ra → masher(0G), NOT boss melee
- boss_ra → SKIP (boss appear event), NOT masher
- boss_ra_atk_1 → SKIP (boss attack animation), NOT boss melee
- boss_ra_punch → boss masher(16)
- special_pigeon → tap(01)
- args=hide notes → SKIP (invisible decorative markers)
- boss_ra_far_atk_2_boss_action → SKIP
- MDCP note times are seconds, NOT beats
- gear_air does not exist in CP (only gear_road + boss_ra_gear_road/air)
"""

import json
import os
import re

# ============================================================
# PLAYABLE note type → (ibms_id, lane) mapping
# lane: 0=ground, 1=air, -1=both lanes (gemini/masher)
#
# For small/mid notes, ibms depends on direction:
#   normal → base ibms (01/04/07)
#   up     → base ibms + 1 (02/05/08) — directional variant
#   down   → base ibms + 2 (03/06/09) — directional variant
# This is handled in _resolve_ibms() below.
# ============================================================
_MDCP_TO_IBMS = {
    # --- Standard tap (base ibms, direction resolved at runtime) ---
    "small_1_road": ("01", 0),
    "small_1_air": ("01", 1),
    "small_2_road": ("04", 0),
    "small_2_air": ("04", 1),
    "mid_1_road": ("04", 0),
    "mid_1_air": ("04", 1),
    "mid_2_road": ("07", 0),
    "mid_2_air": ("07", 1),
    "large_1_road": ("0A", 0),
    "large_1_air": ("0A", 1),
    "large_2_road": ("0B", 0),
    "large_2_air": ("0B", 1),
    # --- Directional tap (always directional regardless of direction field) ---
    "hammer_road": ("0D", 0),
    "hammer_air": ("0D", 1),
    "assault_road": ("0C", 0),
    "assault_air": ("0C", 1),
    # --- Gemini (both lanes) ---
    "double_ra": ("0E", -1),
    # --- Ghost (hidden, harder) ---
    "ghost_road": ("21", 0),
    "ghost_air": ("21", 1),
    # --- Hold (has end_time) ---
    "long_road": ("0F", 0),
    "long_air": ("0F", 1),
    "long_short_road": ("0F", 0),  # short hold, end_time=-1, treated as tap-hold
    "long_short_air": ("0F", 1),
    # --- Masher (has end_time, player must mash) ---
    "punch_ra": ("0G", -1),       # v2: was boss melee(11), actually masher
    "boss_ra_punch": ("16", -1),   # v2: boss masher, has end_time
    # --- Gear (dodge) ---
    "gear_road": ("0H", 0),        # NOTE: gear_air does not exist in CP
    # --- Boss gear (dodge, both lanes) ---
    "boss_ra_gear_road": ("18", 0),
    "boss_ra_gear_air": ("18", 1),
    # --- Boss projectile tap (player must hit) ---
    "boss_ra_far_atk_1_road": ("13", 0),
    "boss_ra_far_atk_1_air": ("13", 1),
    "boss_ra_far_atk_2_road": ("14", 0),
    "boss_ra_far_atk_2_air": ("14", 1),
    "boss_ra_far_atk_3_road": ("15", 0),
    "boss_ra_far_atk_3_air": ("15", 1),
    # --- Collectible (touch to collect, no timing needed) ---
    "special_note_road": ("23", 0),  # Note（狭义）= collectible, not tap
    "special_note_air": ("23", 1),
    "special_pigeon_road": ("01", 0),  # v2: was unmapped
    "special_pigeon_air": ("01", 1),   # v2: was unmapped
    # --- Heart (ignore) ---
    "special_hp_road": ("22", 0),
    "special_hp_air": ("22", 1),
}

# ============================================================
# SKIP prefixes: visual effects, boss animations, boss events
# ============================================================
_SKIP_PREFIXES = (
    # VFX
    "vfx_",
    # Editor/effect
    "effect_",
    # Boss events (non-playable)
    "boss_ra_out",          # boss disappear
    "boss_ra_punch_out",    # boss punch end (has end_time but is event, not note)
    "boss_ra_atk_1_wait",   # boss waiting
    "boss_ra_atk_1",        # v2: boss attack animation, NOT playable
    # Boss animations
    "boss_ra_far_atk_1_action",
    "boss_ra_far_atk_2_action",
    "boss_ra_far_atk_1_to_2",
    "boss_ra_far_atk_2_to_1",
    "boss_ra_far_atk_2_boss_action",  # v2: 1 occurrence, boss animation
)

# Exact-match skip types (not prefix-based, to avoid colliding with playable types)
_SKIP_EXACT = {
    "boss_ra",       # v2: boss appear event (3357 occurrences), NOT masher
}

# Direction-dependent ibms remapping for small/mid notes
# Official has separate ibms for directional variants:
#   01(small normal) → 02(small up) / 03(small down)
#   04(mid1 normal)  → 05(mid1 up)  / 06(mid1 down)
#   07(mid2 normal)  → 08(mid2 up)  / 09(mid2 down)
_DIRECTIONAL_IBMS_MAP = {
    ("01", "up"): "02", ("01", "down"): "03",
    ("04", "up"): "05", ("04", "down"): "06",
    ("07", "up"): "08", ("07", "down"): "09",
}


def _resolve_ibms(base_ibms: str, direction: str) -> str:
    """Resolve directional ibms variant for small/mid notes."""
    return _DIRECTIONAL_IBMS_MAP.get((base_ibms, direction), base_ibms)


def parse_mdcp_score(text: str) -> tuple[list[dict], float]:
    """Parse MDCP score text into notes compatible with extract_features().

    Returns (notes, bpm) where notes is a list of dicts with configData.
    """
    # Parse mapinfo header (cross-line safe)
    mapinfo_match = re.search(r"mapinfo\((.+?)\);", text, re.DOTALL)
    if not mapinfo_match:
        return [], 0

    raw = mapinfo_match.group(1).replace("\r", "").replace("\n", "")
    mi_parts = raw.split(",")
    if len(mi_parts) < 7:
        return [], 0

    # BPM is at position -6 (from the end) for 12-field format, or position 6
    if len(mi_parts) >= 12:
        bpm = float(mi_parts[-6])
    else:
        bpm = float(mi_parts[6])

    if bpm <= 0:
        return [], 0

    # MDCP note times are already in seconds (NOT beats)

    notes = []
    for m in re.finditer(r"note\(([^)]+)\)", text):
        parts = [p.strip() for p in m.group(1).split(",")]
        if len(parts) < 6:
            continue

        note_type = parts[0]
        try:
            time_sec = float(parts[1])
        except ValueError:
            continue
        direction = parts[2]
        try:
            end_time = float(parts[3]) if parts[3] != "-1" else -1
        except ValueError:
            end_time = -1
        args = parts[4]
        try:
            speed = int(parts[5])
        except ValueError:
            speed = 1

        # Skip args=hide (invisible decorative markers, verified via gameplay)
        if args == "hide":
            continue

        # VFX/boss events → pass through as visual effects for visual_density
        is_vfx = (any(note_type.startswith(pfx) for pfx in _SKIP_PREFIXES)
                   or note_type in _SKIP_EXACT)
        if is_vfx:
            # Use ibms "VX" (not in any classification set) so features.py
            # counts it as visual_effect_count
            notes.append({
                "configData": {
                    "time": time_sec,
                    "pathway": 0,
                    "note_uid": "CPVX00",
                    "length": 0,
                    "blood": False,
                    "ibms": "VX",
                },
                "isLongPressing": False,
                "isLongPressEnd": False,
                "isDouble": False,
            })
            continue

        # Look up playable mapping
        mapping = _MDCP_TO_IBMS.get(note_type)
        if mapping is None:
            continue

        base_ibms, lane = mapping
        ibms = _resolve_ibms(base_ibms, direction)
        length = (end_time - time_sec) if end_time > 0 else 0

        if lane == -1:
            # Both lanes (gemini, masher, boss masher)
            for pathway in [0, 1]:
                fake_uid = f"01{ibms}{pathway}{speed + 1}"
                notes.append({
                    "configData": {
                        "time": time_sec,
                        "pathway": pathway,
                        "note_uid": fake_uid,
                        "length": length,
                        "blood": False,
                        "speed": speed + 1,
                        "ibms": ibms,
                    },
                    "isLongPressing": False,
                    "isLongPressEnd": False,
                    "isDouble": False,
                })
        else:
            fake_uid = f"01{ibms}{lane}{speed + 1}"
            notes.append({
                "configData": {
                    "time": time_sec,
                    "pathway": lane,
                    "note_uid": fake_uid,
                    "length": length,
                    "blood": False,
                    "speed": speed + 1,
                    "ibms": ibms,
                },
                "isLongPressing": False,
                "isLongPressEnd": False,
                "isDouble": False,
            })

    notes.sort(key=lambda n: n["configData"]["time"])
    return notes, bpm
