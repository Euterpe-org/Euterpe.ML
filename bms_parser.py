"""Parse BMS files from .mdm archives and extract the same features as official charts."""

import json
import os
import re
import zipfile
from collections import defaultdict

import numpy as np

from features import extract_features, _PLAYABLE_IBMS, _GEAR_IBMS, _HEART_IBMS


# BMS WAV code → ibms_id mapping (from Bms.cs)
_BMS_TO_IBMS = {
    "01": "01", "02": "02", "03": "03", "04": "04", "05": "05", "06": "06",
    "07": "07", "08": "08", "09": "09", "0A": "0A", "0B": "0B",
    "0C": "0C", "0D": "0D", "0E": "0E", "0F": "0F", "0G": "0G", "0H": "0H",
    "0I": "0I", "0J": "0J",
    "10": "10",  # Music trigger
    "11": "11", "12": "12", "13": "13", "14": "14", "15": "15",
    "16": "16", "17": "17", "18": "18",
    "1A": "1A", "1B": "1B", "1C": "1C", "1D": "1D", "1E": "1E", "1F": "1F",
    "1G": "1G", "1H": "1H", "1J": "1J", "1K": "1K", "1L": "1L", "1M": "1M",
    "1O": "1O", "1P": "1P", "1Q": "1Q", "1R": "1R", "1S": "1S", "1T": "1T",
    "1U": "1U", "1V": "1V", "1W": "1W", "1X": "1X",
    "20": "20", "21": "21", "22": "22", "23": "23",
    "25": "25", "26": "26", "27": "27", "28": "28", "29": "29",
    "2A": "2A", "2B": "2B", "2C": "2C", "2D": "2D", "2E": "2E", "2F": "2F",
    "2G": "2G", "2H": "2H", "2I": "2I", "2J": "2J", "2K": "2K",
    "2N": "2N", "2O": "2O",
    "30": "30", "31": "31", "32": "32", "33": "33",
    "34": "34", "35": "35", "36": "36", "37": "37",
    "38": "38", "39": "39", "3A": "3A", "3B": "3B",
    "3C": "3C", "3D": "3D", "3E": "3E", "3F": "3F",
}

# BMS channels → lane mapping (from Bms.cs)
_AIR_CHANNELS = {"11", "13", "31", "33", "51", "53", "D1", "D3"}
_GROUND_CHANNELS = {"12", "14", "32", "34", "52", "54", "D2", "D4"}
_LONG_CHANNELS = {"51", "52", "53", "54"}  # Hold channels
_EVENT_CHANNELS = {"01", "15", "16", "18"}
_BPM_CHANNELS = {"03", "08"}
_TIMESIG_CHANNEL = "02"


def parse_bms(bms_text: str, bpm_override: float = 0) -> list[dict]:
    """Parse BMS text into a list of note dicts compatible with extract_features.

    Returns notes in the same format as official JSON configData:
    [{"configData": {"time": float, "pathway": int, "note_uid": str, "length": float},
      "isLongPressing": bool, "isDouble": bool, ...}, ...]
    """
    lines = bms_text.split("\n")

    # Parse header
    base_bpm = bpm_override
    bpm_dict = {}
    measure_lengths = {}  # measure -> ratio
    speed_air = 1
    speed_ground = 1

    for line in lines:
        line = line.strip()
        if not line.startswith("#"):
            continue
        if " " in line:
            key, value = line[1:].split(" ", 1)
            if key == "BPM" and not base_bpm:
                try:
                    base_bpm = float(value)
                except ValueError:
                    pass
            elif key.startswith("BPM") and len(key) > 3:
                bpm_key = key[3:]
                try:
                    bpm_dict[bpm_key] = float(value)
                except ValueError:
                    pass
            elif key == "PLAYER":
                try:
                    v = int(value)
                    if 1 <= v <= 3:
                        speed_air = speed_ground = v
                except ValueError:
                    pass

    if not base_bpm:
        base_bpm = 120.0

    beat_duration = 60.0 / base_bpm
    measure_duration = beat_duration * 4

    # Build BPM change timeline
    bpm_changes = [{"tick": 0, "freq": 60.0 / base_bpm * 4}]

    # Parse data lines
    raw_notes = []  # (time, channel, wav_code)

    for line in lines:
        line = line.strip()
        if not line.startswith("#") or ":" not in line or not line[1:4].isdigit():
            continue

        parts = line[1:].split(":")
        if len(parts) != 2:
            continue
        header, data = parts
        measure = int(header[:3])
        channel = header[3:]

        if channel == _TIMESIG_CHANNEL:
            try:
                measure_lengths[measure] = float(data)
            except ValueError:
                pass
            continue

        if channel in _BPM_CHANNELS:
            # BPM change events
            num_slots = len(data) // 2
            for slot in range(num_slots):
                code = data[slot * 2: slot * 2 + 2]
                if code == "00":
                    continue
                tick = float(slot) / num_slots + measure
                if channel == "08" and code in bpm_dict:
                    new_bpm = bpm_dict[code]
                else:
                    try:
                        new_bpm = int(code, 16)
                    except ValueError:
                        continue
                freq = 60.0 / new_bpm * 4
                bpm_changes.append({"tick": tick, "freq": freq})
            bpm_changes.sort(key=lambda x: -x["tick"])
            continue

        # Note channels
        is_air = channel in _AIR_CHANNELS
        is_ground = channel in _GROUND_CHANNELS
        if not is_air and not is_ground and channel not in _EVENT_CHANNELS:
            continue

        is_long = channel in _LONG_CHANNELS

        num_slots = len(data) // 2
        measure_len = measure_lengths.get(measure, 1.0)
        actual_measure_dur = measure_duration * measure_len

        for slot in range(num_slots):
            code = data[slot * 2: slot * 2 + 2]
            if code == "00":
                continue

            # Calculate time using BPM changes (same algorithm as BmsLoader.cs)
            tick = float(slot) / num_slots + measure
            time_sec = _tick_to_time(tick, bpm_changes, measure_lengths)

            pathway = 1 if is_air else 0
            ibms = _BMS_TO_IBMS.get(code, code)

            raw_notes.append({
                "time": time_sec,
                "pathway": pathway,
                "ibms": ibms,
                "code": code,
                "channel": channel,
                "is_long_channel": is_long,
            })

    raw_notes.sort(key=lambda n: n["time"])

    # Convert to official JSON format for extract_features compatibility
    # Handle hold pairing: same code on same channel appears twice (start + end)
    hold_starts = {}  # (code, channel) -> start_note
    notes = []
    speed_state = {"air": speed_air, "ground": speed_ground}

    for rn in raw_notes:
        ibms = rn["ibms"]

        # Handle speed changes
        if ibms in ("0O", "0P", "0Q"):  # Speed Both
            s = {"0O": 1, "0P": 2, "0Q": 3}[ibms]
            speed_state["air"] = speed_state["ground"] = s
            continue
        elif ibms in ("0R", "0S", "0T"):  # Speed Low (ground)
            speed_state["ground"] = {"0R": 1, "0S": 2, "0T": 3}[ibms]
            continue
        elif ibms in ("0U", "0V", "0W"):  # Speed High (air)
            speed_state["air"] = {"0U": 1, "0V": 2, "0W": 3}[ibms]
            continue

        # Construct a fake note_uid for feature extraction
        # Format: scene(01) + ibms_pathway_speed combo
        speed = speed_state["air"] if rn["pathway"] == 1 else speed_state["ground"]
        fake_uid = f"01{ibms}{rn['pathway']}{speed}"

        # Hold note pairing
        length = 0.0
        is_long_pressing = False
        if rn["is_long_channel"] and ibms in ("0F", "0G", "16", "17"):
            hold_key = (rn["code"], rn["channel"])
            if hold_key in hold_starts:
                # This is the end of a hold
                start = hold_starts.pop(hold_key)
                start["configData"]["length"] = rn["time"] - start["configData"]["time"]
                continue  # Don't create a new note for the end
            else:
                hold_starts[hold_key] = None  # placeholder, will set below

        note = {
            "configData": {
                "time": rn["time"],
                "pathway": rn["pathway"],
                "note_uid": fake_uid,
                "length": length,
                "blood": False,
                "speed": speed,
                "ibms": ibms,
            },
            "isLongPressing": False,
            "isLongPressEnd": False,
            "isDouble": False,
            "objId": len(notes) + 1,
        }

        if rn["is_long_channel"] and ibms in ("0F", "0G", "16", "17"):
            hold_key = (rn["code"], rn["channel"])
            hold_starts[hold_key] = note

        notes.append(note)

    return notes, base_bpm


def _tick_to_time(tick: float, bpm_changes: list[dict], measure_lengths: dict) -> float:
    """Convert BMS tick position to seconds, accounting for BPM changes."""
    time_sec = 0.0
    total_offset = 0.0

    relevant = [bc for bc in bpm_changes if bc["tick"] < tick]
    for j in range(len(relevant) - 1, -1, -1):
        bc = relevant[j]
        freq = bc["freq"]

        if j - 1 >= 0:
            offset = relevant[j - 1]["tick"] - bc["tick"]
        else:
            offset = 0

        if j == 0:
            offset = tick - bc["tick"]

        local_offset = total_offset
        total_offset += offset

        floor_off = int(local_offset)
        ceil_off = int(total_offset) + (1 if total_offset > int(total_offset) else 0)

        for k in range(floor_off, ceil_off):
            off = 1.0
            if k == floor_off:
                off = k + 1 - local_offset
            if k == ceil_off - 1:
                off = total_offset - (ceil_off - 1)
            if ceil_off == floor_off + 1:
                off = total_offset - local_offset

            percent = measure_lengths.get(k, 1.0)
            time_sec += round(off * percent * freq / 1e-6) * 1e-6

    return time_sec


def extract_mdm_features(mdm_path: str) -> list[dict]:
    """Extract features from all maps in an .mdm file.

    Returns list of (map_name, difficulty, bpm, features_dict).
    """
    z = zipfile.ZipFile(mdm_path)
    info = json.loads(z.read("info.json").decode("utf-8-sig"))
    base_bpm = float(info.get("bpm", 0))

    results = []
    bms_files = sorted([f for f in z.namelist() if f.endswith(".bms")])

    for bms_name in bms_files:
        # Extract difficulty from filename: map1.bms, map2.bms, map3.bms
        diff_match = re.search(r"map(\d+)", bms_name)
        if not diff_match:
            continue
        diff_num = int(diff_match.group(1))

        # Check if this difficulty is enabled
        diff_key = f"difficulty{diff_num}"
        claimed = info.get(diff_key, "0")
        if claimed == "0" or claimed == "?":
            continue

        bms_text = z.read(bms_name).decode("utf-8-sig")
        notes, bpm = parse_bms(bms_text, base_bpm)

        if not notes:
            continue

        features = extract_features(notes, bpm)
        if not features:
            continue

        try:
            claimed_level = int(claimed)
        except ValueError:
            claimed_level = None

        results.append({
            "map_name": f"{os.path.basename(mdm_path).replace('.mdm', '')}_{bms_name.replace('.bms', '')}",
            "difficulty_tier": diff_num,
            "claimed_level": claimed_level,
            "bpm": bpm,
            "features": features,
        })

    return results
