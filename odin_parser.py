"""OdinSerializer binary format parser for MuseDash MusicData."""

import struct
from dataclasses import dataclass, field
from io import BytesIO


@dataclass
class MusicConfigData:
    pass


@dataclass
class MusicData:
    objId: str = ""
    tick: int = 0
    configData: dict = field(default_factory=dict)
    time: float = 0.0
    note_uid: int = 0
    length: float = 0.0
    blood: int = 0
    pathway: int = 0
    isLongPressing: bool = False
    doubleIdx: int = 0
    sameTickNoteIdx: int = 0
    isDouble: bool = False
    isLongPressEnd: bool = False
    longPressPTick: int = 0
    endIndex: int = 0
    longPressNum: int = 0
    showTick: int = 0


# BinaryEntryType tags
NAMED_START_REF = 0x01
UNNAMED_START_REF = 0x02
NAMED_START_STRUCT = 0x03
UNNAMED_START_STRUCT = 0x04
END_OF_NODE = 0x05
START_OF_ARRAY = 0x06
END_OF_ARRAY = 0x07
PRIMITIVE_ARRAY = 0x08
NAMED_INTERNAL_REF = 0x09
UNNAMED_INTERNAL_REF = 0x0A

NAMED_SBYTE = 0x0F
UNNAMED_SBYTE = 0x10
NAMED_BYTE = 0x11
UNNAMED_BYTE = 0x12
NAMED_SHORT = 0x13
UNNAMED_SHORT = 0x14
NAMED_USHORT = 0x15
UNNAMED_USHORT = 0x16
NAMED_INT = 0x17
UNNAMED_INT = 0x18
NAMED_UINT = 0x19
UNNAMED_UINT = 0x1A
NAMED_LONG = 0x1B
UNNAMED_LONG = 0x1C
NAMED_ULONG = 0x1D
UNNAMED_ULONG = 0x1E
NAMED_FLOAT = 0x1F
UNNAMED_FLOAT = 0x20
NAMED_DOUBLE = 0x21
UNNAMED_DOUBLE = 0x22
NAMED_DECIMAL = 0x23
UNNAMED_DECIMAL = 0x24
NAMED_CHAR = 0x25
UNNAMED_CHAR = 0x26
NAMED_STRING = 0x27
UNNAMED_STRING = 0x28
NAMED_BOOL = 0x2B
UNNAMED_BOOL = 0x2C
NAMED_NULL = 0x2D
UNNAMED_NULL = 0x2E
TYPE_NAME = 0x2F
TYPE_ID = 0x30
END_OF_STREAM = 0x31


class OdinReader:
    def __init__(self, data: bytes):
        self.stream = BytesIO(data)
        self.type_cache: dict[int, str] = {}

    def read_bytes(self, n: int) -> bytes:
        data = self.stream.read(n)
        if len(data) < n:
            raise EOFError(f"Expected {n} bytes, got {len(data)}")
        return data

    def read_byte(self) -> int:
        return self.read_bytes(1)[0]

    def read_string(self) -> str:
        char_size_flag = self.read_byte()
        char_count = struct.unpack("<i", self.read_bytes(4))[0]
        if char_count < 0:
            return ""
        if char_size_flag == 0:
            return self.read_bytes(char_count).decode("ascii", errors="replace")
        else:
            return self.read_bytes(char_count * 2).decode("utf-16-le", errors="replace")

    def read_type_info(self) -> str | None:
        tag = self.read_byte()
        if tag == TYPE_NAME:
            type_id = struct.unpack("<i", self.read_bytes(4))[0]
            type_name = self.read_string()
            self.type_cache[type_id] = type_name
            return type_name
        elif tag == TYPE_ID:
            type_id = struct.unpack("<i", self.read_bytes(4))[0]
            return self.type_cache.get(type_id, f"<unknown_type_{type_id}>")
        elif tag == UNNAMED_NULL:
            return None
        else:
            raise ValueError(
                f"Expected TypeName/TypeID/Null, got 0x{tag:02x} at pos {self.stream.tell() - 1}"
            )

    def read_value(self, tag: int) -> tuple[str | None, object]:
        """Read a single entry. Returns (field_name_or_None, value)."""
        is_named = tag in (
            NAMED_START_REF, NAMED_START_STRUCT,
            NAMED_SBYTE, NAMED_BYTE, NAMED_SHORT, NAMED_USHORT,
            NAMED_INT, NAMED_UINT, NAMED_LONG, NAMED_ULONG,
            NAMED_FLOAT, NAMED_DOUBLE, NAMED_DECIMAL, NAMED_CHAR,
            NAMED_STRING, NAMED_BOOL, NAMED_NULL,
            NAMED_INTERNAL_REF,
        )

        name = self.read_string() if is_named else None

        if tag in (NAMED_START_REF, UNNAMED_START_REF):
            type_name = self.read_type_info()
            ref_id = struct.unpack("<i", self.read_bytes(4))[0]
            obj = self._read_node_fields()
            obj["__type__"] = type_name
            obj["__ref_id__"] = ref_id
            return name, obj

        if tag in (NAMED_START_STRUCT, UNNAMED_START_STRUCT):
            type_name = self.read_type_info()
            obj = self._read_node_fields()
            obj["__type__"] = type_name
            return name, obj

        if tag in (NAMED_SBYTE, UNNAMED_SBYTE):
            return name, struct.unpack("<b", self.read_bytes(1))[0]
        if tag in (NAMED_BYTE, UNNAMED_BYTE):
            return name, self.read_bytes(1)[0]
        if tag in (NAMED_SHORT, UNNAMED_SHORT):
            return name, struct.unpack("<h", self.read_bytes(2))[0]
        if tag in (NAMED_USHORT, UNNAMED_USHORT):
            return name, struct.unpack("<H", self.read_bytes(2))[0]
        if tag in (NAMED_INT, UNNAMED_INT):
            return name, struct.unpack("<i", self.read_bytes(4))[0]
        if tag in (NAMED_UINT, UNNAMED_UINT):
            return name, struct.unpack("<I", self.read_bytes(4))[0]
        if tag in (NAMED_LONG, UNNAMED_LONG):
            return name, struct.unpack("<q", self.read_bytes(8))[0]
        if tag in (NAMED_ULONG, UNNAMED_ULONG):
            return name, struct.unpack("<Q", self.read_bytes(8))[0]
        if tag in (NAMED_FLOAT, UNNAMED_FLOAT):
            return name, struct.unpack("<f", self.read_bytes(4))[0]
        if tag in (NAMED_DOUBLE, UNNAMED_DOUBLE):
            return name, struct.unpack("<d", self.read_bytes(8))[0]
        if tag in (NAMED_DECIMAL, UNNAMED_DECIMAL):
            # C# decimal is 16 bytes, read as raw for now
            raw = self.read_bytes(16)
            # Parse .NET decimal: bytes 0-3 flags, 4-7 hi, 8-11 lo, 12-15 mid
            flags, hi, lo, mid = struct.unpack("<IIII", raw)
            scale = (flags >> 16) & 0x1F
            sign = -1 if (flags & 0x80000000) else 1
            val = sign * (lo + (mid << 32) + (hi << 64)) / (10 ** scale)
            return name, float(val)
        if tag in (NAMED_CHAR, UNNAMED_CHAR):
            return name, chr(struct.unpack("<H", self.read_bytes(2))[0])
        if tag in (NAMED_STRING, UNNAMED_STRING):
            return name, self.read_string()
        if tag in (NAMED_BOOL, UNNAMED_BOOL):
            return name, bool(self.read_bytes(1)[0])
        if tag in (NAMED_NULL, UNNAMED_NULL):
            return name, None
        if tag in (NAMED_INTERNAL_REF, UNNAMED_INTERNAL_REF):
            ref_id = struct.unpack("<i", self.read_bytes(4))[0]
            return name, {"__internal_ref__": ref_id}

        raise ValueError(
            f"Unhandled tag 0x{tag:02x} at pos {self.stream.tell() - 1}"
        )

    def _read_node_fields(self) -> dict:
        fields = {}
        while True:
            tag = self.read_byte()
            if tag == END_OF_NODE:
                return fields
            if tag == START_OF_ARRAY:
                count = struct.unpack("<q", self.read_bytes(8))[0]
                items = []
                for _ in range(count):
                    t = self.read_byte()
                    _, val = self.read_value(t)
                    items.append(val)
                end = self.read_byte()
                assert end == END_OF_ARRAY, f"Expected EndOfArray, got 0x{end:02x}"
                fields["__array__"] = items
                continue
            if tag == PRIMITIVE_ARRAY:
                elem_count = struct.unpack("<i", self.read_bytes(4))[0]
                bytes_per = struct.unpack("<i", self.read_bytes(4))[0]
                raw = self.read_bytes(elem_count * bytes_per)
                fields["__prim_array__"] = (elem_count, bytes_per, raw)
                continue
            fname, fval = self.read_value(tag)
            if fname is not None:
                fields[fname] = fval
            else:
                fields.setdefault("__unnamed__", []).append(fval)
        return fields

    def parse(self) -> object:
        """Parse the top-level entry."""
        tag = self.read_byte()

        if tag == START_OF_ARRAY:
            count = struct.unpack("<q", self.read_bytes(8))[0]
            items = []
            for _ in range(count):
                t = self.read_byte()
                _, val = self.read_value(t)
                items.append(val)
            end = self.read_byte()
            assert end == END_OF_ARRAY, f"Expected EndOfArray, got 0x{end:02x}"
            return items

        name, val = self.read_value(tag)
        return val


def parse_music_data(raw_bytes: bytes) -> list[dict]:
    """Parse OdinSerializer bytes containing List<MusicData>."""
    reader = OdinReader(raw_bytes)
    # Top level is a named reference node wrapping the list
    result = reader.parse()
    if isinstance(result, dict) and "__array__" in result:
        return result["__array__"]
    if isinstance(result, list):
        return result
    return [result]
