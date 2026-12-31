"""Deterministic Chinese Text Normalization (TN), Span builder & inline override parser.

Promoted from Spike 0 (`spikes/s0_1_tn_lcs/tn.py`) into `backend.core.tn` as the single
production TN & 3-layer polyphone engine for Stage 2 (`s2_script_compiler.py`).

Supports:
- Surgical fullwidth ASCII normalization (`２０２５年` -> `2025年`, `ＧＰＴ-４` -> `GPT-4`) without
  corrupting Chinese punctuation (`，。！？；：「」`).
- `{{say:display|spoken}}` explicit spoken override.
- `{{pron:target|syl1 syl2}}` or `{{pron:target|syl1 syl2|homophone_fallback}}`
  explicit polyphone override (span-scoped, highest priority; never leaks to untagged occurrences).
- Context-aware lexicon polyphone matching (`backend/assets/polyphones.yaml` via
  `importlib.resources`, with overlap-checked `exclude_contexts`).
- Deterministic TN for BCE-to-AD ranges (`公元前221年-公元220年`), BCE years & ranges
  (`公元前221-前206年`), 3-digit & 4-digit AD historical years (`755年`, `2025年`), duration-context
  years (`统治了276年`), calendar-validated ISO dates, temperature ranges (`-10℃~-5℃`),
  year/percent/number ranges, preserved ASCII tech/protocol/version identifiers
  (`GPT-4o`, `Qwen3-0.6B`, `UTF-8`, `HTTP/1.1`), scientific units, percentages, fractions,
  decimals, leading-zero codes, and cardinals.
"""

from __future__ import annotations

import datetime
import re
from dataclasses import dataclass, field
from importlib import resources
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Set, Tuple

_DIGITS = "零一二三四五六七八九"
_PINYIN_RE = re.compile(r"^[a-z]{1,6}[1-5]$")
_INLINE_TAG_RE = re.compile(r"(?<!\{)\{\{(say|pron):([^|{}]+)\|([^|{}]+)(?:\|([^|{}]+))?\}\}(?!\})")

# Surgical fullwidth ASCII alnum/operator map (preserves Chinese punctuation like ，。！？；：)
_FW_TABLE = str.maketrans(
    "０１２３４５６７８９"
    "ＡＢＣＤＥＦＧＨＩＪＫＬＭＮＯＰＱＲＳＴＵＶＷＸＹＺ"
    "ａｂｃｄｅｆｇｈｉｊｋｌｍｎｏｐｑｒｓｔｕｖｗｘｙｚ"
    "％／－．＋",
    "0123456789"
    "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    "abcdefghijklmnopqrstuvwxyz"
    "%/-.+",
)

_RANGE_SEP = r"(?:——|[-–—~～])"
_SPACED_RANGE_SEP = rf"[ \t]*{_RANGE_SEP}[ \t]*"
_NUM_CORE = r"(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"
_AD_YEAR_NUM = r"(?:1[0-9]{3}|2[0-9]{3}|[1-9][0-9]{2})"

_DURATION_PREFIX_RE = re.compile(
    r"(?:历时|长达|统治了|统治|持续了|持续达|持续|延续了|延续|距今|超过|不到|约有|约|近|将近|共|已有|"
    r"用了|花了|历经|足足|整整|经过了|经过|经历了|经历|跨度达|跨度|相隔|间隔约|间隔|前后|多达)$"
)

_UNIT_SYMBOL_MAP: Dict[str, str] = {
    "℃": "摄氏度",
    "℉": "华氏度",
    "km²": "平方千米",
    "m²": "平方米",
    "㎡": "平方米",
    "m³": "立方米",
    "km/h": "千米每小时",
    "m/s": "米每秒",
}

# Curated fallback watchlist of high-risk popular-science heteronyms when `pypinyin` is absent
_FALLBACK_REVIEW_HETERONYMS: Tuple[str, ...] = (
    "重", "长", "行", "朝", "调", "数", "率", "度", "传", "将", "相", "校", "降", "塞", "泊",
    "载", "畜", "参", "差", "模", "量", "据", "称", "强", "创", "宿", "削", "血", "给", "供",
)

_SPOKEN_CHAR_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\U00020000-\U000323af]|[A-Za-z0-9]+")

# Order is critical: more specific patterns before generic numbers.
_TN_TOKEN_RE = re.compile(
    rf"(?P<bce_to_ad_year_range>公元前[1-9]\d{{0,3}}年?{_SPACED_RANGE_SEP}公元[1-9]\d{{0,3}}年)"
    rf"|(?P<bce_year_range>公元前[1-9]\d{{0,3}}年?{_SPACED_RANGE_SEP}(?:公元前|前)?[1-9]\d{{0,3}}年)"
    r"|(?P<bce_year>公元前[1-9]\d{0,3}年)"
    r"|(?P<date_slash>(?<!\d)(?:1[0-9]{3}|2[0-9]{3})/(?:0?[1-9]|1[0-2])(?:/(?:0?[1-9]|[12][0-9]|3[01]))?(?!\d))"
    r"|(?P<date_dash>(?<!\d)(?:1[0-9]{3}|2[0-9]{3})-(?:(?:0?[1-9]|1[0-2])-(?:0?[1-9]|[12][0-9]|3[01])|(?:0[1-9]|1[0-2]))(?![\d-]))"
    rf"|(?P<year_range>(?<!\d){_AD_YEAR_NUM}(?:年{_RANGE_SEP}{_AD_YEAR_NUM}(?:年|(?!\d))|{_RANGE_SEP}{_AD_YEAR_NUM}年))"
    rf"|(?P<year>(?<!\d){_AD_YEAR_NUM}年)"
    r"|(?P<ip_or_semver>(?<!\d)\d+(?:\.\d+){2,}(?!\d))"
    rf"|(?P<temp_range>(?<![\dA-Za-z%.=])[+-]?{_NUM_CORE}[℃℉]{_SPACED_RANGE_SEP}[+-]?{_NUM_CORE}[℃℉])"
    r"|(?P<unit_symbol>(?<![A-Za-z])(?:km/h|m/s|km²|m²|m³)(?![A-Za-z0-9/])|㎡|℃|℉)"
    r"|(?P<ascii_tech>(?<![A-Za-z0-9])[A-Za-z][A-Za-z0-9]*(?:[-./][A-Za-z0-9]+)+(?![A-Za-z0-9%]|\.\d+%))"
    rf"|(?P<percent_range>(?:(?<![\d%.=])[+-]|(?<![\dA-Za-z%.=])){_NUM_CORE}%?{_SPACED_RANGE_SEP}[+-]?{_NUM_CORE}%)"
    rf"|(?P<num_range>(?<![\dA-Za-z%.=])[+-]?{_NUM_CORE}{_RANGE_SEP}[+-]?{_NUM_CORE}(?![\d%=—–~～-]))"
    rf"|(?P<percent>(?:(?<![\d%.])[+-]|(?<![\dA-Za-z%.])){_NUM_CORE}%)"
    r"|(?P<month_day_slash>(?<![\d/])(?:0[1-9]|1[0-2])/(?:0[1-9]|[12][0-9]|3[01])(?![\d/]))"
    r"|(?P<fraction>(?<![\dA-Za-z/%.])-?\d+/[1-9]\d*(?![\d/]))"
    rf"|(?P<number>(?<![\dA-Za-z%.])[+-]?(?:{_NUM_CORE}|\.\d+))"
)

DEFAULT_LEXICON_PATH = Path(__file__).resolve().parents[1] / "assets" / "polyphones.yaml"


def normalize_fullwidth_alnum(text: str) -> str:
    """Normalize fullwidth ASCII digits/letters/math symbols while preserving Chinese punctuation."""
    return text.translate(_FW_TABLE)


def _normalize_syllable(raw: str) -> str:
    return raw.strip().lower().replace("ü", "v").replace("u:", "v")


def _is_cjk_char(ch: str) -> bool:
    return ("\u3400" <= ch <= "\u9fff") or ("\U00020000" <= ch <= "\U000323af")


def count_spoken_chars(spoken_text: str) -> int:
    """Count spoken syllable-equivalent units (each Han char = 1; each ASCII word = 1..2 units)."""
    total = 0
    for m in _SPOKEN_CHAR_RE.finditer(spoken_text):
        tok = m.group(0)
        if len(tok) == 1 and _is_cjk_char(tok):
            total += 1
        else:
            total += max(1, (len(tok) + 1) // 2)
    return total


@dataclass(frozen=True)
class PronOverride:
    """Provider-agnostic pronunciation override."""

    target: str
    syllables: Tuple[str, ...]
    source: str  # "inline" or "lexicon"
    homophone_fallback: Optional[str] = None
    exclude_contexts: Tuple[str, ...] = ()

    def __post_init__(self) -> None:
        norm_syls = tuple(_normalize_syllable(s) for s in self.syllables)
        object.__setattr__(self, "syllables", norm_syls)
        if not self.target:
            raise ValueError("PronOverride target must not be empty.")
        if len(self.target) != len(norm_syls):
            raise ValueError(
                f"PronOverride length mismatch: target={self.target!r} "
                f"({len(self.target)} chars) != syllables={norm_syls!r} "
                f"({len(norm_syls)})"
            )
        for syl in norm_syls:
            if not _PINYIN_RE.match(syl):
                raise ValueError(
                    f"Invalid pinyin syllable {syl!r} for target {self.target!r}; "
                    "expected lowercase letters (ü/v allowed) + tone 1-5 (e.g. chong2, lv3, neutral=5)."
                )
        if self.homophone_fallback is not None and len(self.homophone_fallback) != len(self.target):
            raise ValueError(
                f"homophone_fallback length mismatch for {self.target!r}: "
                f"{self.homophone_fallback!r}"
            )
        for ctx in self.exclude_contexts:
            if not ctx:
                raise ValueError(f"exclude_contexts must not contain empty strings for target {self.target!r}.")


@dataclass(frozen=True)
class TNChange:
    """Record of a single TN expansion or manual `{{say:...}}` override."""

    beat_id: str
    original: str
    expanded: str
    rule: str


@dataclass(frozen=True)
class TextSpan:
    """Contiguous display <-> spoken mapping unit within a Beat."""

    span_id: str
    beat_id: str
    display_text: str
    spoken_text: str
    rule: str
    display_start: int
    display_end: int
    spoken_start: int
    spoken_end: int
    pron_override: Optional[PronOverride] = None


@dataclass
class CompiledBeatScript:
    """Compiled beat text separating visual display from deterministic TTS spoken text."""

    chapter_id: str
    beat_id: str
    raw_text: str
    display: str
    spoken: str
    spans: List[TextSpan] = field(default_factory=list)
    pron_overrides: List[PronOverride] = field(default_factory=list)
    tn_changes: List[TNChange] = field(default_factory=list)


def _read_default_lexicon_text() -> str:
    try:
        return resources.files("backend.assets").joinpath("polyphones.yaml").read_text(encoding="utf-8")
    except Exception:
        return DEFAULT_LEXICON_PATH.read_text(encoding="utf-8")


def _strip_yaml_inline_comment(val: str) -> str:
    in_quote: Optional[str] = None
    escaped = False
    out: List[str] = []
    for idx, ch in enumerate(val):
        if in_quote:
            out.append(ch)
            if in_quote == '"':
                if escaped:
                    escaped = False
                elif ch == "\\":
                    escaped = True
                elif ch == '"':
                    in_quote = None
            elif ch == in_quote:
                in_quote = None
        else:
            if ch in ('"', "'"):
                in_quote = ch
                escaped = False
                out.append(ch)
            elif ch == "#" and (idx == 0 or val[idx - 1].isspace()):
                break
            else:
                out.append(ch)
    return "".join(out).strip()


def _unquote_yaml_scalar(val: str) -> Optional[str]:
    v = _strip_yaml_inline_comment(val)
    if not v:
        return None
    if len(v) >= 2 and v[0] == v[-1] and v[0] == '"':
        inner = v[1:-1]
        return inner.replace('\\"', '"').replace("\\\\", "\\")
    if len(v) >= 2 and v[0] == v[-1] and v[0] == "'":
        return v[1:-1].replace("''", "'")
    if v.lower() in ("null", "~"):
        return None
    return v


def _split_yaml_inline_list(val: str) -> List[str]:
    v = _strip_yaml_inline_comment(val)
    if not v.startswith("["):
        return []
    if not v.endswith("]"):
        raise ValueError(f"Malformed YAML inline list (unclosed '['): {val!r}")
    inner = v[1:-1].strip()
    if not inner:
        return []
    items: List[str] = []
    buf: List[str] = []
    in_quote: Optional[str] = None
    escaped = False
    for ch in inner:
        if in_quote:
            if in_quote == '"':
                if escaped:
                    buf.append(ch)
                    escaped = False
                elif ch == "\\":
                    escaped = True
                elif ch == '"':
                    in_quote = None
                else:
                    buf.append(ch)
            else:
                if ch == "'":
                    in_quote = None
                else:
                    buf.append(ch)
        else:
            if ch in ('"', "'"):
                in_quote = ch
                escaped = False
            elif ch == ",":
                token = "".join(buf).strip()
                if not token:
                    raise ValueError(f"Malformed YAML inline list (empty slot): {val!r}")
                items.append(token)
                buf = []
            else:
                buf.append(ch)
    if in_quote is not None:
        raise ValueError(f"Malformed YAML inline list (unclosed quote): {val!r}")
    tail = "".join(buf).strip()
    if tail:
        items.append(tail)
    return items


def _parse_simple_lexicon_yaml(text: str) -> List[Dict[str, object]]:
    """Fallback parser for `polyphones.yaml` when PyYAML is absent."""
    entries: List[Dict[str, object]] = []
    cur: Optional[Dict[str, object]] = None
    active_list_key: Optional[str] = None
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or line == "entries:":
            continue
        if line.startswith("- target:"):
            if cur:
                entries.append(cur)
            target_val = _unquote_yaml_scalar(line.split(":", 1)[1])
            cur = {"target": target_val or ""}
            active_list_key = None
        elif cur is not None and active_list_key is not None and line.startswith("- "):
            item_val = _unquote_yaml_scalar(line[2:])
            if item_val is not None:
                lst = cur.setdefault(active_list_key, [])
                if isinstance(lst, list):
                    lst.append(item_val)
        elif cur is not None and ":" in line:
            k, v = line.split(":", 1)
            k = k.strip()
            v_clean = _strip_yaml_inline_comment(v)
            if k in ("syllables", "exclude_contexts"):
                if not v_clean:
                    cur[k] = []
                    active_list_key = k
                else:
                    cur[k] = _split_yaml_inline_list(v_clean)
                    active_list_key = None
            else:
                cur[k] = _unquote_yaml_scalar(v_clean)
                active_list_key = None
    if cur:
        entries.append(cur)
    return entries


def load_polyphone_lexicon(path: Optional[Path | str] = None) -> Dict[str, PronOverride]:
    """Load `polyphones.yaml` from explicit path or packaged `backend.assets`."""
    raw_text = Path(path).read_text(encoding="utf-8") if path is not None else _read_default_lexicon_text()
    try:
        import yaml  # type: ignore

        try:
            data = yaml.safe_load(raw_text)
        except yaml.YAMLError as exc:
            raise ValueError(f"Malformed polyphone lexicon YAML: {exc}") from exc
        if data is None:
            entries = []
        elif not isinstance(data, dict):
            raise ValueError("Polyphone lexicon YAML root must be a mapping.")
        else:
            entries = data.get("entries", [])
            if not isinstance(entries, list):
                raise ValueError("Polyphone lexicon 'entries' must be a list.")
    except ImportError:
        entries = _parse_simple_lexicon_yaml(raw_text)

    lexicon: Dict[str, PronOverride] = {}
    for idx, item in enumerate(entries):
        if not isinstance(item, dict):
            raise ValueError(f"Polyphone lexicon entry #{idx} must be a mapping.")
        if "target" not in item or not item["target"]:
            raise ValueError(f"Polyphone lexicon entry #{idx} is missing required 'target'.")
        if "syllables" not in item or not isinstance(item["syllables"], (list, tuple)):
            raise ValueError(
                f"Polyphone lexicon entry #{idx} (target={item.get('target')!r}) is missing required 'syllables' list."
            )
        target = str(item["target"])
        syllables = tuple(str(s).strip() for s in item["syllables"])
        fallback = item.get("homophone_fallback")
        raw_excl = item.get("exclude_contexts") or []
        if not isinstance(raw_excl, (list, tuple)):
            raise ValueError(f"Polyphone lexicon entry {target!r}: 'exclude_contexts' must be a list.")
        excl = tuple(str(c) for c in raw_excl)
        lexicon[target] = PronOverride(
            target=target,
            syllables=syllables,
            source="lexicon",
            homophone_fallback=str(fallback) if fallback is not None and str(fallback) != "" else None,
            exclude_contexts=excl,
        )
    return lexicon


def digits_to_zh(num_str: str) -> str:
    """Convert each digit 0-9 literally (e.g., '2025' -> '二零二五')."""
    return "".join(_DIGITS[int(ch)] for ch in num_str)


def _int_section_to_zh(
    n: int,
    *,
    use_liang: bool = True,
    is_leading_section: bool = True,
) -> str:
    if n == 0:
        return "零"
    units = ["", "十", "百", "千"]
    parts: List[str] = []
    zero_pending = False
    for idx in range(3, -1, -1):
        base = 10**idx
        digit = (n // base) % 10
        if digit == 0:
            if parts:
                zero_pending = True
        else:
            if zero_pending:
                parts.append("零")
                zero_pending = False
            if idx == 1 and digit == 1 and not parts and is_leading_section:
                parts.append("十")
            elif digit == 2 and idx >= 2 and use_liang:
                parts.append("两" + units[idx])
            else:
                parts.append(_DIGITS[digit] + units[idx])
    return "".join(parts)


def int_to_zh(n: int, *, prefer_liang: bool = True, is_leading: bool = True) -> str:
    """Convert integer to natural spoken Chinese cardinal form (up to 10^16-1; >=10^16 digit-by-digit)."""
    if n < 0:
        return "负" + int_to_zh(-n, prefer_liang=prefer_liang, is_leading=is_leading)
    if n == 0:
        return "零"
    if n >= 10**16:
        return digits_to_zh(str(n))

    if n >= 10**8:
        yi_part = n // 10**8
        rem = n % 10**8
        yi_str = (
            "两"
            if (yi_part == 2 and prefer_liang and is_leading)
            else int_to_zh(yi_part, prefer_liang=prefer_liang, is_leading=is_leading)
        )
        if rem == 0:
            return f"{yi_str}亿"
        rem_str = int_to_zh(rem, prefer_liang=False, is_leading=False)
        if rem < 10**7:
            return f"{yi_str}亿零{rem_str}"
        return f"{yi_str}亿{rem_str}"

    out: List[str] = []
    wan_part = n // 10**4
    rem = n % 10**4

    if wan_part > 0:
        if wan_part == 2 and prefer_liang and is_leading:
            out.append("两万")
        else:
            out.append(
                _int_section_to_zh(wan_part, use_liang=(prefer_liang and is_leading), is_leading_section=is_leading)
                + "万"
            )

    if rem > 0:
        if out and rem < 1000:
            out.append("零")
        sec_is_leading = is_leading and not out
        use_liang_here = prefer_liang and sec_is_leading
        out.append(_int_section_to_zh(rem, use_liang=use_liang_here, is_leading_section=sec_is_leading))

    return "".join(out)


def number_to_zh(num_str: str) -> str:
    """Convert signed integer, comma-grouped number, decimal (incl. .5), or leading-zero code."""
    cleaned = num_str.replace(",", "")
    if cleaned.startswith("-"):
        prefix, body = "负", cleaned[1:]
    elif cleaned.startswith("+"):
        prefix, body = "正", cleaned[1:]
    else:
        prefix, body = "", cleaned
    if body.startswith("."):
        return f"{prefix}零点{digits_to_zh(body[1:])}"
    if "." in body:
        int_part, dec_part = body.split(".", 1)
        return f"{prefix}{int_to_zh(int(int_part), prefer_liang=False)}点{digits_to_zh(dec_part)}"
    if len(body) > 1 and body.startswith("0"):
        return f"{prefix}{digits_to_zh(body)}"
    return f"{prefix}{int_to_zh(int(body))}"


def _format_signed_percent(num_str: str) -> str:
    if num_str.startswith("-"):
        return f"负百分之{number_to_zh(num_str[1:])}"
    if num_str.startswith("+"):
        return f"正百分之{number_to_zh(num_str[1:])}"
    return f"百分之{number_to_zh(num_str)}"


def _format_year_digits(digits: str) -> str:
    """Format historical year digits cleanly: 1-2 digits, 3-digit *00, or 4-digit *000 -> cardinal."""
    if len(digits) <= 2:
        return int_to_zh(int(digits), prefer_liang=False)
    if (len(digits) == 3 and digits.endswith("00")) or (len(digits) == 4 and digits.endswith("000")):
        return int_to_zh(int(digits), prefer_liang=False)
    return digits_to_zh(digits)


def _format_ad_year(digits: str) -> str:
    if len(digits) == 3 and digits.endswith("00"):
        return f"{int_to_zh(int(digits))}年"
    return f"{digits_to_zh(digits)}年"


def _is_valid_calendar_date(year: int, month: int, day: int) -> bool:
    try:
        datetime.date(year, month, day)
        return True
    except ValueError:
        return False


def _expand_single_tn_match(match: re.Match[str], *, prefix_ctx: str = "") -> Tuple[str, str]:
    raw = match.group(0)
    kind = match.lastgroup or "number"
    if kind == "bce_to_ad_year_range":
        left_raw, right_raw = re.split(_SPACED_RANGE_SEP, raw, maxsplit=1)
        left_has_nian = left_raw.endswith("年")
        y1 = left_raw[3:-1] if left_has_nian else left_raw[3:]
        s1 = f"公元前{_format_year_digits(y1)}" + ("年" if left_has_nian else "")
        y2 = right_raw[2:-1]
        s2 = f"公元{_format_year_digits(y2)}年"
        return f"{s1}到{s2}", kind
    if kind == "bce_year_range":
        left_raw, right_raw = re.split(_SPACED_RANGE_SEP, raw, maxsplit=1)
        left_has_nian = left_raw.endswith("年")
        y1 = left_raw[3:-1] if left_has_nian else left_raw[3:]
        s1 = f"公元前{_format_year_digits(y1)}" + ("年" if left_has_nian else "")
        if right_raw.startswith("公元前"):
            r_prefix, y2 = "公元前", right_raw[3:-1]
        elif right_raw.startswith("前"):
            r_prefix, y2 = "前", right_raw[1:-1]
        else:
            r_prefix, y2 = "", right_raw[:-1]
        s2 = f"{r_prefix}{_format_year_digits(y2)}年"
        return f"{s1}到{s2}", kind
    if kind == "bce_year":
        digits = raw[3:-1]
        return f"公元前{_format_year_digits(digits)}年", kind
    if kind == "date_slash":
        parts = raw.split("/")
        y_i, m_i = int(parts[0]), int(parts[1])
        year_s = digits_to_zh(parts[0])
        month_s = int_to_zh(m_i, prefer_liang=False)
        if len(parts) == 3:
            d_i = int(parts[2])
            if not _is_valid_calendar_date(y_i, m_i, d_i):
                return raw, "invalid_date_preserved"
            day_s = int_to_zh(d_i, prefer_liang=False)
            return f"{year_s}年{month_s}月{day_s}日", kind
        return f"{year_s}年{month_s}月", kind
    if kind == "date_dash":
        parts = raw.split("-")
        y_i, m_i = int(parts[0]), int(parts[1])
        year_s = digits_to_zh(parts[0])
        month_s = int_to_zh(m_i, prefer_liang=False)
        if len(parts) == 3:
            d_i = int(parts[2])
            if not _is_valid_calendar_date(y_i, m_i, d_i):
                return raw, "invalid_date_preserved"
            day_s = int_to_zh(d_i, prefer_liang=False)
            return f"{year_s}年{month_s}月{day_s}日", kind
        return f"{year_s}年{month_s}月", kind
    if kind == "year_range":
        left_raw, right_raw = re.split(_RANGE_SEP, raw, maxsplit=1)
        left_has_nian = left_raw.endswith("年")
        right_has_nian = right_raw.endswith("年")
        y1 = left_raw[:-1] if left_has_nian else left_raw
        y2 = right_raw[:-1] if right_has_nian else right_raw
        s1_core = _format_ad_year(y1)[:-1]
        s2_core = _format_ad_year(y2)[:-1]
        s1 = f"{s1_core}年" if left_has_nian else s1_core
        s2 = f"{s2_core}年" if right_has_nian else s2_core
        return f"{s1}到{s2}", kind
    if kind == "year":
        digits = raw[:-1]
        if prefix_ctx and prefix_ctx.endswith("公元"):
            return f"{_format_year_digits(digits)}年", kind
        if prefix_ctx and _DURATION_PREFIX_RE.search(prefix_ctx):
            return f"{int_to_zh(int(digits))}年", "duration_year"
        return _format_ad_year(digits), kind
    if kind == "ip_or_semver":
        return raw, "ip_or_semver_preserved"
    if kind == "temp_range":
        m_tr = re.match(rf"^([+-]?{_NUM_CORE})([℃℉])({_SPACED_RANGE_SEP})([+-]?{_NUM_CORE})([℃℉])$", raw)
        assert m_tr is not None
        u1 = _UNIT_SYMBOL_MAP[m_tr.group(2)]
        u2 = _UNIT_SYMBOL_MAP[m_tr.group(5)]
        return f"{number_to_zh(m_tr.group(1))}{u1}到{number_to_zh(m_tr.group(4))}{u2}", kind
    if kind == "ascii_tech":
        return raw, "ascii_tech_preserved"
    if kind == "percent_range":
        m_pr = re.match(rf"^([+-]?{_NUM_CORE})(%?)({_SPACED_RANGE_SEP})([+-]?{_NUM_CORE})%$", raw)
        assert m_pr is not None
        n1, n2 = m_pr.group(1), m_pr.group(4)
        return f"{_format_signed_percent(n1)}到{_format_signed_percent(n2)}", kind
    if kind == "num_range":
        m_nr = re.match(rf"^([+-]?{_NUM_CORE})({_RANGE_SEP})([+-]?{_NUM_CORE})$", raw)
        assert m_nr is not None
        n1, n2 = m_nr.group(1), m_nr.group(3)
        return f"{number_to_zh(n1)}到{number_to_zh(n2)}", kind
    if kind == "percent":
        return _format_signed_percent(raw[:-1]), kind
    if kind == "month_day_slash":
        m_s, d_s = raw.split("/", 1)
        m_i, d_i = int(m_s), int(d_s)
        if not _is_valid_calendar_date(2024, m_i, d_i):
            return raw, "invalid_date_preserved"
        return f"{int_to_zh(m_i, prefer_liang=False)}月{int_to_zh(d_i, prefer_liang=False)}日", kind
    if kind == "fraction":
        num_s, den_s = raw.split("/", 1)
        neg = num_s.startswith("-")
        num_abs = num_s[1:] if neg else num_s
        prefix = "负" if neg else ""
        return (
            f"{prefix}{int_to_zh(int(den_s), prefer_liang=False)}分之{int_to_zh(int(num_abs), prefer_liang=False)}",
            kind,
        )
    if kind == "unit_symbol":
        return _UNIT_SYMBOL_MAP[raw], kind
    return number_to_zh(raw), kind


def _is_excluded_by_context(full_text: str, start: int, end: int, ov: PronOverride) -> bool:
    if not ov.exclude_contexts:
        return False
    max_ctx_len = max(len(ctx) for ctx in ov.exclude_contexts)
    win_start = max(0, start - max_ctx_len)
    win_end = min(len(full_text), end + max_ctx_len)
    window = full_text[win_start:win_end]
    for ctx in ov.exclude_contexts:
        search_from = 0
        while True:
            rel = window.find(ctx, search_from)
            if rel == -1:
                break
            c_start = win_start + rel
            c_end = c_start + len(ctx)
            if c_start < end and c_end > start:
                return True
            search_from = rel + 1
    return False


def _split_plain_by_lexicon(
    text: str,
    lexicon: Dict[str, PronOverride],
    lex_pattern: Optional[re.Pattern[str]],
) -> List[Tuple[str, str, str, Optional[PronOverride]]]:
    if not text:
        return []
    if lex_pattern is None:
        return [(text, text, "plain", None)]
    out: List[Tuple[str, str, str, Optional[PronOverride]]] = []
    pos = 0
    for m in lex_pattern.finditer(text):
        word = m.group(0)
        ov = lexicon[word]
        if _is_excluded_by_context(text, m.start(), m.end(), ov):
            continue
        if m.start() > pos:
            chunk = text[pos : m.start()]
            out.append((chunk, chunk, "plain", None))
        out.append((word, word, "pron_lexicon", ov))
        pos = m.end()
    if pos < len(text):
        chunk = text[pos:]
        out.append((chunk, chunk, "plain", None))
    return out


def _expand_plain_segment_to_pieces(
    segment: str,
    beat_id: str,
    lexicon: Dict[str, PronOverride],
    lex_pattern: Optional[re.Pattern[str]],
    changes: List[TNChange],
) -> List[Tuple[str, str, str, Optional[PronOverride]]]:
    pieces: List[Tuple[str, str, str, Optional[PronOverride]]] = []
    pos = 0
    for m in _TN_TOKEN_RE.finditer(segment):
        if m.start() > pos:
            pieces.extend(_split_plain_by_lexicon(segment[pos : m.start()], lexicon, lex_pattern))
        prefix_ctx = segment[max(0, m.start() - 6) : m.start()]
        expanded, rule = _expand_single_tn_match(m, prefix_ctx=prefix_ctx)
        raw = m.group(0)
        if rule not in ("ascii_tech_preserved", "ip_or_semver_preserved", "invalid_date_preserved"):
            changes.append(TNChange(beat_id=beat_id, original=raw, expanded=expanded, rule=rule))
        pieces.append((raw, expanded, rule, None))
        pos = m.end()
    if pos < len(segment):
        pieces.extend(_split_plain_by_lexicon(segment[pos:], lexicon, lex_pattern))
    return pieces


def compile_beat_text(
    raw_text: str,
    *,
    chapter_id: str,
    beat_id: str,
    lexicon: Optional[Dict[str, PronOverride]] = None,
) -> CompiledBeatScript:
    """Compile raw beat script into contiguous TextSpans, display, spoken & pron_overrides."""
    norm_raw = normalize_fullwidth_alnum(raw_text)
    lexicon = lexicon or {}
    lex_pattern = (
        re.compile("|".join(re.escape(k) for k in sorted(lexicon.keys(), key=len, reverse=True)))
        if lexicon
        else None
    )

    raw_pieces: List[Tuple[str, str, str, Optional[PronOverride]]] = []
    changes: List[TNChange] = []

    cursor = 0
    for match in _INLINE_TAG_RE.finditer(norm_raw):
        plain = norm_raw[cursor : match.start()]
        if "{{" in plain or "}}" in plain:
            raise ValueError(f"Malformed or unclosed inline tag in beat {beat_id!r}: {plain!r}")
        if plain:
            raw_pieces.extend(
                _expand_plain_segment_to_pieces(plain, beat_id, lexicon, lex_pattern, changes)
            )

        tag_kind = match.group(1)
        raw_tag = match.group(0)
        if "\n" in raw_tag or "\r" in raw_tag:
            raise ValueError(f"Inline tag must not contain newlines in beat {beat_id!r}: {raw_tag!r}")
        left = match.group(2).strip()
        right = match.group(3).strip()
        third = match.group(4).strip() if match.group(4) is not None else None

        if not left or not right:
            raise ValueError(
                f"Empty field in inline tag {{{{{tag_kind}:...}}}} in beat {beat_id!r}: {raw_tag!r}"
            )

        if tag_kind == "say":
            if third is not None:
                raise ValueError(
                    f"Invalid {{{{say:...}}}} tag with extra '|' in beat {beat_id!r}: {raw_tag!r}"
                )
            raw_pieces.append((left, right, "say_override", None))
            changes.append(
                TNChange(beat_id=beat_id, original=left, expanded=right, rule="say_override")
            )
        elif tag_kind == "pron":
            syllables = tuple(_normalize_syllable(s) for s in right.split() if s.strip())
            if third is not None:
                if not third:
                    raise ValueError(
                        f"Empty homophone fallback in {{{{pron:...}}}} in beat {beat_id!r}: {raw_tag!r}"
                    )
                fallback = third
            elif left in lexicon and lexicon[left].syllables == syllables:
                fallback = lexicon[left].homophone_fallback
            else:
                fallback = None
            override = PronOverride(
                target=left,
                syllables=syllables,
                source="inline",
                homophone_fallback=fallback,
            )
            raw_pieces.append((left, left, "pron_inline", override))
        cursor = match.end()

    tail = norm_raw[cursor:]
    if "{{" in tail or "}}" in tail:
        raise ValueError(f"Malformed or unclosed inline tag in beat {beat_id!r}: {tail!r}")
    if tail:
        raw_pieces.extend(
            _expand_plain_segment_to_pieces(tail, beat_id, lexicon, lex_pattern, changes)
        )

    spans: List[TextSpan] = []
    display_parts: List[str] = []
    spoken_parts: List[str] = []
    active_prons: List[PronOverride] = []
    disp_off = 0
    spok_off = 0

    for idx, (d_txt, s_txt, rule, pron_ov) in enumerate(raw_pieces):
        span = TextSpan(
            span_id=f"{beat_id}_s{idx:03d}",
            beat_id=beat_id,
            display_text=d_txt,
            spoken_text=s_txt,
            rule=rule,
            display_start=disp_off,
            display_end=disp_off + len(d_txt),
            spoken_start=spok_off,
            spoken_end=spok_off + len(s_txt),
            pron_override=pron_ov,
        )
        spans.append(span)
        display_parts.append(d_txt)
        spoken_parts.append(s_txt)
        disp_off += len(d_txt)
        spok_off += len(s_txt)
        if pron_ov is not None:
            active_prons.append(pron_ov)

    return CompiledBeatScript(
        chapter_id=chapter_id,
        beat_id=beat_id,
        raw_text=raw_text,
        display="".join(display_parts),
        spoken="".join(spoken_parts),
        spans=spans,
        pron_overrides=active_prons,
        tn_changes=changes,
    )


def detect_review_polyphones(
    compiled_beats: Iterable[CompiledBeatScript],
) -> List[str]:
    """Layer-3 heteronym review detector (`pypinyin` if installed, else curated watchlist).

    Flags multi-reading Han characters per Beat occurring outside explicit `pron_inline` /
    `pron_lexicon` / `say_override` spans so creators can spot potential misreadings.
    """
    try:
        from pypinyin import Style, pinyin  # type: ignore

        has_pypinyin = True
    except ImportError:
        has_pypinyin = False

    found: List[str] = []
    for beat in compiled_beats:
        seen_in_beat: Set[str] = set()
        for sp in beat.spans:
            if sp.rule in ("pron_inline", "pron_lexicon", "say_override"):
                continue
            for ch in sp.display_text:
                if not _is_cjk_char(ch):
                    continue
                if ch in seen_in_beat:
                    continue
                is_poly = False
                if has_pypinyin:
                    readings = pinyin(ch, style=Style.TONE3, heteronym=True)
                    if readings and len(set(readings[0])) > 1:
                        is_poly = True
                else:
                    is_poly = ch in _FALLBACK_REVIEW_HETERONYMS
                if is_poly:
                    seen_in_beat.add(ch)
                    found.append(f"{beat.chapter_id}/{beat.beat_id}:{ch}")
    return found


def _escape_md_cell(text: str) -> str:
    return text.replace("\\", "\\\\").replace("|", "\\|").replace("\r\n", " ").replace("\n", " ").replace("\r", " ")


def format_tn_summary(beats: List[CompiledBeatScript]) -> str:
    """Format a concise 3-second human-auditable TN expansion summary table."""
    rows: List[str] = ["| Chapter/Beat | 原文 | 口播展开 (spoken) | 规则 |", "| --- | --- | --- | --- |"]
    for beat in beats:
        for ch in beat.tn_changes:
            rows.append(
                f"| {_escape_md_cell(beat.chapter_id)}/{_escape_md_cell(ch.beat_id)} "
                f"| {_escape_md_cell(ch.original)} | {_escape_md_cell(ch.expanded)} "
                f"| {_escape_md_cell(ch.rule)} |"
            )
    if len(rows) == 2:
        return "(无自动 TN 展开或 {{say:...}} 覆写)"
    return "\n".join(rows)
