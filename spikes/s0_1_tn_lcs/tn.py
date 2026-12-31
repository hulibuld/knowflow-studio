"""Deterministic Chinese Text Normalization (TN), Span builder & inline override parser.

Supports:
- Surgical fullwidth ASCII normalization (２０２５年 -> 2025年, ＧＰＴ-４ -> GPT-4) without
  corrupting Chinese punctuation (，。！？；：「」).
- {{say:display|spoken}} explicit spoken override
- {{pron:target|syl1 syl2}} or {{pron:target|syl1 syl2|homophone_fallback}}
  explicit polyphone override (span-scoped, highest priority; never leaks to untagged occurrences)
- Context-aware lexicon polyphone matching (lexicon/polyphones.yaml with overlap-checked exclude_contexts)
- Deterministic TN for BCE years & BCE year ranges (公元前221-前206年), 3-digit & 4-digit AD
  historical years (755年 -> 七五五年, 2025年 -> 二零二五年), duration-context years
  (统治了276年 -> 两百七十六年, 历时150年 -> 一百五十年, 距今1000年 -> 一千年),
  slash/dash ISO dates (2025-03-01, 2025/03/01, 03/01), year/percent/number ranges supporting
  double Chinese em-dash (——), [-–—~～], comma-grouped bounds (1,000-2,000), and signed bounds
  (+15%, -10~-5%), preserved ASCII tech/protocol/version identifiers (GPT-4o, Qwen3-0.6B, UTF-8,
  HTTP/1.1, 192.168.1.1, 1.2.3) without swallowing trailing %, common scientific units
  (℃/℉/km²/m²/㎡), percentages, fractions (non-zero denominator), leading-dot decimals (.5 -> 零点五),
  leading-zero codes (007), comma-grouped numbers, and cardinals up to 10^15+.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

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
_NUM_CORE = r"(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"
_AD_YEAR_NUM = r"(?:1[0-9]{3}|2[0-9]{3}|[1-9][0-9]{2})"

_DURATION_PREFIX_RE = re.compile(
    r"(?:历时|长达|统治了|统治|持续了|持续|延续了|延续|距今|超过|不到|约有|约|近|将近|共|已有|"
    r"用了|花了|历经|足足|整整|经过|相隔|间隔约|间隔|前后|多达)$"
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

# Order is critical: more specific patterns before generic numbers.
_TN_TOKEN_RE = re.compile(
    rf"(?P<bce_year_range>公元前[1-9]\d{{0,3}}年?{_RANGE_SEP}(?:公元前|前)?[1-9]\d{{0,3}}年)"
    r"|(?P<bce_year>公元前[1-9]\d{0,3}年)"
    r"|(?P<date_slash>(?<!\d)(?:1[0-9]{3}|2[0-9]{3})/(?:0?[1-9]|1[0-2])(?:/(?:0?[1-9]|[12][0-9]|3[01]))?(?!\d))"
    r"|(?P<date_dash>(?<!\d)(?:1[0-9]{3}|2[0-9]{3})-(?:(?:0?[1-9]|1[0-2])-(?:0?[1-9]|[12][0-9]|3[01])|(?:0[1-9]|1[0-2]))(?![\d-]))"
    rf"|(?P<year_range>(?<!\d){_AD_YEAR_NUM}(?:年{_RANGE_SEP}{_AD_YEAR_NUM}(?:年|(?!\d))|{_RANGE_SEP}{_AD_YEAR_NUM}年))"
    rf"|(?P<year>(?<!\d){_AD_YEAR_NUM}年)"
    r"|(?P<ip_or_semver>(?<!\d)\d+(?:\.\d+){2,}(?!\d))"
    r"|(?P<unit_symbol>(?<![A-Za-z])(?:km/h|m/s|km²|m²|m³)(?![A-Za-z0-9/])|㎡|℃|℉)"
    r"|(?P<ascii_tech>(?<![A-Za-z0-9])[A-Za-z][A-Za-z0-9]*(?:[-./][A-Za-z0-9]+)+(?![A-Za-z0-9%]|\.\d+%))"
    rf"|(?P<percent_range>(?:(?<![\d%.=])[+-]|(?<![\dA-Za-z%.=])){_NUM_CORE}%?{_RANGE_SEP}[+-]?{_NUM_CORE}%)"
    rf"|(?P<num_range>(?<![\dA-Za-z%.=])[+-]?{_NUM_CORE}{_RANGE_SEP}[+-]?{_NUM_CORE}(?![\d%=—–~～-]))"
    rf"|(?P<percent>(?:(?<![\d%.])[+-]|(?<![\dA-Za-z%.])){_NUM_CORE}%)"
    r"|(?P<month_day_slash>(?<![\d/])(?:0[1-9]|1[0-2])/(?:0[1-9]|[12][0-9]|3[01])(?![\d/]))"
    r"|(?P<fraction>(?<![\dA-Za-z/%.])-?\d+/[1-9]\d*(?![\d/]))"
    rf"|(?P<number>(?<![\dA-Za-z%.])[+-]?(?:{_NUM_CORE}|\.\d+))"
)


def normalize_fullwidth_alnum(text: str) -> str:
    """Normalize fullwidth ASCII digits/letters/math symbols while preserving Chinese punctuation."""
    return text.translate(_FW_TABLE)


def _normalize_syllable(raw: str) -> str:
    return raw.strip().lower().replace("ü", "v").replace("u:", "v")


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


@dataclass(frozen=True)
class TNChange:
    """Record of a single TN expansion or manual {{say:...}} override."""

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


def load_polyphone_lexicon(path: Path) -> Dict[str, PronOverride]:
    """Load polyphones.yaml via PyYAML or minimal fallback parser."""
    try:
        import yaml  # type: ignore

        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        entries = data.get("entries", [])
    except ImportError:
        entries = _parse_simple_lexicon_yaml(path.read_text(encoding="utf-8"))

    lexicon: Dict[str, PronOverride] = {}
    for item in entries:
        target = str(item["target"])
        syllables = tuple(str(s).strip() for s in item["syllables"])
        fallback = item.get("homophone_fallback")
        excl = tuple(str(c) for c in (item.get("exclude_contexts") or []))
        lexicon[target] = PronOverride(
            target=target,
            syllables=syllables,
            source="lexicon",
            homophone_fallback=str(fallback) if fallback else None,
            exclude_contexts=excl,
        )
    return lexicon


def _parse_simple_lexicon_yaml(text: str) -> List[Dict[str, object]]:
    """Minimal fallback parser for lexicon/polyphones.yaml when PyYAML is absent."""
    entries: List[Dict[str, object]] = []
    cur: Optional[Dict[str, object]] = None
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or line == "entries:":
            continue
        if line.startswith("- target:"):
            if cur:
                entries.append(cur)
            cur = {"target": line.split(":", 1)[1].strip().strip('"').strip("'")}
        elif cur is not None and ":" in line:
            k, v = line.split(":", 1)
            k = k.strip()
            v = v.strip()
            if k in ("syllables", "exclude_contexts"):
                inner = v.strip("[]")
                cur[k] = [s.strip().strip('"').strip("'") for s in inner.split(",") if s.strip()]
            else:
                cur[k] = v.strip('"').strip("'")
    if cur:
        entries.append(cur)
    return entries


def digits_to_zh(num_str: str) -> str:
    """Convert each digit 0-9 literally (e.g., '2025' -> '二零二五')."""
    return "".join(_DIGITS[int(ch)] for ch in num_str)


def _int_section_to_zh(
    n: int,
    *,
    use_liang: bool = True,
    is_leading_section: bool = True,
) -> str:
    """Convert 0 <= n < 10000 to Chinese cardinal text."""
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


def _format_ad_year(digits: str) -> str:
    """Format 3-digit or 4-digit AD year; round 3-digit hundreds (100年..900年) read as duration."""
    if len(digits) == 3 and digits.endswith("00"):
        return f"{int_to_zh(int(digits))}年"
    return f"{digits_to_zh(digits)}年"


def _expand_single_tn_match(match: re.Match[str], *, prefix_ctx: str = "") -> Tuple[str, str]:
    raw = match.group(0)
    kind = match.lastgroup or "number"
    if kind == "bce_year_range":
        left_raw, right_raw = re.split(_RANGE_SEP, raw, maxsplit=1)
        left_has_nian = left_raw.endswith("年")
        y1 = left_raw[3:-1] if left_has_nian else left_raw[3:]
        s1 = f"公元前{digits_to_zh(y1)}" + ("年" if left_has_nian else "")
        if right_raw.startswith("公元前"):
            r_prefix, y2 = "公元前", right_raw[3:-1]
        elif right_raw.startswith("前"):
            r_prefix, y2 = "前", right_raw[1:-1]
        else:
            r_prefix, y2 = "", right_raw[:-1]
        s2 = f"{r_prefix}{digits_to_zh(y2)}年"
        return f"{s1}到{s2}", kind
    if kind == "bce_year":
        digits = raw[3:-1]
        return f"公元前{digits_to_zh(digits)}年", kind
    if kind == "date_slash":
        parts = raw.split("/")
        year_s = digits_to_zh(parts[0])
        month_s = int_to_zh(int(parts[1]), prefer_liang=False)
        if len(parts) == 3:
            day_s = int_to_zh(int(parts[2]), prefer_liang=False)
            return f"{year_s}年{month_s}月{day_s}日", kind
        return f"{year_s}年{month_s}月", kind
    if kind == "date_dash":
        parts = raw.split("-")
        year_s = digits_to_zh(parts[0])
        month_s = int_to_zh(int(parts[1]), prefer_liang=False)
        if len(parts) == 3:
            day_s = int_to_zh(int(parts[2]), prefer_liang=False)
            return f"{year_s}年{month_s}月{day_s}日", kind
        return f"{year_s}年{month_s}月", kind
    if kind == "year_range":
        left_raw, right_raw = re.split(_RANGE_SEP, raw, maxsplit=1)
        left_has_nian = left_raw.endswith("年")
        right_has_nian = right_raw.endswith("年")
        y1 = left_raw[:-1] if left_has_nian else left_raw
        y2 = right_raw[:-1] if right_has_nian else right_raw
        s1 = _format_ad_year(y1) if left_has_nian else digits_to_zh(y1)
        s2 = _format_ad_year(y2) if right_has_nian else digits_to_zh(y2)
        return f"{s1}到{s2}", kind
    if kind == "year":
        digits = raw[:-1]
        if prefix_ctx and prefix_ctx.endswith("公元"):
            return f"{digits_to_zh(digits)}年", kind
        if prefix_ctx and _DURATION_PREFIX_RE.search(prefix_ctx):
            return f"{int_to_zh(int(digits))}年", "duration_year"
        return _format_ad_year(digits), kind
    if kind == "ip_or_semver":
        return raw, "ip_or_semver_preserved"
    if kind == "ascii_tech":
        # Preserve cohesive ASCII tech/model/protocol names (GPT-4o, Qwen3-0.6B, UTF-8, HTTP/1.1)
        return raw, "ascii_tech_preserved"
    if kind == "percent_range":
        m_pr = re.match(rf"^([+-]?{_NUM_CORE})(%?)({_RANGE_SEP})([+-]?{_NUM_CORE})%$", raw)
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
        return f"{int_to_zh(int(m_s), prefer_liang=False)}月{int_to_zh(int(d_s), prefer_liang=False)}日", kind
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
    """Return True only when an exclude_context actually overlaps [start, end)."""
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
    """Split a plain-text chunk into (display, spoken, rule, pron_override) tuples with context guard."""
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
    """Expand a plain segment into ordered (display, spoken, rule, pron_override) pieces."""
    pieces: List[Tuple[str, str, str, Optional[PronOverride]]] = []
    pos = 0
    for m in _TN_TOKEN_RE.finditer(segment):
        if m.start() > pos:
            pieces.extend(_split_plain_by_lexicon(segment[pos : m.start()], lexicon, lex_pattern))
        prefix_ctx = segment[max(0, m.start() - 6) : m.start()]
        expanded, rule = _expand_single_tn_match(m, prefix_ctx=prefix_ctx)
        raw = m.group(0)
        if rule not in ("ascii_tech_preserved", "ip_or_semver_preserved"):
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
        left = match.group(2).strip()
        right = match.group(3).strip()
        third = match.group(4).strip() if match.group(4) is not None else None

        if not left or not right:
            raise ValueError(
                f"Empty field in inline tag {{{{{tag_kind}:...}}}} in beat {beat_id!r}: {match.group(0)!r}"
            )

        if tag_kind == "say":
            if third is not None:
                raise ValueError(
                    f"Invalid {{{{say:...}}}} tag with extra '|' in beat {beat_id!r}: {match.group(0)!r}"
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
                        f"Empty homophone fallback in {{{{pron:...}}}} in beat {beat_id!r}: {match.group(0)!r}"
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


def format_tn_summary(beats: List[CompiledBeatScript]) -> str:
    """Format a concise 3-second human-auditable TN expansion summary table."""
    rows: List[str] = ["| Beat | 原文 | 口播展开 (spoken) | 规则 |", "| --- | --- | --- | --- |"]
    for beat in beats:
        for ch in beat.tn_changes:
            rows.append(f"| {ch.beat_id} | {ch.original} | {ch.expanded} | {ch.rule} |")
    if len(rows) == 2:
        return "(无自动 TN 展开或 {{say:...}} 覆写)"
    return "\n".join(rows)
