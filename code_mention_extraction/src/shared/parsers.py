from __future__ import annotations

from dataclasses import dataclass, field
import keyword
import re
from typing import Any, Iterable

from shared.mention_contract import is_valid_software_locator_surface
from shared.rules import (
    JAVA_NON_IDENTIFIER_TOKENS,
    JAVA_RESERVED_KEYWORDS,
    SUPPORTED_CODE_LANGUAGES,
    TREE_SITTER_MODULE_NAMES,
)


TREE_SITTER_PARSERS: dict[str, Any | None] = {}


@dataclass
class Segment:
    kind: str
    text: str
    start_line: int
    end_line: int


@dataclass
class CodeMentionBag:
    file_names: set[str] = field(default_factory=set)
    class_names: set[str] = field(default_factory=set)
    path_names: set[str] = field(default_factory=set)
    method_names: set[str] = field(default_factory=set)
    variable_names: set[str] = field(default_factory=set)

    def add(self, key: str, value: str | None) -> None:
        if value:
            self.__dict__[key].add(value)

    def to_dict(self) -> dict[str, list[str]]:
        return {
            "file_names": sorted(self.file_names),
            "path_names": sorted(self.path_names),
            "class_names": sorted(self.class_names),
            "method_names": sorted(self.method_names),
            "variable_names": sorted(self.variable_names),
        }


# StackTraceElement.toString()/Throwable.printStackTrace() frame shape.  The
# optional slash prefixes are the standard Java 9+ class-loader/module fields;
# they are validation context and are not emitted as source entities.
_JAVA_IDENTIFIER_PATTERN = r"(?:[^\W\d]|[$_])(?:\w|[$])*"
_JAVA_QUALIFIED_NAME_PATTERN = (
    rf"{_JAVA_IDENTIFIER_PATTERN}(?:\.{_JAVA_IDENTIFIER_PATTERN})*"
)

JAVA_STACK_FRAME_RE = re.compile(
    # Throwable.printStackTrace() contributes ``at``; a serialized
    # StackTraceElement.toString() occurrence does not.  A single bracketed
    # transport-channel decoration is ignored before either production.
    r"^[ \t]*(?:\[[^\]\r\n]+\][ \t]+)?(?P<at>at[ \t]+)?"
    r"(?:(?:[^/\s]+/){0,2})"
    rf"(?P<owner>{_JAVA_QUALIFIED_NAME_PATTERN})\."
    rf"(?P<method><init>|<clinit>|{_JAVA_IDENTIFIER_PATTERN})"
    # Plain-text transports may wrap exactly between the callable and source
    # location; captures still refer to the original, replayable characters.
    r"(?:[ \t]*\r?\n[ \t]*)?"
    r"\((?P<location>Native Method|Unknown Source|"
    r"(?P<file>[^():\r\n]+)(?::(?P<line>\d+))?)\)"
    # Log4j ExtendedStackTraceElement appends an ExtendedClassInfo production.
    # It is validation context; only its formally delimited artifact slot is
    # eligible for publication below.
    r"(?:[ \t]+(?P<extension>~?\[[^\]\r\n]+\]))?[ \t]*\r?$",
    re.MULTILINE,
)

LOG4J_ARTIFACT_SLOT_RE = re.compile(
    r"^~?\[(?:[^\]\r\n/\\]+[/\\])*"
    r"(?P<artifact>[A-Za-z0-9_$][A-Za-z0-9_$.-]*\.jar)"
    r"(?::[^\]\r\n]*)?\]$",
    re.IGNORECASE,
)

# JVMS 4.3 field and method descriptors.  Unqualified names exclude exactly
# the delimiter characters forbidden by the class-file grammar.
_JVMS_NAME_PART_PATTERN = r"[^.;\[/\s]+"
_JVMS_OBJECT_DESCRIPTOR_PATTERN = (
    rf"L{_JVMS_NAME_PART_PATTERN}(?:/{_JVMS_NAME_PART_PATTERN})*;"
)
_JVMS_NON_ARRAY_FIELD_PATTERN = rf"(?:[BCDFIJSZ]|{_JVMS_OBJECT_DESCRIPTOR_PATTERN})"
_JVMS_FIELD_DESCRIPTOR_PATTERN = (
    rf"(?:{_JVMS_NON_ARRAY_FIELD_PATTERN}|\[+{_JVMS_NON_ARRAY_FIELD_PATTERN})"
)
_JVMS_METHOD_DESCRIPTOR_PATTERN = (
    rf"\((?:{_JVMS_FIELD_DESCRIPTOR_PATTERN})*\)"
    rf"(?:V|{_JVMS_FIELD_DESCRIPTOR_PATTERN})"
)

JAVA_DESCRIPTOR_STACK_FRAME_RE = re.compile(
    r"^[ \t]*(?:\[[^\]\r\n]+\][ \t]+)?(?P<at>at[ \t]+)?"
    r"(?:(?:[^/\s]+/){0,2})"
    rf"(?P<owner>{_JAVA_QUALIFIED_NAME_PATTERN})\."
    rf"(?P<method><init>|<clinit>|{_JAVA_IDENTIFIER_PATTERN})"
    rf"(?P<descriptor>{_JVMS_METHOD_DESCRIPTOR_PATTERN})"
    r"(?:[ \t]*\r?\n[ \t]*)?"
    r"\((?P<location>Native Method|Unknown Source|"
    r"(?P<file>[^():\r\n]+)(?::(?P<line>\d+))?)\)"
    r"(?:[ \t]+(?P<extension>~?\[[^\]\r\n]+\]))?[ \t]*\r?$",
    re.MULTILINE,
)

JVMS_OBJECT_DESCRIPTOR_RE = re.compile(
    rf"L(?:(?P<package>{_JVMS_NAME_PART_PATTERN}(?:/{_JVMS_NAME_PART_PATTERN})*)/)?"
    rf"(?P<class>{_JVMS_NAME_PART_PATTERN});"
)
JVMS_OBJECT_DESCRIPTOR_OCCURRENCE_RE = re.compile(
    r"(?:(?<=^)|(?<=[(\[;BCDFIJSZ)]))"
    rf"L(?:(?P<package>{_JVMS_NAME_PART_PATTERN}(?:/{_JVMS_NAME_PART_PATTERN})*)/)?"
    rf"(?P<class>{_JVMS_NAME_PART_PATTERN});",
    re.MULTILINE,
)

# VM diagnostics may render a backtrace row as an internal class name,
# callable, and complete method descriptor without a source-file location.
JVMS_DIAGNOSTIC_FRAME_RE = re.compile(
    r"^[ \t]*"
    rf"(?P<owner>{_JVMS_NAME_PART_PATTERN}(?:/{_JVMS_NAME_PART_PATTERN})*)\."
    rf"(?P<method><init>|<clinit>|{_JVMS_NAME_PART_PATTERN})"
    rf"(?P<descriptor>{_JVMS_METHOD_DESCRIPTOR_PATTERN})[ \t]*\r?$",
    re.MULTILINE,
)

# Throwable.printStackTrace() begins with Throwable.toString() immediately
# followed by the first frame.  Position supplies the semantic role; no
# Exception/Error name suffix or project vocabulary is consulted.
JAVA_THROWABLE_HEADER_RE = re.compile(
    # The default uncaught-exception handler prefixes Throwable.toString()
    # with ``Exception in thread \"...\"``.  The prefix is transport
    # context; only the throwable class slot is published.
    r'^(?:Exception in thread "[^"\r\n]*"[ \t]+)?'
    rf"(?P<class>{_JAVA_QUALIFIED_NAME_PATTERN})"
    r"(?:[ \t]*:[^\r\n]*)?[ \t]*\r?$",
    re.MULTILINE,
)

# Throwable.printStackTrace() defines this causal header.  It can contribute a
# class occurrence inside an accepted trace block, but is not by itself a
# complete frame and therefore never validates a stack-trace candidate.
JAVA_CAUSED_BY_RE = re.compile(
    r"^[ \t]*Caused by:[ \t]+"
    rf"(?P<class>{_JAVA_QUALIFIED_NAME_PATTERN})"
    r"(?=[ \t]*(?::|$))",
    re.MULTILINE,
)

# Throwable.printStackTrace() prefixes a suppressed throwable with this
# standard marker.  It contributes mentions only when a complete frame
# independently validates the surrounding trace candidate.
JAVA_SUPPRESSED_RE = re.compile(
    r"^[ \t]*Suppressed:[ \t]+"
    rf"(?P<class>{_JAVA_QUALIFIED_NAME_PATTERN})"
    r"(?=[ \t]*(?::|$))",
    re.MULTILINE,
)

# traceback.FrameSummary formatting from Python's standard library.
_PYTHON_TRACE_FRAME_MARGIN = r"[ \t]*(?:\|[ \t]*)*"
_PYTHON_EXCEPTION_FOOTER_MARGIN = r"(?:[ \t]*\|[ \t]*)*"

PYTHON_TRACEBACK_FRAME_RE = re.compile(
    rf'^{_PYTHON_TRACE_FRAME_MARGIN}File "(?P<file>[^"\r\n]+)", line (?P<line>\d+)'
    r'(?:, in (?P<method>[^\r\n]+?))?[ \t]*\r?$',
    re.MULTILINE,
)

_PYTHON_IDENTIFIER_PATTERN = r"(?:[^\W\d]|_)(?:\w)*"
_PYTHON_QUALIFIED_NAME_PATTERN = (
    rf"{_PYTHON_IDENTIFIER_PATTERN}(?:\.{_PYTHON_IDENTIFIER_PATTERN})*"
)
PYTHON_EXCEPTION_FOOTER_RE = re.compile(
    rf"^{_PYTHON_EXCEPTION_FOOTER_MARGIN}(?P<class>{_PYTHON_QUALIFIED_NAME_PATTERN})"
    r"(?:[ \t]*:[^\r\n]*)?[ \t]*\r?$",
    re.MULTILINE,
)

# warnings.formatwarning() is a Python-standard runtime rendering:
# ``filename:lineno: Category: message``.  Category.__name__ is a single
# identifier; no exception-name vocabulary or suffix heuristic is involved.
PYTHON_WARNING_RE = re.compile(
    rf"^(?P<file>[^\r\n]+?):(?P<line>\d+):[ \t]+"
    rf"(?P<class>{_PYTHON_IDENTIFIER_PATTERN}):[^\r\n]*\r?$",
    re.MULTILINE,
)

# Public IPython traceback renderings.  A frame header is not enough on its
# own: it validates a segment only when followed by at least one rendered
# source row that the Python grammar can parse.
IPYTHON_LEGACY_FRAME_RE = re.compile(
    r"^[ \t]*(?P<file>(?:~[/\\]|/|<)[^\r\n]*?)[ \t]+in[ \t]+"
    r"(?P<method><[^>]+>|[A-Za-z_]\w*)"
    r"(?:\([^\r\n]*\))?[ \t]*\r?$",
    re.MULTILINE,
)
IPYTHON_MODERN_FRAME_RE = re.compile(
    r"^[ \t]*(?:"
    r"Cell[ \t]+In\[[^\]\r\n]+\],[ \t]*line[ \t]+\d+"
    r"(?:,[ \t]*in[ \t]+[^\r\n]+)?"
    r"|File[ \t]+[^\r\n,]+:\d+,[ \t]*in[ \t]+[^\r\n]+"
    r")[ \t]*\r?$",
    re.MULTILINE,
)
IPYTHON_SOURCE_ROW_RE = re.compile(
    r"^[ \t]*(?:-+>[ \t]*)?(?P<line>\d+)"
    # IPython uses one separator column after the rendered line number; any
    # remaining whitespace is source indentation and must be preserved.
    r"(?:[ \t](?P<code>.*?))?[ \t]*\r?$"
)


def canonicalize_language(language: str) -> str:
    value = language.strip().lower()
    if value not in SUPPORTED_CODE_LANGUAGES:
        raise ValueError(f"unsupported language: {language!r}")
    return value


def is_java_identifier(value: str) -> bool:
    return bool(
        value
        and value not in JAVA_RESERVED_KEYWORDS
        and (value[0] == "$" or value[0] == "_" or value[0].isalpha())
        and all(character in {"$", "_"} or character.isalnum() for character in value)
    )


def line_start_offsets(text: str) -> list[int]:
    offsets = [0]
    offsets.extend(index + 1 for index, character in enumerate(text) if character == "\n")
    return offsets


def _mention(
    text: str,
    start: int,
    end: int,
    mention_type: str,
    *,
    extractor: str,
    structural_evidence: str | None = None,
) -> dict[str, Any]:
    surface = text[start:end]
    item: dict[str, Any] = {
        "start_char": start,
        "end_char": end,
        "mention_type": mention_type,
        "raw_text": surface,
        "normalized_text": surface,
        "selected_text": surface,
        "extractor": extractor,
    }
    if structural_evidence:
        item["structural_evidence"] = structural_evidence
    return item


def dedupe_located_code_mentions(mentions: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_key: dict[tuple[int, int, str], dict[str, Any]] = {}
    for mention in mentions:
        key = (
            int(mention["start_char"]),
            int(mention["end_char"]),
            str(mention["mention_type"]),
        )
        by_key.setdefault(key, mention)
    return sorted(
        by_key.values(),
        key=lambda item: (item["start_char"], item["end_char"], item["mention_type"]),
    )


def _values_from_mentions(mentions: Iterable[dict[str, Any]]) -> dict[str, list[str]]:
    bag = CodeMentionBag()
    keys = {
        "file": "file_names",
        "class": "class_names",
        "path": "path_names",
        "package": "path_names",
        "module": "path_names",
        "method": "method_names",
        "variable": "variable_names",
        "identifier": "variable_names",
    }
    for mention in mentions:
        key = keys.get(str(mention.get("mention_type")))
        if key:
            bag.add(key, str(mention.get("normalized_text") or mention.get("raw_text") or ""))
    return bag.to_dict()


def _qualified_class_mentions(
    text: str,
    start: int,
    end: int,
    *,
    extractor: str,
    evidence: str,
    qualifier_type: str = "package",
) -> list[dict[str, Any]]:
    surface = text[start:end]
    qualifier, separator, class_name = surface.rpartition(".")
    mentions: list[dict[str, Any]] = []
    if separator and qualifier:
        mentions.append(
            _mention(
                text,
                start,
                start + len(qualifier),
                qualifier_type,
                extractor=extractor,
                structural_evidence=evidence,
            )
        )
    class_start = end - len(class_name if separator else surface)
    mentions.append(
        _mention(
            text,
            class_start,
            end,
            "class",
            extractor=extractor,
            structural_evidence=evidence,
        )
    )
    return mentions


def _next_physical_line_bounds(text: str, offset: int) -> tuple[int, int] | None:
    """Return the visible bounds of the physical line after ``offset``."""

    if offset < 0 or offset >= len(text):
        return None
    if text.startswith("\r\n", offset):
        start = offset + 2
    elif text[offset] == "\n":
        start = offset + 1
    else:
        return None
    newline = text.find("\n", start)
    end = len(text) if newline < 0 else newline
    if end > start and text[end - 1] == "\r":
        end -= 1
    return start, end


def _complete_python_prefix_candidates(source: str) -> list[str]:
    """Return strictly shorter prefixes for renderer-truncated source rows."""

    prefixes: list[str] = []
    triple_quote = re.search(r'(?:"""|\'\'\')', source)
    if triple_quote:
        prefix = source[: triple_quote.start()].rstrip()
        if prefix.endswith("="):
            prefix = prefix[:-1].rstrip()
        if prefix:
            prefixes.append(prefix)
    prefix = source.rstrip()
    while prefix and prefix[-1] in "([{,=":
        prefix = prefix[:-1].rstrip()
        if prefix:
            prefixes.append(prefix)
    return list(dict.fromkeys(item for item in prefixes if len(item) < len(source)))


def _parse_rendered_python_rows(
    text: str,
    rows: list[tuple[str, int]],
    *,
    evidence: str,
) -> tuple[list[dict[str, Any]], bool]:
    """Parse rendered source rows while retaining their original offsets.

    A renderer may show an indented excerpt or split one statement across
    several numbered rows.  We therefore parse maximal complete prefixes with
    the Python grammar.  Rows that cannot participate in any complete syntax
    tree publish nothing; there is no token or vocabulary fallback.
    """

    remaining = list(rows)
    mentions: list[dict[str, Any]] = []
    parsed_any = False
    while remaining:
        accepted_count = 0
        for count in range(len(remaining), 0, -1):
            candidate_rows = remaining[:count]
            nonblank_indents = [
                len(row) - len(row.lstrip(" \t"))
                for row, _start in candidate_rows
                if row.strip(" \t")
            ]
            common_indent = min(nonblank_indents, default=0)
            normalized_rows = [
                row[common_indent:] if row.strip(" \t") else ""
                for row, _start in candidate_rows
            ]
            source = "\n".join(normalized_rows)
            extraction = extract_code_mentions(source, "python")
            if (
                extraction.get("has_error")
                or extraction.get("parse_error")
                or extraction.get("has_code_syntax") is not True
            ):
                continue
            parsed_any = True
            source_line_offsets = line_start_offsets(source)
            for parsed in extraction.get("located_code_mentions") or []:
                relative_start = int(parsed.get("start_char", -1))
                relative_end = int(parsed.get("end_char", -1))
                if relative_start < 0 or relative_end <= relative_start:
                    continue
                line_index = max(
                    index
                    for index, line_offset in enumerate(source_line_offsets)
                    if line_offset <= relative_start
                )
                line_offset = source_line_offsets[line_index]
                in_line_start = relative_start - line_offset
                in_line_end = relative_end - line_offset
                normalized_line = normalized_rows[line_index]
                if in_line_end > len(normalized_line):
                    continue
                original_line, original_line_start = candidate_rows[line_index]
                original_start = original_line_start + common_indent + in_line_start
                original_end = original_line_start + common_indent + in_line_end
                if not (
                    original_line_start <= original_start < original_end
                    <= original_line_start + len(original_line)
                ):
                    continue
                item = dict(parsed)
                surface = text[original_start:original_end]
                item.update(
                    {
                        "start_char": original_start,
                        "end_char": original_end,
                        "raw_text": surface,
                        "selected_text": surface,
                        "normalized_text": str(
                            parsed.get("normalized_text") or surface
                        ),
                        "extractor": evidence,
                        "structural_evidence": evidence,
                    }
                )
                mentions.append(item)
            accepted_count = count
            break
        if accepted_count:
            remaining = remaining[accepted_count:]
        else:
            source_row, source_start = remaining[0]
            for prefix in _complete_python_prefix_candidates(source_row):
                prefix_mentions, prefix_accepted = _parse_rendered_python_rows(
                    text,
                    [(prefix, source_start)],
                    evidence=evidence,
                )
                if prefix_accepted:
                    mentions.extend(prefix_mentions)
                    parsed_any = True
                    break
            remaining.pop(0)
    return dedupe_located_code_mentions(mentions), parsed_any


def _python_traceback_source_mentions(
    text: str, frame: re.Match[str]
) -> tuple[list[dict[str, Any]], bool]:
    """Parse the source row documented immediately after a Python frame."""

    bounds = _next_physical_line_bounds(text, frame.end())
    if bounds is None:
        return [], False
    line_start, line_end = bounds
    body = text[line_start:line_end]
    trailing = len(body.rstrip(" \t"))
    if trailing <= 0:
        return [], False
    source = body[:trailing]
    parsed, accepted = _parse_rendered_python_rows(
        text,
        [(source, line_start)],
        evidence="python_traceback_source_ast",
    )
    if accepted:
        return parsed, True

    # FrameSummary renders a physical source line, which can end inside a
    # multiline literal or delimiter pair.  Admit only a longest leading
    # substring that is independently accepted by the Python grammar.
    for prefix in _complete_python_prefix_candidates(source):
        parsed, accepted = _parse_rendered_python_rows(
            text,
            [(prefix, line_start)],
            evidence="python_traceback_source_ast",
        )
        if accepted:
            return parsed, True
    return [], False


def _ipython_traceback_mentions(
    text: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Parse IPython frame-anchored, line-numbered source excerpts."""

    lines = text.splitlines(keepends=True)
    starts: list[int] = []
    cursor = 0
    for line in lines:
        starts.append(cursor)
        cursor += len(line)

    mentions: list[dict[str, Any]] = []
    evidence: list[dict[str, Any]] = []
    covered_source_rows: set[int] = set()
    for index, line in enumerate(lines):
        visible = line.rstrip("\r\n")
        header = IPYTHON_LEGACY_FRAME_RE.fullmatch(visible)
        if header is None:
            header = IPYTHON_MODERN_FRAME_RE.fullmatch(visible)
        if header is None:
            continue

        rows: list[tuple[str, int]] = []
        row_indices: list[int] = []
        last_row_end = starts[index] + len(visible)
        for row_index in range(index + 1, len(lines)):
            row_visible = lines[row_index].rstrip("\r\n")
            rendered = IPYTHON_SOURCE_ROW_RE.fullmatch(row_visible)
            if rendered is None:
                break
            code = rendered.group("code") or ""
            code_start = (
                starts[row_index] + rendered.start("code")
                if rendered.group("code") is not None
                else starts[row_index] + len(row_visible)
            )
            rows.append((code, code_start))
            row_indices.append(row_index)
            last_row_end = starts[row_index] + len(row_visible)
        if not rows:
            continue

        parsed, parsed_any = _parse_rendered_python_rows(
            text,
            rows,
            evidence="ipython_traceback_source_ast",
        )
        if not parsed_any:
            continue
        mentions.extend(parsed)
        covered_source_rows.update(row_indices)
        evidence.append(
            {
                "kind": "ipython_traceback_source_ast",
                "start_char": starts[index],
                "end_char": last_row_end,
                "accepts_segment": True,
            }
        )
    # Renderers can insert blank lines between frames. Once a header and source row validate
    # the block, check each remaining numbered row independently against the Python grammar.
    if evidence:
        for index, line in enumerate(lines):
            if index in covered_source_rows:
                continue
            visible = line.rstrip("\r\n")
            rendered = IPYTHON_SOURCE_ROW_RE.fullmatch(visible)
            if rendered is None or rendered.group("code") is None:
                continue
            code = rendered.group("code") or ""
            code_start = starts[index] + rendered.start("code")
            parsed, _accepted = _parse_rendered_python_rows(
                text,
                [(code, code_start)],
                evidence="ipython_traceback_source_ast",
            )
            mentions.extend(parsed)
    return dedupe_located_code_mentions(mentions), evidence


def _stack_result(
    language: str,
    located: list[dict[str, Any]],
    frames: list[dict[str, Any]],
    evidence: list[dict[str, Any]],
) -> dict[str, Any]:
    located = dedupe_located_code_mentions(located)
    evidence.sort(key=lambda item: (item["start_char"], item["end_char"], item["kind"]))
    return {
        "parser": "standard_runtime_frame_grammar",
        "language": language,
        "code_mentions": _values_from_mentions(located),
        "located_code_mentions": located,
        "frames": frames,
        "trace_evidence": evidence,
    }


def _jvms_object_mentions(
    text: str,
    matches: Iterable[re.Match[str]],
    *,
    offset: int = 0,
) -> list[dict[str, Any]]:
    kind = "jvms_object_descriptor"
    mentions: list[dict[str, Any]] = []
    for match in matches:
        if match.group("package"):
            mentions.append(
                _mention(
                    text,
                    offset + match.start("package"),
                    offset + match.end("package"),
                    "package",
                    extractor=kind,
                    structural_evidence=kind,
                )
            )
        mentions.append(
            _mention(
                text,
                offset + match.start("class"),
                offset + match.end("class"),
                "class",
                extractor=kind,
                structural_evidence=kind,
            )
        )
    return mentions


def _extract_java_stack_mentions(text: str) -> dict[str, Any]:
    located: list[dict[str, Any]] = []
    frames: list[dict[str, Any]] = []
    evidence: list[dict[str, Any]] = []
    candidate_frames = [
        *((match, False) for match in JAVA_STACK_FRAME_RE.finditer(text)),
        *((match, True) for match in JAVA_DESCRIPTOR_STACK_FRAME_RE.finditer(text)),
    ]
    candidate_frames.sort(key=lambda item: (item[0].start(), item[0].end()))
    frame_matches: list[re.Match[str]] = []
    for match, has_descriptor in candidate_frames:
        owner = match.group("owner")
        method = match.group("method")
        if not all(is_java_identifier(part) for part in owner.split(".")) or (
            method not in {"<init>", "<clinit>"} and not is_java_identifier(method)
        ):
            continue
        # Without Throwable's ``at`` marker, require a source-file suffix
        # (or one of the two standard sentinel locations) to distinguish a
        # serialized StackTraceElement from an ordinary method call.
        if not match.group("at") and match.group("location") not in {
            "Native Method",
            "Unknown Source",
        } and not str(match.group("file") or "").lower().endswith((".java", ".aj")):
            continue
        frame_matches.append(match)
        kind = (
            "java_descriptor_stack_trace_frame"
            if has_descriptor
            else (
                "log4j_extended_stack_trace_frame"
                if match.group("extension")
                else "java_stack_trace_frame"
            )
        )
        evidence.append(
            {
                "kind": kind,
                "start_char": match.start(),
                "end_char": match.end(),
                "accepts_segment": True,
            }
        )
        located.extend(
            _qualified_class_mentions(
                text,
                match.start("owner"),
                match.end("owner"),
                extractor=kind,
                evidence=kind,
            )
        )
        located.append(
            _mention(
                text,
                match.start("method"),
                match.end("method"),
                "method",
                extractor=kind,
                structural_evidence=kind,
            )
        )
        if match.group("file"):
            located.append(
                _mention(
                    text,
                    match.start("file"),
                    match.end("file"),
                    "file",
                    extractor=kind,
                    structural_evidence=kind,
                )
            )
        if has_descriptor:
            descriptor_start = match.start("descriptor")
            descriptor = match.group("descriptor")
            located.extend(
                _jvms_object_mentions(
                    text,
                    JVMS_OBJECT_DESCRIPTOR_RE.finditer(descriptor),
                    offset=descriptor_start,
                )
            )
        extension = match.group("extension")
        if extension:
            artifact_match = LOG4J_ARTIFACT_SLOT_RE.fullmatch(extension)
            if artifact_match:
                artifact_kind = "java_stack_artifact_slot"
                artifact_start = match.start("extension") + artifact_match.start(
                    "artifact"
                )
                located.append(
                    _mention(
                        text,
                        artifact_start,
                        artifact_start + len(artifact_match.group("artifact")),
                        "file",
                        extractor=artifact_kind,
                        structural_evidence=artifact_kind,
                    )
                )
        frames.append(
            {
                "start_char": match.start(),
                "end_char": match.end(),
                "class": owner,
                "method": method,
                "file": match.group("file"),
                "line": match.group("line"),
            }
        )
    for diagnostic_frame in JVMS_DIAGNOSTIC_FRAME_RE.finditer(text):
        evidence.append(
            {
                "kind": "jvms_diagnostic_frame",
                "start_char": diagnostic_frame.start(),
                "end_char": diagnostic_frame.end(),
                "accepts_segment": True,
            }
        )
    # An object descriptor is itself a complete JVMS 4.3.2 production,
    # even when the surrounding diagnostic truncates a larger method
    # descriptor.  It may publish only inside a segment independently
    # validated by a complete trace occurrence above.
    located.extend(
        _jvms_object_mentions(
            text,
            JVMS_OBJECT_DESCRIPTOR_OCCURRENCE_RE.finditer(text),
        )
    )
    for header in JAVA_THROWABLE_HEADER_RE.finditer(text):
        if not any(text[header.end() : frame.start()] in {"\n", "\r\n"} for frame in frame_matches):
            continue
        class_name = header.group("class")
        if not all(is_java_identifier(part) for part in class_name.split(".")):
            continue
        kind = "java_throwable_header"
        evidence.append(
            {
                "kind": kind,
                "start_char": header.start(),
                "end_char": header.end(),
                "accepts_segment": False,
            }
        )
        located.extend(
            _qualified_class_mentions(
                text,
                header.start("class"),
                header.end("class"),
                extractor=kind,
                evidence=kind,
            )
        )
    for header_pattern, kind in (
        (JAVA_CAUSED_BY_RE, "java_caused_by_header"),
        (JAVA_SUPPRESSED_RE, "java_suppressed_header"),
    ):
        for match in header_pattern.finditer(text):
            if not all(
                is_java_identifier(part)
                for part in match.group("class").split(".")
            ):
                continue
            evidence.append(
                {
                    "kind": kind,
                    "start_char": match.start(),
                    "end_char": match.end("class"),
                    "accepts_segment": False,
                }
            )
            located.extend(
                _qualified_class_mentions(
                    text,
                    match.start("class"),
                    match.end("class"),
                    extractor=kind,
                    evidence=kind,
                )
            )
    return _stack_result("java", located, frames, evidence)


def _extract_python_stack_mentions(text: str) -> dict[str, Any]:
    located: list[dict[str, Any]] = []
    frames: list[dict[str, Any]] = []
    evidence: list[dict[str, Any]] = []
    frame_matches = list(PYTHON_TRACEBACK_FRAME_RE.finditer(text))
    for match in frame_matches:
        kind = "python_traceback_frame"
        evidence.append(
            {
                "kind": kind,
                "start_char": match.start(),
                "end_char": match.end(),
                "accepts_segment": True,
            }
        )
        file_surface = match.group("file")
        if not (file_surface.startswith("<") and file_surface.endswith(">")):
            located.append(
                _mention(
                    text,
                    match.start("file"),
                    match.end("file"),
                    "path" if "/" in file_surface or "\\" in file_surface else "file",
                    extractor="python_traceback_frame",
                    structural_evidence=kind,
                )
            )
        method = (match.group("method") or "").strip()
        if method and not (method.startswith("<") and method.endswith(">")):
            method_start = match.start("method")
            leading = len(match.group("method")) - len(match.group("method").lstrip())
            method_start += leading
            method_end = method_start + len(method)
            located.append(
                _mention(
                    text,
                    method_start,
                    method_end,
                    "method",
                    extractor="python_traceback_frame",
                    structural_evidence=kind,
                )
            )
        frames.append(
            {
                "start_char": match.start(),
                "end_char": match.end(),
                "file": file_surface,
                "line": match.group("line"),
                "method": method or None,
            }
        )
        source_mentions, source_parsed = _python_traceback_source_mentions(text, match)
        if source_mentions:
            located.extend(source_mentions)
        if source_parsed:
            evidence.append(
                {
                    "kind": "python_traceback_source_ast",
                    "start_char": (
                        min(int(item["start_char"]) for item in source_mentions)
                        if source_mentions
                        else match.end()
                    ),
                    "end_char": (
                        max(int(item["end_char"]) for item in source_mentions)
                        if source_mentions
                        else match.end()
                    ),
                    "accepts_segment": False,
                }
            )
    ipython_mentions, ipython_evidence = _ipython_traceback_mentions(text)
    located.extend(ipython_mentions)
    evidence.extend(ipython_evidence)
    if frame_matches or ipython_evidence:
        last_frame_end = max(
            [match.end() for match in frame_matches]
            + [int(item["end_char"]) for item in ipython_evidence]
        )
        footer_matches = [
            match
            for match in PYTHON_EXCEPTION_FOOTER_RE.finditer(text, last_frame_end)
            if all(
                part.isidentifier() and not keyword.iskeyword(part)
                for part in match.group("class").split(".")
            )
        ]
        if footer_matches:
            footer = footer_matches[-1]
            kind = "python_traceback_exception_footer"
            evidence.append(
                {
                    "kind": kind,
                    "start_char": footer.start(),
                    "end_char": footer.end(),
                    "accepts_segment": False,
                }
            )
            located.extend(
                _qualified_class_mentions(
                    text,
                    footer.start("class"),
                    footer.end("class"),
                    extractor=kind,
                    evidence=kind,
                    qualifier_type="module",
                )
            )

    for warning in PYTHON_WARNING_RE.finditer(text):
        kind = "python_warning_format"
        evidence.append(
            {
                "kind": kind,
                "start_char": warning.start(),
                "end_char": warning.end(),
                "accepts_segment": True,
            }
        )
        file_surface = warning.group("file")
        located.append(
            _mention(
                text,
                warning.start("file"),
                warning.end("file"),
                "path" if "/" in file_surface or "\\" in file_surface else "file",
                extractor=kind,
                structural_evidence=kind,
            )
        )
        located.append(
            _mention(
                text,
                warning.start("class"),
                warning.end("class"),
                "class",
                extractor=kind,
                structural_evidence=kind,
            )
        )

    return _stack_result("python", located, frames, evidence)


def extract_stack_mentions(text: str, language: str) -> dict[str, Any]:
    """Extract mentions from complete documented runtime trace productions."""

    language = canonicalize_language(language)
    return (
        _extract_java_stack_mentions(text)
        if language == "java"
        else _extract_python_stack_mentions(text)
    )


def get_tree_sitter_parser(language: str) -> Any | None:
    language = canonicalize_language(language)
    if language in TREE_SITTER_PARSERS:
        return TREE_SITTER_PARSERS[language]
    try:
        from tree_sitter import Language, Parser

        module = __import__(TREE_SITTER_MODULE_NAMES[language])
        parser = Parser()
        parser.language = Language(module.language())
    except (ImportError, ModuleNotFoundError):
        parser = None
    TREE_SITTER_PARSERS[language] = parser
    return parser


def iter_nodes(root: Any) -> Iterable[Any]:
    stack = [root]
    while stack:
        node = stack.pop()
        yield node
        stack.extend(reversed(list(getattr(node, "children", []) or [])))


def _has_tree_error(root: Any) -> bool:
    return bool(getattr(root, "has_error", False)) or any(
        node.type == "ERROR" or bool(getattr(node, "is_missing", False))
        for node in iter_nodes(root)
    )


def _has_invalid_python_implicit_line_join(root: Any, source: bytes) -> bool:
    """Reject tree-sitter recoveries forbidden by Python physical-line rules."""

    for node in iter_nodes(root):
        if node.type != "assignment":
            continue
        left = node.child_by_field_name("left")
        annotation = node.child_by_field_name("type")
        if left is None or annotation is None:
            continue
        separator = source[left.end_byte : annotation.start_byte]
        if b"\n" in separator and not re.search(rb"\\[ \t]*\r?\n", separator):
            return True
    return False


def _error_count(root: Any) -> int:
    count = sum(
        1
        for node in iter_nodes(root)
        if node.type == "ERROR" or bool(getattr(node, "is_missing", False))
    )
    return count + int(bool(getattr(root, "has_error", False)))


def _node_text(source: bytes, node: Any) -> str:
    return source[node.start_byte : node.end_byte].decode("utf-8", errors="replace")


def _byte_to_char(source: bytes, offset: int) -> int:
    return len(source[:offset].decode("utf-8", errors="replace"))


def _same_node(left: Any | None, right: Any | None) -> bool:
    return bool(
        left is not None
        and right is not None
        and left.start_byte == right.start_byte
        and left.end_byte == right.end_byte
        and left.type == right.type
    )


def _has_ancestor(node: Any, node_types: set[str]) -> bool:
    current = getattr(node, "parent", None)
    while current is not None:
        if current.type in node_types:
            return True
        current = getattr(current, "parent", None)
    return False


def _rightmost_leaf(node: Any | None) -> Any | None:
    if node is None:
        return None
    children = list(getattr(node, "named_children", []) or [])
    if not children:
        return node
    return _rightmost_leaf(children[-1])


def _parse_java_candidate(parser: Any, text: str) -> tuple[str, bytes, Any, int, int]:
    """Parse a fragment in the three contexts permitted by Java grammar."""

    candidates = [
        ("raw", "", ""),
        ("class_member", "class __RQ1Snippet__ {\n", "\n}"),
        (
            "method_body",
            "class __RQ1Snippet__ {\nvoid __rq1Snippet__() {\n",
            "\n}\n}",
        ),
    ]
    parsed: list[tuple[int, int, str, bytes, Any, int, int]] = []
    for priority, (name, prefix, suffix) in enumerate(candidates):
        source = f"{prefix}{text}{suffix}".encode("utf-8", errors="replace")
        tree = parser.parse(source)
        body_start = len(prefix.encode("utf-8"))
        body_end = body_start + len(text.encode("utf-8"))
        parsed.append(
            (_error_count(tree.root_node), priority, name, source, tree, body_start, body_end)
        )
    parsed.sort(key=lambda item: (item[0], item[1]))
    _, _, name, source, tree, body_start, body_end = parsed[0]
    return name, source, tree, body_start, body_end


def _empty_code_result(language: str, parse_error: str) -> dict[str, Any]:
    return {
        "parser": f"tree_sitter_{language}",
        "language": language,
        "code_mentions": CodeMentionBag().to_dict(),
        "located_code_mentions": [],
        "parse_error": parse_error,
        "has_error": True,
        "has_code_syntax": False,
        "wrapper": None,
    }


def _located_from_node(
    text: str,
    source: bytes,
    node: Any,
    mention_type: str,
    *,
    body_start: int,
    body_end: int,
    extractor: str,
) -> dict[str, Any] | None:
    if node.start_byte < body_start or node.end_byte > body_end or node.end_byte <= node.start_byte:
        return None
    start = _byte_to_char(source, node.start_byte) - _byte_to_char(source, body_start)
    end = _byte_to_char(source, node.end_byte) - _byte_to_char(source, body_start)
    if not (0 <= start < end <= len(text)):
        return None
    surface = text[start:end]
    if not surface or surface != _node_text(source, node):
        return None
    return _mention(text, start, end, mention_type, extractor=extractor)


def _python_parse_candidates(text: str) -> list[tuple[str, str, str]]:
    """Return offset-preserving raw and documented interactive inputs."""

    normalized: list[str] = []
    interactive: list[str] = []
    found_prompt = False
    for line in text.splitlines(keepends=True):
        body = line.rstrip("\r\n")
        newline = line[len(body) :]
        if body.strip().startswith(("```", "~~~")):
            normalized.append(" " * len(body) + newline)
            interactive.append(" " * len(body) + newline)
            continue
        stripped = body.strip()
        if stripped.startswith("`") and stripped.endswith("`") and len(stripped) > 2:
            left = body.index("`")
            right = body.rindex("`")
            body = body[:left] + " " + body[left + 1 : right] + " " + body[right + 1 :]
        prompt = re.match(
            r"^(\s*)(?:(?:>>>|\.\.\.)(?:\s|$)|(?:In\s*\[\d+\]|\.\.\.):(?:\s|$))",
            body,
        )
        if prompt:
            found_prompt = True
            cleaned = " " * prompt.end() + body[prompt.end() :] + newline
            normalized.append(cleaned)
            interactive.append(cleaned)
        else:
            normalized.append(body + newline)
            interactive.append(
                (" " * len(body) if found_prompt else body) + newline
            )

    if found_prompt:
        prompted = "".join(interactive)
        # Prompt markers define an interactive transcript grammar.  Non-input
        # rows are rendered results, not Python source, even when a result such
        # as ``Out[3]: x + y`` happens to be accepted by the Python grammar.
        return [
            ("interactive", prompted, ""),
            ("interactive_body", prompted, "def __rq1_wrapper__():\n"),
        ]
    raw = "".join(normalized)
    candidates = [("raw", raw, "")]
    if re.search(r"(?m)^[ \t]+\S", raw):
        candidates.append(("function_body", raw, "def __rq1_wrapper__():\n"))
    return candidates


def _python_interactive_output_text(text: str) -> str | None:
    """Return an offset-preserving view of explicit transcript output rows."""

    rendered: list[str] = []
    found_prompt = False
    for line in text.splitlines(keepends=True):
        body = line.rstrip("\r\n")
        newline = line[len(body) :]
        prompt = re.match(
            r"^(\s*)(?:(?:>>>|\.\.\.)(?:\s|$)|(?:In\s*\[\d+\]|\.\.\.):(?:\s|$))",
            body,
        )
        if body.strip().startswith(("```", "~~~")) or prompt:
            found_prompt = found_prompt or prompt is not None
            rendered.append(" " * len(body) + newline)
            continue
        if not found_prompt:
            rendered.append(" " * len(body) + newline)
            continue
        output_label = re.match(r"^(\s*)Out\s*\[\d+\]\s*:\s*", body)
        if output_label:
            body = " " * output_label.end() + body[output_label.end() :]
        rendered.append(body + newline)
    output = "".join(rendered)
    return output if found_prompt and output.strip() else None


def _python_has_code_syntax(root: Any, *, body_start: int, body_end: int) -> bool:
    role_nodes = {
        "assignment",
        "attribute",
        "call",
        "class_definition",
        "comparison_operator",
        "dictionary_comprehension",
        "for_statement",
        "function_definition",
        "generator_expression",
        "identifier",
        "if_statement",
        "import_from_statement",
        "import_statement",
        "lambda",
        "list_comprehension",
        "print_statement",
        "raise_statement",
        "return_statement",
        "set_comprehension",
        "subscript",
        "try_statement",
        "while_statement",
        "with_statement",
        "yield",
    }
    return any(
        body_start <= node.start_byte < node.end_byte <= body_end
        and node.type in role_nodes
        for node in iter_nodes(root)
    )


def _extract_python_code_mentions(text: str) -> dict[str, Any]:
    language = "python"
    parser = get_tree_sitter_parser(language)
    if parser is None:
        return _empty_code_result(language, "tree_sitter_python_unavailable")
    parsed: tuple[str, bytes, Any, int, int] | None = None
    for wrapper, candidate, prefix in _python_parse_candidates(text):
        source = (prefix + candidate).encode("utf-8", errors="replace")
        tree = parser.parse(source)
        if not _has_tree_error(tree.root_node) and not _has_invalid_python_implicit_line_join(
            tree.root_node, source
        ):
            body_start = len(prefix.encode("utf-8"))
            parsed = (wrapper, source, tree, body_start, body_start + len(candidate.encode("utf-8")))
            break
    if parsed is None:
        return {
            **_empty_code_result(language, "tree_sitter_python_syntax_error"),
            "wrapper": "raw",
        }
    wrapper, source, tree, body_start, body_end = parsed

    has_code_syntax = _python_has_code_syntax(
        tree.root_node, body_start=body_start, body_end=body_end
    )

    located: list[dict[str, Any]] = []
    extractor = "tree_sitter_python"
    for node in iter_nodes(tree.root_node):
        if node.type == "dotted_name" and "." in _node_text(source, node) and _has_ancestor(
            node, {"import_statement", "import_from_statement"}
        ):
            item = _located_from_node(
                text,
                source,
                node,
                "module",
                body_start=body_start,
                body_end=body_end,
                extractor=extractor,
            )
            if item:
                located.append(item)
            continue
        if node.type != "identifier" or _has_ancestor(
            node, {"import_statement", "import_from_statement"}
        ):
            continue
        value = _node_text(source, node)
        if keyword.iskeyword(value):
            continue
        parent = getattr(node, "parent", None)
        mention_type = "variable"
        if parent is not None:
            name = parent.child_by_field_name("name")
            if parent.type == "class_definition" and _same_node(name, node):
                mention_type = "class"
            elif parent.type in {"function_definition", "lambda"} and _same_node(name, node):
                mention_type = "method"
            elif parent.type == "call" and _same_node(parent.child_by_field_name("function"), node):
                mention_type = "method"
            elif parent.type == "attribute" and _same_node(
                parent.child_by_field_name("attribute"), node
            ):
                grandparent = getattr(parent, "parent", None)
                mention_type = (
                    "method"
                    if grandparent is not None
                    and grandparent.type == "call"
                    and _same_node(grandparent.child_by_field_name("function"), parent)
                    else "variable"
                )
        item = _located_from_node(
            text,
            source,
            node,
            mention_type,
            body_start=body_start,
            body_end=body_end,
            extractor=extractor,
        )
        if item:
            located.append(item)

    located = dedupe_located_code_mentions(located)
    if wrapper.startswith("interactive"):
        output_text = _python_interactive_output_text(text)
        if output_text is not None:
            output_extraction = _extract_python_code_mentions(output_text)
            if not output_extraction.get("has_error"):
                for item in output_extraction.get("located_code_mentions") or []:
                    # Runtime values are not promoted as generic variables,
                    # but a syntactic callable/type slot remains an explicit
                    # program-entity occurrence in the rendered transcript.
                    if item.get("mention_type") not in {"method", "class", "module"}:
                        continue
                    start = int(item["start_char"])
                    end = int(item["end_char"])
                    surface = text[start:end]
                    if surface != output_text[start:end]:
                        continue
                    located.append(
                        {
                            **item,
                            "raw_text": surface,
                            "selected_text": surface,
                            "normalized_text": surface,
                            "extractor": extractor,
                            "structural_evidence": "python_interactive_output_callable_ast",
                        }
                    )
            located = dedupe_located_code_mentions(located)
    return {
        "parser": extractor,
        "language": language,
        "code_mentions": _values_from_mentions(located),
        "located_code_mentions": located,
        "parse_error": None,
        "has_error": False,
        "has_code_syntax": has_code_syntax,
        "wrapper": wrapper,
    }


def _largest_qualified_child(node: Any) -> Any | None:
    candidates = [
        child
        for child in iter_nodes(node)
        if child.type in {"identifier", "scoped_identifier", "scoped_type_identifier"}
    ]
    return max(candidates, key=lambda child: child.end_byte - child.start_byte, default=None)


def _extract_java_code_mentions(text: str) -> dict[str, Any]:
    language = "java"
    parser = get_tree_sitter_parser(language)
    if parser is None:
        return _empty_code_result(language, "tree_sitter_java_unavailable")
    wrapper, source, tree, body_start, body_end = _parse_java_candidate(parser, text)
    if _has_tree_error(tree.root_node):
        return {
            **_empty_code_result(language, "tree_sitter_java_syntax_error"),
            "wrapper": wrapper,
        }

    has_code_syntax = any(
        body_start <= node.start_byte < node.end_byte <= body_end
        and bool(getattr(node, "is_named", False))
        and node.type not in {"program", "line_comment", "block_comment"}
        for node in iter_nodes(tree.root_node)
    )

    located: list[dict[str, Any]] = []
    extractor = "tree_sitter_java"
    package_import_nodes = {"package_declaration", "import_declaration"}
    for node in iter_nodes(tree.root_node):
        if node.start_byte < body_start or node.end_byte > body_end:
            continue
        if node.type == "package_declaration":
            qualified = _largest_qualified_child(node)
            if qualified is not None:
                item = _located_from_node(
                    text,
                    source,
                    qualified,
                    "package",
                    body_start=body_start,
                    body_end=body_end,
                    extractor=extractor,
                )
                if item:
                    located.append(item)
            continue
        if node.type == "import_declaration":
            qualified = _largest_qualified_child(node)
            if qualified is None:
                continue
            qualified_item = _located_from_node(
                text,
                source,
                qualified,
                "package",
                body_start=body_start,
                body_end=body_end,
                extractor=extractor,
            )
            if qualified_item is None:
                continue
            surface = qualified_item["raw_text"]
            declaration = _node_text(source, node)
            is_static = bool(re.match(r"import\s+static\b", declaration))
            is_wildcard = bool(re.search(r"\.\s*\*\s*;?\s*$", declaration))
            base = int(qualified_item["start_char"])

            def add_import_atom(atom: str, offset: int, mention_type: str) -> None:
                if atom:
                    located.append(
                        _mention(
                            text,
                            base + offset,
                            base + offset + len(atom),
                            mention_type,
                            extractor=extractor,
                        )
                    )

            if is_static:
                type_surface, separator, member = (
                    surface.rpartition(".") if not is_wildcard else (surface, "", "")
                )
                if is_wildcard:
                    type_surface = surface
                package, type_separator, type_name = type_surface.rpartition(".")
                if type_separator:
                    add_import_atom(package, 0, "package")
                    add_import_atom(type_name, len(package) + 1, "class")
                else:
                    add_import_atom(type_name or type_surface, 0, "class")
                if separator and member:
                    add_import_atom(member, len(type_surface) + 1, "variable")
            elif is_wildcard:
                add_import_atom(surface, 0, "package")
            else:
                package, separator, type_name = surface.rpartition(".")
                if separator:
                    add_import_atom(package, 0, "package")
                    add_import_atom(type_name, len(package) + 1, "class")
                else:
                    add_import_atom(type_name or surface, 0, "class")
            continue
        if node.type == "type_identifier":
            item = _located_from_node(
                text,
                source,
                node,
                "class",
                body_start=body_start,
                body_end=body_end,
                extractor=extractor,
            )
            if item:
                located.append(item)
            continue
        if node.type != "identifier" or _has_ancestor(node, package_import_nodes):
            continue
        value = _node_text(source, node)
        if value in JAVA_NON_IDENTIFIER_TOKENS:
            continue
        parent = getattr(node, "parent", None)
        mention_type = "variable"
        if parent is not None:
            name = parent.child_by_field_name("name")
            if parent.type in {
                "class_declaration",
                "interface_declaration",
                "enum_declaration",
                "annotation_type_declaration",
            } and _same_node(name, node):
                mention_type = "class"
            elif parent.type in {
                "method_declaration",
                "constructor_declaration",
                "method_invocation",
                "method_reference",
            } and _same_node(name, node):
                mention_type = "method"
        item = _located_from_node(
            text,
            source,
            node,
            mention_type,
            body_start=body_start,
            body_end=body_end,
            extractor=extractor,
        )
        if item:
            located.append(item)

    located = dedupe_located_code_mentions(located)
    return {
        "parser": extractor,
        "language": language,
        "code_mentions": _values_from_mentions(located),
        "located_code_mentions": located,
        "parse_error": None,
        "has_error": False,
        "has_code_syntax": has_code_syntax,
        "wrapper": wrapper,
    }


def extract_code_mentions(text: str, language: str) -> dict[str, Any]:
    language = canonicalize_language(language)
    return (
        _extract_java_code_mentions(text)
        if language == "java"
        else _extract_python_code_mentions(text)
    )


def get_invalid_code_mention_text_reason(mention_text: str, language: str) -> str | None:
    """Apply language-independent lexical validity checks to one exact span."""

    if not mention_text:
        return "empty_text"
    if re.search(r"\s", mention_text) and not is_valid_software_locator_surface(mention_text):
        return "contains_space"
    language = canonicalize_language(language)
    if mention_text.startswith("-"):
        return "command_line_option_or_version"
    if re.fullmatch(r"\d+(?:[._:-]\d+)*", mention_text):
        return "numeric_or_version_literal"
    if re.fullmatch(r"[^\w$]+", mention_text):
        return "syntax_only"
    if language == "python" and keyword.iskeyword(mention_text):
        return "language_keyword"
    if language == "java" and mention_text in JAVA_NON_IDENTIFIER_TOKENS:
        return "language_keyword"
    return None
