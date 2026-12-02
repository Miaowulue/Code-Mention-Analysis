from __future__ import annotations

import io
import keyword
import re
import token
import tokenize
from pathlib import PurePosixPath
from typing import Any


# Standalone source filenames are limited to the two languages declared by the
# RQ1 protocol.  Java's compilation-unit naming rule and Python's source/stub
# suffixes are documented by JLS 7.6, the Python import system, and PEP 484.
# https://docs.oracle.com/javase/specs/jls/se25/html/jls-7.html#jls-7.6
# https://docs.python.org/3/library/importlib.machinery.html#importlib.machinery.SOURCE_SUFFIXES
# https://peps.python.org/pep-0484/#stub-files
# A path-qualified filename may use any conventional extension.
SOURCE_FILE_SUFFIXES = frozenset({".java", ".py", ".pyi"})

# Strip diagnostic line and column numbers so repeated references share the same locator boundary.
_TRAILING_SOURCE_POSITION_RE = re.compile(r"(?::\d+){1,2}$")

# URI schemes follow RFC 3986 section 3.1.  The rest of the expression is a
# conservative single-line token boundary, not an attempt to validate a URI.
# https://www.rfc-editor.org/rfc/rfc3986#section-3.1
_URI_TOKEN_RE = re.compile(
    r"(?<![A-Za-z0-9+.-])"
    r"(?P<uri>[A-Za-z][A-Za-z0-9+.-]*:[^\s\"'`()\[\],;<>]+)"
)
_SCHEME_LOCATOR_RE = re.compile(r"^[A-Za-z][A-Za-z0-9+.-]*:[^\s]+$")

# Windows drive-letter absolute paths use the ``drive ':' separator`` form.
# https://learn.microsoft.com/en-us/dotnet/standard/io/file-path-formats
_WINDOWS_DRIVE_RE = re.compile(r"^[A-Za-z]:[\\/]")

# JVM internal class names use slash-separated unqualified names (JVMS 4.2.1),
# and descriptors use the grammar in JVMS 4.3.  A bare internal name is
# lexically indistinguishable from a relative POSIX path, so this module does
# not guess from Java's conventional capitalization.  It rejects only the
# descriptor-bearing forms whose JVM grammar supplies independent evidence.
# https://docs.oracle.com/javase/specs/jvms/se25/html/jvms-4.html#jvms-4.2.1
# https://docs.oracle.com/javase/specs/jvms/se25/html/jvms-4.html#jvms-4.3
_JVM_UNQUALIFIED_NAME = r"[^.;\[/\s():]+"
_JVM_INTERNAL_NAME = rf"{_JVM_UNQUALIFIED_NAME}(?:/{_JVM_UNQUALIFIED_NAME})+"
_JVM_FIELD_DESCRIPTOR = (
    rf"(?:[BCDFIJSZ]|L{_JVM_INTERNAL_NAME};|\[+(?:[BCDFIJSZ]|L{_JVM_INTERNAL_NAME};))"
)
_JVM_DESCRIPTOR_SURFACE_RE = re.compile(
    rf"(?:L{_JVM_INTERNAL_NAME};|"
    rf"{_JVM_INTERNAL_NAME}\.(?:<init>|<clinit>|{_JVM_UNQUALIFIED_NAME})"
    rf"\((?:{_JVM_FIELD_DESCRIPTOR})*\)(?:V|{_JVM_FIELD_DESCRIPTOR}))"
)

# Outside a URI, delimiters stop a locator from absorbing an assignment or adjacent text.
# Resolve URIs first because their query and user-info fields can contain those same delimiters.
# https://www.rfc-editor.org/rfc/rfc3986#section-2.2
_TOKEN_BARRIERS = frozenset("\"'`()[]{}<>,;=+@!&|*?#")

_LOCATOR_ENTITY_KINDS = frozenset({"file", "path"})


def is_python_explicit_line_join_identifier_span(
    text: str, start: int, end: int
) -> bool:
    """Return whether a tokenizer NAME occurs before an explicit line join.

    Python removes a physical ``\\`` newline pair before tokenization.  A
    parser-backed identifier on such a line must therefore
    retain its identifier boundary; the trailing backslash is syntax, not a
    filesystem separator. The caller supplies independent parser provenance,
    while this helper verifies the exact standard-tokenizer NAME occurrence and
    rejects incomplete token streams (including ordinary Windows path text).

    https://docs.python.org/3/reference/lexical_analysis.html#explicit-line-joining
    https://docs.python.org/3/library/tokenize.html
    https://github.com/tree-sitter/tree-sitter-python/blob/v0.25.0/grammar.js
    """

    if not (0 <= start < end <= len(text)):
        return False
    surface = text[start:end]
    if not surface.isidentifier() or keyword.iskeyword(surface):
        return False
    line_start = text.rfind("\n", 0, start) + 1
    line_end = text.find("\n", end)
    if line_end < 0:
        return False
    physical_line = text[line_start:line_end]
    if not physical_line.rstrip(" \t\r").endswith("\\"):
        return False
    locator_left, locator_right = _token_bounds(text, start, end)
    locator, locator_left, locator_right = _strip_locator_wrappers(
        text[locator_left:locator_right], locator_left, locator_right
    )
    if (
        not (locator_left <= start < end <= locator_right)
        or not locator.endswith("\\")
        or locator_surface_form(locator) != "directory_path_locator"
    ):
        return False

    starts = [0]
    starts.extend(match.end() for match in re.finditer("\n", text))
    exact_name = False
    try:
        tokens = tokenize.generate_tokens(io.StringIO(text).readline)
        for item in tokens:
            if item.type == token.ERRORTOKEN and not item.string.isspace():
                return False
            token_start = starts[item.start[0] - 1] + item.start[1]
            token_end = starts[item.end[0] - 1] + item.end[1]
            if (
                item.type == token.NAME
                and item.string == surface
                and token_start == start
                and token_end == end
            ):
                exact_name = True
    except (IndentationError, SyntaxError, tokenize.TokenError):
        return False
    return exact_name


def _strip_locator_wrappers(token: str, left: int, right: int) -> tuple[str, int, int]:
    leading = "('\"`"
    trailing = ")],'\"`;"
    while token and token[0] in leading:
        token, left = token[1:], left + 1
    while token and token[-1] in trailing:
        token, right = token[:-1], right - 1
    position = _TRAILING_SOURCE_POSITION_RE.search(token)
    if position:
        right -= len(position.group())
        token = token[: position.start()]
    while token and token[-1] in ".,;":
        token, right = token[:-1], right - 1
    return token, left, right


def _uri_locator_bounds(
    text: str,
    *,
    line_start: int,
    line_end: int,
    start: int,
    end: int,
) -> tuple[int, int] | None:
    """Return the complete URI-like locator containing a selected span."""

    line = text[line_start:line_end]
    for match in _URI_TOKEN_RE.finditer(line):
        left = line_start + match.start("uri")
        right = line_start + match.end("uri")
        if not (left <= start and end <= right):
            continue
        token, left, right = _strip_locator_wrappers(match.group("uri"), left, right)
        # RFC 3986's scheme prefix is lexically similar to a Windows drive
        # letter.  The drive form belongs to the filesystem-path branch below,
        # where the following ``:line[:column]`` diagnostic position is a
        # boundary rather than part of a URI token.
        if _WINDOWS_DRIVE_RE.match(token):
            continue
        if _SCHEME_LOCATOR_RE.fullmatch(token) and (
            "/" in token or "\\" in token
        ):
            return left, right
    return None


def _token_bounds(text: str, start: int, end: int) -> tuple[int, int]:
    line_start = text.rfind("\n", 0, start) + 1
    line_end = text.find("\n", end)
    if line_end < 0:
        line_end = len(text)
    uri_bounds = _uri_locator_bounds(
        text,
        line_start=line_start,
        line_end=line_end,
        start=start,
        end=end,
    )
    if uri_bounds is not None:
        return uri_bounds

    left, right = start, end
    while left > line_start:
        char = text[left - 1]
        if char.isspace() or char in _TOKEN_BARRIERS or char == ":":
            break
        left -= 1
    while right < line_end:
        char = text[right]
        if char.isspace() or char in _TOKEN_BARRIERS or char == ":":
            break
        right += 1
    return left, right


def software_suffix(surface: str) -> str:
    """Return a lexical last-component suffix, without inferring target type.

    ``PurePath.suffix`` is a string operation: a URI path segment or a POSIX
    directory is allowed to contain a dot.  Callers must therefore not use
    this result alone as evidence that the locator resolves to a file.
    """

    cleaned = surface.replace("\\", "/")
    basename = cleaned.rsplit("/", 1)[-1]
    basename = re.split(r"[?#]", basename, maxsplit=1)[0]
    lowered = basename.lower()
    for suffix in SOURCE_FILE_SUFFIXES:
        if lowered.endswith(suffix):
            return suffix
    if "/" in cleaned or "\\" in surface or _SCHEME_LOCATOR_RE.fullmatch(surface):
        # ``PurePath.suffix`` supplies the standard last-component definition
        # instead of an experiment-specific extension vocabulary.
        # https://docs.python.org/3/library/pathlib.html#pathlib.PurePath.suffix
        suffix = PurePosixPath(basename).suffix
        return suffix.lower() if suffix != "." else ""
    return ""


def locator_surface_form(surface: str) -> str | None:
    """Classify a complete locator surface without consulting project data."""

    if not surface:
        return None
    suffix = software_suffix(surface)
    if _WINDOWS_DRIVE_RE.match(surface):
        return "directory_path_locator" if surface.endswith(("/", "\\")) else "ambiguous_path_locator"
    if _SCHEME_LOCATOR_RE.fullmatch(surface) and ("/" in surface or "\\" in surface):
        # RFC 3986 defines a URI path as a sequence of segments, not as a
        # filesystem path.  A dotted final segment therefore cannot prove file
        # semantics (for example, an HTTP resource need not be a file).
        return "uri_locator"
    if "/" in surface or "\\" in surface:
        if _JVM_DESCRIPTOR_SURFACE_RE.fullmatch(surface):
            return None
        return "directory_path_locator" if surface.endswith(("/", "\\")) else "ambiguous_path_locator"
    if suffix:
        return "file_basename"
    return None


def is_valid_software_locator_surface(surface: str) -> bool:
    """Return whether a surface is one complete, whitespace-free locator."""

    return bool(surface and not any(char.isspace() for char in surface) and locator_surface_form(surface))


def _is_python_traceback_file_slot(text: str, left: int, right: int) -> bool:
    """Recognize Python's documented ``File ..., line N`` traceback slot.

    https://docs.python.org/3/library/traceback.html
    """

    line_start = text.rfind("\n", 0, left) + 1
    line_end = text.find("\n", right)
    if line_end < 0:
        line_end = len(text)
    prefix = text[line_start:left]
    suffix = text[right:line_end]
    return bool(
        re.search(r'\bFile\s+"$', prefix)
        and re.match(r'",\s+line\s+\d+\b', suffix)
    )


def maximal_software_locator_span(text: str, start: int, end: int) -> tuple[int, int] | None:
    """Return a proven locator span, expanding only in a grammatical file slot.

    A slash-containing token establishes locator syntax but does not establish
    that every inner mention denotes the whole locator.  Consequently an
    already exact locator is accepted, while a partial selection is expanded
    only when Python's traceback grammar independently identifies the complete
    token as its ``File`` field.
    """

    if not (0 <= start < end <= len(text)):
        return None
    left, right = _token_bounds(text, start, end)
    token, left, right = _strip_locator_wrappers(text[left:right], left, right)
    if not token:
        return None
    form = locator_surface_form(token)
    if form is None:
        return None
    if start == left and end == right:
        return left, right
    if form == "ambiguous_path_locator" and _is_python_traceback_file_slot(
        text, left, right
    ):
        return left, right
    return None


def canonicalize_locator_mention(
    mention: dict[str, Any], display_text: str
) -> dict[str, Any]:
    """Canonicalize a selected mention under the locator boundary contract."""

    if (
        mention.get("structural_evidence")
        == "python_tree_sitter_explicit_line_join_identifier"
    ):
        return mention

    start = int(mention.get("start_char", -1))
    end = int(mention.get("end_char", -1))
    span = maximal_software_locator_span(display_text, start, end)
    if span is None:
        return mention
    left, right = span
    surface = display_text[left:right]
    item = dict(mention)
    item.update(
        {
            "start_char": left,
            "end_char": right,
            "raw_text": surface,
            "selected_text": surface,
            "normalized_text": surface,
            "entity_kind": "path" if ("/" in surface or "\\" in surface or ":" in surface) else "file",
        }
    )
    return item
