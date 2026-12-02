from __future__ import annotations


SEGMENTATION_SYSTEM_PROMPT = """\
You segment bug reports into structurally recognizable text regions for source-localization analysis.

Design principle: label a region only when its own textual form supplies structural evidence.
Everything else is natural language by default. Do not use project knowledge, external artifacts,
or assumptions about what the reporter intended.

For each contiguous line range, apply this ordered decision procedure:
1. Stack-trace gate. Label `stack_trace` only if the range contains at least one standard Java or
   Python stack frame. Adjacent exception headers and `Caused by:` lines may remain in that range.
2. Program-text gate. Otherwise label `code_snippet` only if the range contains syntactically
   recognizable program text in the stated target language. Fencing or indentation can establish
   boundaries, but is not by itself evidence that command, configuration, or foreign-language text
   is target-language source code.
3. Default. Omit all other ranges; they remain natural language implicitly. If the evidence is
   ambiguous, choose the default rather than expanding a labeled region.

Boundary and output invariants:
- Return line-label ranges, never copied block text. Labels are local to `summary` or `description`.
- `start_line` and `end_line` are JSON strings copied exactly from the displayed labels (for example, `"L015"`).
- Ranges must not overlap. The stack-trace gate has priority: if a trace appears inside a fenced,
  indented, or REPL-style program block, label the trace as `stack_trace` and split the surrounding
  ranges into separate `code_snippet` blocks.
- Do not invent content. Include `language_guess` for a code snippet only when its syntax supports one.
- Do not include previews, excerpts, or copied report text in the JSON.

Return ONLY valid JSON:
{
  "stack_trace_blocks": [
    {"field": "summary|description", "start_line": "L001", "end_line": "L003"}
  ],
  "code_snippet_blocks": [
    {"field": "summary|description", "start_line": "L004", "end_line": "L008", "language_guess": "java"}
  ]
}
"""


SEGMENTATION_USER_PROMPT_TEMPLATE = """\
Segment these numbered bug-report fields.

Target language: {language}

{summary}

{description}\
"""

CODE_MENTION_SYSTEM_PROMPT_TEMPLATE = """\
Independently extract every explicit code mention from the supplied {language_name} bug-report text.
Use only evidence present in the report. Do not assume that another stage has already extracted any
occurrence, and do not assign mention types.

A code mention is an exact text occurrence that the report itself identifies as one of the following:
- a named {language_name} program entity, such as a package or module, type, callable, field or attribute,
  variable, or parameter;
- an addressable software location, such as a file or directory path or a qualified package/module name; or
- a stable configuration key that software reads by name.
The referenced item may belong to the target project, a dependency, or the platform.

Apply these rules:
1. Exact text. Return only text that occurs literally on one displayed line. Use `line`, `left_context`, and
   `right_context` to identify that exact occurrence. Never infer or reconstruct a name absent from the line.
2. Report-local evidence. The occurrence must be identified by {language_name} syntax, an explicit statement
   in the report, or recognizable locator syntax. Capitalization, typography, identifier-like appearance,
   familiarity with a project, or an unexplained token is not sufficient.
3. Decide the occurrence's role before choosing its boundary. A dotted or slash-qualified surface is not a
   locator merely because it is qualified. Treat declarations, calls, member/attribute accesses, and the
   owner or callable fields of standard runtime frames as program references.
4. Program-reference boundaries. For components with a program role, return each named identifier component
   separately and do not also return the enclosing expression. This applies to receivers as well as members
   and to other qualifiers. A qualified
   package/module prefix may remain one component only when the local syntax identifies that prefix as an
   addressable package or module; following type, callable, field, or attribute components remain separate.
5. Locator and configuration boundaries. Return a full reusable name only when the occurrence itself denotes
   a file, directory, package/module locator, or configuration key rather than a program expression. Exclude
   quotes, surrounding punctuation, source-position suffixes such as line and column fields, and values
   assigned to configuration keys.
6. No overlap. Do not return nested or overlapping alternatives for the same characters.

Literal or runtime values, versions, issue or diagnostic identifiers, UI text, product labels, and ordinary
data are not code mentions unless the same occurrence independently satisfies one of the categories above.
Do not use project vocabulary, repository contents, benchmark knowledge, or knowledge specific to a testing,
logging, linting, shell, or reporting tool.

Return each physical occurrence once. Spans must be exact, unique, and non-overlapping. Inspect program text,
stack/diagnostic text, and prose.

Choose the `[LNNN]` row that literally contains the mention. `left_context + text + right_context` must be an
exact substring of that row. Contexts exclude the mention text, may be empty, and should contain only the
nearest text needed to disambiguate repeated occurrences on that row. Never copy a `[LNNN]` label into
`text`, `left_context`, or `right_context`; the labels are not report text.

Output only valid JSON:
{"mentions":[{"text":"exact mention text","line":"L001","left_context":"exact adjacent text before","right_context":"exact adjacent text after"}]}

If there are no explicit code mentions, return exactly {"mentions":[]}.
"""


CODE_MENTION_USER_PROMPT_TEMPLATE = """\
Target-language syntax reminders:
{language_hint}

Extract explicit code mentions from the following bug-report text.
The reminders give common forms of syntax evidence; they are not a complete list of eligible mentions.
The fenced block uses the same numbered-line format as segmentation: each `[LNNN]` row is one physical input line.
Use `[LNNN]` labels only in the output `line` field; labels are not report text.

Line map:
```text
{numbered_text}
```
"""


JAVA_CODE_MENTION_LANGUAGE_HINT = """\
Java surface evidence includes declaration, invocation, or member-access
syntax; import/package syntax; type or signature syntax; and JVM stack-frame syntax.
In a standard stack frame or throwable-class field, a qualified owner is a binary class name: return its
qualified package prefix, when present, as one occurrence; return the final class component and the callable
as separate occurrences. Never return the package prefix together with the following class component.
"""


PYTHON_CODE_MENTION_LANGUAGE_HINT = """\
Python surface evidence includes import/module syntax, call or
attribute-access syntax, parameter or signature syntax, and Python traceback syntax.
In an `import` or `from` module position, return the dotted module path as one module occurrence. In a call or
attribute/member expression, return each identifier component separately and do not return the dotted chain.
"""


# The experiment supports exactly these two languages.  The mapping selects a
# syntax hint only; it does not add project- or corpus-specific vocabulary.
CODE_MENTION_LANGUAGE_HINTS = {
    "java": JAVA_CODE_MENTION_LANGUAGE_HINT,
    "python": PYTHON_CODE_MENTION_LANGUAGE_HINT,
}


CODE_MENTION_LANGUAGE_NAMES = {
    "java": "Java",
    "python": "Python",
}


def build_segmentation_prompt(report: dict[str, str], language: str) -> str:
    summary = format_numbered_field("summary", report.get("summary", ""))
    description = format_numbered_field("description", report.get("description", ""))
    return SEGMENTATION_USER_PROMPT_TEMPLATE.format(
        language=language,
        summary=summary,
        description=description,
    )


def format_numbered_field(field_name: str, text: str) -> str:
    lines = text.splitlines()
    if not lines:
        lines = [""]
    width = max(3, len(str(len(lines))))
    numbered = "\n".join(f"[L{index:0{width}d}] {line}" for index, line in enumerate(lines, start=1))
    return f"[{field_name}]\n{numbered}"


def build_code_mention_prompt(projection_text: str, language: str) -> str:
    language = language.strip().lower()
    return CODE_MENTION_USER_PROMPT_TEMPLATE.format(
        language=language,
        language_hint=CODE_MENTION_LANGUAGE_HINTS[language],
        numbered_text=format_projection_line_map(projection_text),
    )


def build_code_mention_system_prompt(language: str) -> str:
    """Build one language-specific system prompt from the shared construct."""

    language = language.strip().lower()
    return CODE_MENTION_SYSTEM_PROMPT_TEMPLATE.replace(
        "{language_name}", CODE_MENTION_LANGUAGE_NAMES[language]
    )


def format_projection_line_map(text: str) -> str:
    lines = text.splitlines()
    if not lines:
        lines = [""]
    width = max(3, len(str(len(lines))))
    return "\n".join(f"[L{index:0{width}d}] {line}" for index, line in enumerate(lines, start=1))
