from __future__ import annotations

import ast
import json
import re
import shutil
import subprocess
import warnings
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any


LANGUAGE_SUFFIX = {"java": ".java", "python": ".py"}
HUNK_RE = re.compile(
    r"^@@ -(?P<old>\d+)(?:,(?P<old_count>\d+))? "
    r"\+(?P<new>\d+)(?:,(?P<new_count>\d+))? @@"
)


def git_show(repo: Path, revision: str, path: str) -> str | None:
    result = subprocess.run(
        ["git", "-C", str(repo), "show", f"{revision}:{path}"],
        text=True,
        encoding="utf-8",
        errors="replace",
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )
    return result.stdout if result.returncode == 0 else None


def diff_evidence(text: str) -> dict[str, dict[str, Any]]:
    """Return base-side changed lines and insertion boundaries by old path."""
    evidence: dict[str, dict[str, Any]] = {}
    current_path: str | None = None
    old_line = last_old_line = 0
    in_hunk = False
    for line in text.splitlines():
        if line.startswith("diff --git "):
            current_path = None
            in_hunk = False
            continue
        if line.startswith("--- "):
            value = line[4:].strip()
            if value != "/dev/null":
                current_path = value[2:] if value.startswith("a/") else value
                evidence.setdefault(
                    current_path,
                    {"old_changed_lines": set(), "insertion_lines_after": set()},
                )
            continue
        match = HUNK_RE.match(line)
        if match and current_path:
            old_line = int(match.group("old"))
            old_count = int(match.group("old_count") or "1")
            last_old_line = old_line if old_count == 0 else old_line - 1
            in_hunk = True
            continue
        if not in_hunk or current_path is None or line.startswith(("+++ ", "\\ No newline")):
            continue
        if line.startswith("-"):
            evidence[current_path]["old_changed_lines"].add(old_line)
            last_old_line = old_line
            old_line += 1
        elif line.startswith("+"):
            evidence[current_path]["insertion_lines_after"].add(last_old_line)
        elif line.startswith(" "):
            last_old_line = old_line
            old_line += 1
        else:
            in_hunk = False
    return evidence


def java_methods(source_text: str) -> tuple[list[dict[str, Any]], bool]:
    if shutil.which("ctags") is None:
        return [], True
    with TemporaryDirectory(prefix="fixed-targets-java-") as directory:
        path = Path(directory) / "Source.java"
        path.write_text(source_text, encoding="utf-8", errors="replace")
        result = subprocess.run(
            [
                "ctags", "--output-format=json", "--fields=+neKSZ",
                "--kinds-Java=m", "--extras=+q", "-f", "-", str(path),
            ],
            text=True,
            encoding="utf-8",
            errors="replace",
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
        )
    if result.returncode != 0:
        return [], True
    tags: list[dict[str, Any]] = []
    parse_error = False
    for line in result.stdout.splitlines():
        try:
            item = json.loads(line)
        except json.JSONDecodeError:
            parse_error = True
            continue
        if item.get("_type") == "tag" and item.get("kind") == "method":
            tags.append(item)

    qualified: dict[tuple[int, str, str], str] = {}
    for item in tags:
        name = str(item.get("name") or "")
        if "." in name and "end" not in item:
            simple_name = name.rsplit(".", 1)[-1]
            qualified[(int(item.get("line") or 0), str(item.get("signature") or "()"), simple_name)] = name
    methods: list[dict[str, Any]] = []
    for item in tags:
        if "end" not in item:
            continue
        name = str(item.get("name") or "")
        parameters = re.sub(r"\s+", " ", str(item.get("signature") or "()"))
        if not name:
            continue
        start_line, end_line = int(item["line"]), int(item["end"])
        methods.append(
            {
                "language": "java",
                "kind": "method",
                "name": name,
                "qualified_name": qualified.get((start_line, parameters, name), name),
                "signature": f"{name}{parameters}",
                "start_line": start_line,
                "end_line": end_line,
            }
        )
    return methods, parse_error


def python_methods(source_text: str) -> tuple[list[dict[str, Any]], bool]:
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)
            root = ast.parse(source_text)
    except SyntaxError:
        return [], True
    methods: list[dict[str, Any]] = []

    def visit(nodes: list[ast.stmt], scopes: list[tuple[str, str]]) -> None:
        for node in nodes:
            if isinstance(node, ast.ClassDef):
                visit(node.body, [*scopes, ("class", node.name)])
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                start_line = min(
                    [node.lineno, *(item.lineno for item in node.decorator_list)]
                )
                scope_names = [name for _, name in scopes]
                inside_class = bool(scopes and scopes[-1][0] == "class")
                methods.append(
                    {
                        "language": "python",
                        "kind": "method" if inside_class else "function",
                        "name": node.name,
                        "qualified_name": ".".join([*scope_names, node.name]),
                        "signature": f"{node.name}({ast.unparse(node.args)})",
                        "start_line": start_line,
                        "end_line": node.end_lineno or node.lineno,
                    }
                )
                visit(node.body, [*scopes, ("function", node.name)])

    visit(root.body, [])
    return methods, False


def methods_in_source(language: str, source: str) -> tuple[list[dict[str, Any]], bool]:
    return java_methods(source) if language == "java" else python_methods(source)


def method_overlaps_patch(
    method: dict[str, Any],
    changed_lines: set[int],
    insertions: set[int],
) -> bool:
    start, end = method["start_line"], method["end_line"]
    # An insertion belongs to an existing method only when the insertion
    # boundary is strictly before its closing line.  This prevents a newly
    # added method between declarations from being assigned to its neighbor.
    return any(start <= line <= end for line in changed_lines) or any(
        start <= line < end for line in insertions
    )


def derive_fixed_targets(repo: Path, patch: dict[str, Any], language_scope: str) -> dict[str, Any]:
    base_commit = patch.get("base_commit")
    evidence_by_path = diff_evidence(str(patch.get("patch") or ""))
    files: list[str] = []
    methods: list[dict[str, Any]] = []
    seen_old_paths: set[str] = set()

    for changed_file in patch.get("changed_files") or []:
        old_path = changed_file.get("old_path")
        new_path = changed_file.get("new_path")
        candidate_path = old_path or new_path or ""
        if Path(candidate_path).suffix.lower() != LANGUAGE_SUFFIX[language_scope]:
            continue
        language = language_scope
        if not old_path:
            continue
        if str(old_path) in seen_old_paths:
            continue
        seen_old_paths.add(str(old_path))
        source = git_show(repo, str(base_commit), str(old_path)) if base_commit else None
        if source is None:
            continue
        evidence = evidence_by_path.get(
            str(old_path),
            {"old_changed_lines": set(), "insertion_lines_after": set()},
        )
        files.append(str(old_path))
        declarations, parse_error = methods_in_source(language, source)
        if parse_error:
            continue
        for declaration in declarations:
            if not method_overlaps_patch(
                declaration,
                evidence["old_changed_lines"],
                evidence["insertion_lines_after"],
            ):
                continue
            methods.append({"file_path": str(old_path), **declaration})

    return {"fixed_files": files, "fixed_methods": methods}


def attach_fixed_targets(repo: Path, patches: list[dict[str, Any]], language_scope: str) -> None:
    for patch in patches:
        fixed = derive_fixed_targets(repo, patch, language_scope)
        patch.update(fixed)
