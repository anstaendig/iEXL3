#!/usr/bin/env python3
import argparse
import ast
import io
import os
from pathlib import Path, PurePosixPath
import subprocess
import sys
import tokenize

C_FAMILY_EXTENSIONS = {".c", ".cpp", ".h", ".hpp", ".metal", ".mm", ".zig"}
YAML_EXTENSIONS = {".yaml", ".yml"}
C_RAW_PREFIXES = {"R", "u8R", "uR", "UR", "LR"}
C_CHAR_PREFIXES = {"u8", "u", "U", "L"}
SHELL_WORD_BREAKS = set(" \t\r\n;&|()<>`")


def line_number(text: str, index: int) -> int:
    return text.count("\n", 0, index) + 1


def previous_identifier(text: str, index: int) -> str:
    start = index
    while start > 0 and (text[start - 1].isalnum() or text[start - 1] in "_$"):
        start -= 1
    return text[start:index]


def check_swift(text: str, allow_tools_version: bool) -> list[tuple[int, str]]:
    issues: list[tuple[int, str]] = []
    i = 0
    n = len(text)
    if allow_tools_version and text.startswith("// swift-tools-version:"):
        end = text.find("\n")
        i = n if end == -1 else end + 1
    stack: list[tuple] = []
    while i < n:
        ch = text[i]
        if stack and stack[-1][0] == "str":
            if ch not in ('"', "\\", "\n"):
                i += 1
                continue
            _, hashes, multiline = stack[-1]
            if ch == '"':
                closing = ('"""' if multiline else '"') + ("#" * hashes)
                if multiline and hashes == 0 and text.startswith('""""', i):
                    i += 1
                    continue
                if text.startswith(closing, i):
                    stack.pop()
                    i += len(closing)
                    continue
            elif ch == "\\":
                escape = "\\" + ("#" * hashes)
                if text.startswith(escape, i):
                    after = i + len(escape)
                    if after < n and text[after] == "(":
                        stack.append(("interp", 0))
                        i = after + 1
                    else:
                        i = min(n, after + 1)
                    continue
            elif not multiline:
                stack.pop()
            i += 1
            continue

        if ch == "/":
            if text.startswith("//", i):
                issues.append((line_number(text, i), "line comment"))
                end = text.find("\n", i + 2)
                i = n if end == -1 else end + 1
                continue
            if text.startswith("/*", i):
                issues.append((line_number(text, i), "block comment"))
                i += 2
                depth = 1
                while i < n and depth > 0:
                    if text[i] == "/" and text.startswith("/*", i):
                        depth += 1
                        i += 2
                    elif text[i] == "*" and text.startswith("*/", i):
                        depth -= 1
                        i += 2
                    else:
                        i += 1
                continue

        elif ch == "#":
            j = i
            while j < n and text[j] == "#":
                j += 1
            hashes = j - i
            if text.startswith('"""', j):
                stack.append(("str", hashes, True))
                i = j + 3
                continue
            if j < n and text[j] == '"':
                stack.append(("str", hashes, False))
                i = j + 1
                continue
            if j < n and text[j] == "/":
                close_regex = "/" + ("#" * hashes)
                k = j + 1
                while k < n:
                    if text[k] == "\\":
                        k += 2
                        continue
                    if text[k] == "/" and text.startswith(close_regex, k):
                        k += len(close_regex)
                        break
                    k += 1
                i = k
                continue
            i = j
            continue

        elif ch == '"':
            if text.startswith('"""', i):
                stack.append(("str", 0, True))
                i += 3
            else:
                stack.append(("str", 0, False))
                i += 1
            continue

        elif stack and stack[-1][0] == "interp" and ch in ("(", ")"):
            if ch == "(":
                stack[-1] = ("interp", stack[-1][1] + 1)
            elif stack[-1][1] == 0:
                stack.pop()
            else:
                stack[-1] = ("interp", stack[-1][1] - 1)
            i += 1
            continue

        i += 1
    return issues


def check_c_family(text: str) -> list[tuple[int, str]]:
    issues: list[tuple[int, str]] = []
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if ch == "/":
            if text.startswith("//", i):
                issues.append((line_number(text, i), "line comment"))
                i += 2
                while i < n:
                    if text[i] == "\\" and i + 1 < n and text[i + 1] == "\n":
                        i += 2
                    elif text[i] == "\\" and i + 2 < n and text[i + 1 : i + 3] == "\r\n":
                        i += 3
                    elif text[i] == "\n":
                        i += 1
                        break
                    else:
                        i += 1
                continue
            if text.startswith("/*", i):
                issues.append((line_number(text, i), "block comment"))
                end = text.find("*/", i + 2)
                i = n if end == -1 else end + 2
                continue

        elif ch == '"':
            prefix = previous_identifier(text, i)
            if prefix in C_RAW_PREFIXES:
                j = i + 1
                while j < n and j - (i + 1) <= 16 and text[j] not in "()\\ \t\v\f\r\n":
                    j += 1
                if j < n and text[j] == "(":
                    closing = ")" + text[i + 1 : j] + '"'
                    end = text.find(closing, j + 1)
                    i = n if end == -1 else end + len(closing)
                    continue
            i += 1
            while i < n:
                if text[i] == "\\":
                    if i + 2 < n and text[i + 1 : i + 3] == "\r\n":
                        i += 3
                    else:
                        i = min(n, i + 2)
                elif text[i] in ('"', "\n"):
                    i += 1
                    break
                else:
                    i += 1
            continue

        if text[i] == "'":
            prefix = previous_identifier(text, i)
            if prefix and prefix not in C_CHAR_PREFIXES:
                i += 1
                continue
            i += 1
            while i < n:
                if text[i] == "\\":
                    i = min(n, i + 2)
                elif text[i] in ("'", "\n"):
                    i += 1
                    break
                else:
                    i += 1
            continue

        i += 1
    return issues


def check_python(text: str, label: str) -> list[tuple[int, str]]:
    issues: list[tuple[int, str]] = []
    try:
        for tok_type, tok_str, (srow, scol), _, _ in tokenize.generate_tokens(io.StringIO(text).readline):
            if tok_type == tokenize.COMMENT:
                if srow == 1 and scol == 0 and tok_str.startswith("#!"):
                    continue
                issues.append((srow, "comment"))
    except (tokenize.TokenError, IndentationError) as exc:
        lineno = exc.args[1][0] if len(exc.args) > 1 and isinstance(exc.args[1], tuple) else 1
        issues.append((lineno, "tokenize error"))

    try:
        tree = ast.parse(text, filename=label)
    except SyntaxError as exc:
        issues.append((exc.lineno or 1, "syntax error"))
    else:
        for node in ast.walk(tree):
            if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
                issues.append((node.lineno, "docstring"))

    return sorted(set(issues))


def skip_single_quoted(text: str, start: int, allow_escapes: bool) -> int:
    i = start
    n = len(text)
    while i < n:
        if allow_escapes and text[i] == "\\":
            i = min(n, i + 2)
        elif text[i] == "'":
            return i + 1
        else:
            i += 1
    return n


def check_shell(text: str) -> list[tuple[int, str]]:
    issues: list[tuple[int, str]] = []
    i = 0
    n = len(text)
    if text.startswith("#!"):
        end = text.find("\n")
        i = n if end == -1 else end + 1

    stack: list[tuple] = []
    while i < n:
        mode = stack[-1][0] if stack else "top"

        if mode == "dq":
            if text[i] == "\\":
                i = min(n, i + 2)
            elif text[i] == '"':
                stack.pop()
                i += 1
            elif text.startswith("${", i):
                stack.append(("brace", 0))
                i += 2
            elif text.startswith("$(", i):
                stack.append(("cmd", 0))
                i += 2
            else:
                i += 1
            continue

        if mode == "brace":
            if text[i] == "\\":
                i = min(n, i + 2)
            elif text[i] == "'":
                i = skip_single_quoted(text, i + 1, False)
            elif text.startswith("$'", i):
                i = skip_single_quoted(text, i + 2, True)
            elif text[i] == '"':
                stack.append(("dq",))
                i += 1
            elif text.startswith("$(", i):
                stack.append(("cmd", 0))
                i += 2
            elif text[i] == "{":
                stack[-1] = ("brace", stack[-1][1] + 1)
                i += 1
            elif text[i] == "}":
                if stack[-1][1] == 0:
                    stack.pop()
                else:
                    stack[-1] = ("brace", stack[-1][1] - 1)
                i += 1
            else:
                i += 1
            continue

        if text[i] == "\\":
            i = min(n, i + 2)
            continue
        if text[i] == "'":
            i = skip_single_quoted(text, i + 1, False)
            continue
        if text.startswith("$'", i):
            i = skip_single_quoted(text, i + 2, True)
            continue
        if text.startswith('$"', i):
            stack.append(("dq",))
            i += 2
            continue
        if text[i] == '"':
            stack.append(("dq",))
            i += 1
            continue
        if text.startswith("${", i):
            stack.append(("brace", 0))
            i += 2
            continue
        if text.startswith("$(", i):
            stack.append(("cmd", 0))
            i += 2
            continue
        if text.startswith("$#", i):
            i += 2
            continue

        if mode == "cmd":
            if text[i] == "(":
                stack[-1] = ("cmd", stack[-1][1] + 1)
                i += 1
                continue
            if text[i] == ")":
                if stack[-1][1] == 0:
                    stack.pop()
                else:
                    stack[-1] = ("cmd", stack[-1][1] - 1)
                i += 1
                continue

        if text[i] == "#" and (i == 0 or text[i - 1] in SHELL_WORD_BREAKS):
            issues.append((line_number(text, i), "comment"))
            end = text.find("\n", i + 1)
            i = n if end == -1 else end + 1
            continue

        i += 1
    return issues


def check_yaml(text: str) -> list[tuple[int, str]]:
    issues: list[tuple[int, str]] = []
    i = 0
    n = len(text)
    while i < n:
        if text[i] == "'" and (i == 0 or text[i - 1] in " \t\r\n[{,:-?="):
            i += 1
            while i < n:
                if text.startswith("''", i):
                    i += 2
                elif text[i] == "'":
                    i += 1
                    break
                else:
                    i += 1
            continue

        if text[i] == '"' and (i == 0 or text[i - 1] in " \t\r\n[{,:-?="):
            i += 1
            while i < n:
                if text[i] == "\\":
                    i = min(n, i + 2)
                elif text[i] == '"':
                    i += 1
                    break
                else:
                    i += 1
            continue

        if text[i] == "#" and (i == 0 or text[i - 1] in " \t\r\n"):
            issues.append((line_number(text, i), "comment"))
            end = text.find("\n", i + 1)
            i = n if end == -1 else end + 1
            continue

        i += 1
    return issues


def classify(rel_path: str) -> str | None:
    posix = PurePosixPath(rel_path)
    ext = posix.suffix.lower()
    if ext == ".swift":
        return "swift"
    if ext in C_FAMILY_EXTENSIONS:
        return "c"
    if ext == ".py":
        return "python"
    if ext in {".sh", ".command"} or (len(posix.parts) >= 2 and posix.parts[0] == ".githooks"):
        return "shell"
    if ext in YAML_EXTENSIONS:
        return "yaml"
    return None


def check_text(text: str, rel_path: str, kind: str) -> list[tuple[int, str]]:
    if kind == "swift":
        return check_swift(text, rel_path == "Package.swift")
    if kind == "c":
        return check_c_family(text)
    if kind == "python":
        return check_python(text, rel_path)
    if kind == "shell":
        return check_shell(text)
    if kind == "yaml":
        return check_yaml(text)
    return []


def git_root() -> Path:
    out = subprocess.check_output(["git", "rev-parse", "--show-toplevel"], text=True)
    return Path(out.strip())


def tracked_paths(root: Path, staged: bool) -> list[str]:
    cmd = (
        ["git", "diff", "--cached", "--name-only", "--diff-filter=ACM", "-z"]
        if staged
        else ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"]
    )
    raw = subprocess.check_output(cmd, cwd=root)
    return [entry.decode("utf-8") for entry in raw.split(b"\0") if entry]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--staged", action="store_true")
    parser.add_argument("paths", nargs="*")
    args = parser.parse_args()

    if args.paths:
        root = Path.cwd()
        candidates = [(Path(p), p) for p in args.paths]
    else:
        root = git_root()
        candidates = [(root / rel, rel) for rel in tracked_paths(root, args.staged)]

    checked = 0
    violations = 0
    for full_path, rel_path in candidates:
        norm_rel = rel_path.replace(os.sep, "/")
        kind = classify(norm_rel)
        if kind is None:
            continue
        if args.staged and not args.paths:
            raw = subprocess.check_output(["git", "show", f":{norm_rel}"], cwd=root)
            text = raw.decode("utf-8")
        else:
            if not full_path.is_file():
                continue
            text = full_path.read_text(encoding="utf-8")
        checked += 1
        for lineno, reason in check_text(text, norm_rel, kind):
            print(f"{norm_rel}:{lineno}: {reason}")
            violations += 1

    if violations:
        return 1
    print(f"Checked {checked} files: 0 comments.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
