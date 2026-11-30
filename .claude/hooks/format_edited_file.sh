#!/usr/bin/env bash
# PostToolUse hook for Edit/Write: formats the edited file with the project's
# formatter (ruff for Python, clang-format for C++), so CLAUDE.md need not ask.
# Reads the tool-call JSON on stdin; files outside the project's own code
# (subtrees/, target/) are skipped. Formatter failures are reported, not fatal.
set -u

file=$(jq -r '.tool_input.file_path // empty')
[[ -f "$file" ]] || exit 0
[[ "$file" == */subtrees/* || "$file" == */target/* ]] && exit 0

case "$file" in
  *.py)
    ruff check --fix --quiet --force-exclude "$file" >&2
    ruff format --quiet --force-exclude "$file" >&2
    ;;
  *.cpp | *.cc | *.h | *.hpp | *.inl | *.cu | *.cuh)
    clang-format -i "$file" >&2
    ;;
esac
exit 0
