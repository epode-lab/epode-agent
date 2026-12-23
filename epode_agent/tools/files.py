"""Workspace file tools with a change journal.

Every path is resolved inside one root folder (symbolic links included); anything outside is refused. Writes follow three rules that
prevent the usual agent mistakes:

  * an existing file must have been read (or written) in this session before it is overwritten, so the model never replaces a file
    it has not seen;
  * `edit_file` replaces an exact text that must occur exactly once (or every occurrence with replace_all), and on a miss it says
    why and shows the closest lines, so a wrong guess is visible instead of silently editing the wrong place;
  * every change is journaled: `Workspace.diff()` shows all changes as a unified diff and `Workspace.undo()` reverts them in order.
    Deleted files go to a trash folder inside the workspace, so nothing is lost.
"""
from __future__ import annotations

import difflib
import fnmatch
import os
import re
import shutil
import threading
import time
from dataclasses import dataclass
from typing import List, Optional

from .base import Param, tool

TRASH = ".epode_trash"
SKIP_DIRS = {".git", "__pycache__", "node_modules", ".venv", TRASH, ".mypy_cache", ".pytest_cache"}
MAX_READ_BYTES = 2_000_000


@dataclass
class Change:
    path: str               # relative to the root
    before: Optional[str]   # None = the file did not exist
    after: Optional[str]    # None = the file was deleted
    tool: str
    time: float


class Workspace:
    def __init__(self, root: str, read_before_write: bool = True):
        os.makedirs(root, exist_ok=True)
        self.root = os.path.realpath(root)
        self.read_before_write = read_before_write
        self.seen = set()               # files read or written in this session
        self.journal: List[Change] = []
        self.lock = threading.RLock()

    # ------------------------------------------------------------ paths
    def resolve(self, path: str) -> str:
        if path is None or not str(path).strip():
            raise ValueError("empty path")
        s = str(path).strip()
        p = os.path.realpath(s if os.path.isabs(s) else os.path.join(self.root, s))
        if p != self.root and not p.startswith(self.root + os.sep):
            raise PermissionError(f"{path!r} is outside the workspace")
        if TRASH in os.path.relpath(p, self.root).split(os.sep):
            raise PermissionError("the trash folder is not part of the workspace")
        return p

    def rel(self, p: str) -> str:
        return os.path.relpath(p, self.root)

    def text(self, path: str) -> Optional[str]:
        p = self.resolve(path)
        if not os.path.isfile(p):
            return None
        with open(p, "rb") as f:
            b = f.read(MAX_READ_BYTES + 1)
        if b"\0" in b[:8192]:
            raise ValueError(f"{path} is a binary file")
        return b.decode("utf-8", errors="replace")

    # ------------------------------------------------------------ journal
    def _record(self, rel, before, after, tool_name):
        self.journal.append(Change(rel, before, after, tool_name, time.time()))

    def _write(self, p, content):
        os.makedirs(os.path.dirname(p), exist_ok=True)
        tmp = p + ".epode_tmp"
        with open(tmp, "w", encoding="utf-8", newline="") as f:
            f.write(content)
        os.replace(tmp, p)              # atomic: a crash never leaves half a file

    def changed_files(self) -> List[str]:
        out = []
        for c in self.journal:
            if c.path not in out:
                out.append(c.path)
        return out

    def diff(self, path: Optional[str] = None) -> str:
        """Unified diff of every journaled change (first state -> current state), per file."""
        first, last = {}, {}
        for c in self.journal:
            if path and c.path != path:
                continue
            first.setdefault(c.path, c.before)
            last[c.path] = c.after
        out = []
        for p in first:
            a, b = first[p] or "", last[p] or ""
            if a == b and (first[p] is None) == (last[p] is None):
                continue
            out += difflib.unified_diff(a.splitlines(True), b.splitlines(True), "a/" + p if first[p] is not None else "/dev/null",
                                        "b/" + p if last[p] is not None else "/dev/null")
        return "".join(x if x.endswith("\n") else x + "\n" for x in out)

    def undo(self, steps: int = 1) -> List[str]:
        """Revert the last `steps` changes; returns the paths restored."""
        done = []
        with self.lock:
            for _ in range(min(steps, len(self.journal))):
                c = self.journal.pop()
                p = os.path.join(self.root, c.path)
                if c.before is None:
                    if os.path.exists(p):
                        os.remove(p)
                else:
                    self._write(p, c.before)
                done.append(c.path)
        return done

    # ------------------------------------------------------------ tools
    def tools(self, writable: bool = True):
        ws = self

        @tool("Read a text file of the workspace. Lines come numbered; use offset and limit to page through a long file.",
              path=("string", "file path relative to the workspace"),
              offset=("integer", "first line to show, counted from 1", 1),
              limit=("integer", "number of lines to show", 400))
        def read_file(path, offset=1, limit=400):
            t = ws.text(path)
            if t is None:
                p = ws.resolve(path)
                if os.path.isdir(p):
                    return f"error: {path} is a folder; use list_files"
                return f"error: {path} does not exist" + _near(ws, path)
            ws.seen.add(ws.rel(ws.resolve(path)))
            lines = t.splitlines()
            if not lines:
                return f"({path} is empty)"
            offset = max(1, int(offset))
            limit = max(1, min(int(limit), 2000))
            chunk = lines[offset - 1:offset - 1 + limit]
            body = "\n".join(f"{i:>6}\t{ln[:2000]}" for i, ln in enumerate(chunk, offset))
            more = len(lines) - (offset - 1 + len(chunk))
            return body + (f"\n... ({more} more lines; read with offset={offset + len(chunk)})" if more > 0 else "")

        @tool("List the files of the workspace or of one folder, optionally filtered by a glob pattern such as '*.py' or 'docs/**/*.md'.",
              folder=("string", "folder relative to the workspace", "."),
              pattern=("string", "glob pattern on the relative path", "*"))
        def list_files(folder=".", pattern="*"):
            base = ws.resolve(folder)
            if not os.path.isdir(base):
                return f"error: {folder} is not a folder"
            out = []
            for d, dirs, fs in os.walk(base):
                dirs[:] = sorted(x for x in dirs if x not in SKIP_DIRS)
                for f in sorted(fs):
                    r = ws.rel(os.path.join(d, f))
                    if fnmatch.fnmatch(r, pattern) or fnmatch.fnmatch(f, pattern):
                        out.append(r)
                    if len(out) >= 1000:
                        return "\n".join(out) + "\n(first 1000 files)"
            return "\n".join(out) or "(no files)"

        @tool("Search the workspace files for a regular expression; returns path:line: text for each match.",
              pattern=("string", "regular expression (Python syntax)"),
              folder=("string", "folder to search", "."),
              glob=("string", "only files whose name matches this glob, e.g. '*.py'", "*"),
              ignore_case=("boolean", "case-insensitive search", False))
        def grep(pattern, folder=".", glob="*", ignore_case=False):
            try:
                rx = re.compile(pattern, re.I if ignore_case else 0)
            except re.error as e:
                return f"error: bad regular expression: {e}"
            base = ws.resolve(folder)
            hits = []
            for d, dirs, fs in os.walk(base):
                dirs[:] = sorted(x for x in dirs if x not in SKIP_DIRS)
                for f in sorted(fs):
                    if not fnmatch.fnmatch(f, glob):
                        continue
                    p = os.path.join(d, f)
                    try:
                        t = ws.text(ws.rel(p))
                    except (ValueError, OSError):
                        continue
                    if t is None:
                        continue
                    for i, ln in enumerate(t.splitlines(), 1):
                        if rx.search(ln):
                            hits.append(f"{ws.rel(p)}:{i}: {ln.strip()[:200]}")
                            if len(hits) >= 200:
                                return "\n".join(hits) + "\n(first 200 matches)"
            return "\n".join(hits) if hits else "(no match)"

        tools = [read_file, list_files, grep]
        if not writable:
            return tools

        @tool("Create a file or replace its whole content. An existing file must be read first.", kind="write",
              path=("string", "file path relative to the workspace"), content=("string", "the complete new content"))
        def write_file(path, content):
            with ws.lock:
                p = ws.resolve(path)
                r = ws.rel(p)
                if os.path.isdir(p):
                    return f"error: {path} is a folder"
                before = ws.text(path)
                if before is not None and ws.read_before_write and r not in ws.seen:
                    return f"error: {path} already exists; read it with read_file before replacing it (or change it with edit_file)"
                ws._write(p, content)
                ws.seen.add(r)
                ws._record(r, before, content, "write_file")
                n = content.count("\n") + (0 if content.endswith("\n") or not content else 1)
                return f"{'replaced' if before is not None else 'created'} {r} ({n} lines)"

        @tool("Replace an exact piece of text in a file. old_text must match the file exactly (spaces and line breaks included) and occur "
              "exactly once, unless replace_all is true. To insert, include a neighbouring line in old_text and repeat it in new_text.",
              kind="write",
              path=("string", "file path relative to the workspace"),
              old_text=("string", "the exact text to replace"),
              new_text=("string", "the text to put in its place"),
              replace_all=("boolean", "replace every occurrence", False))
        def edit_file(path, old_text, new_text, replace_all=False):
            with ws.lock:
                before = ws.text(path)
                if before is None:
                    return f"error: {path} does not exist" + _near(ws, path)
                if old_text == "":
                    return "error: old_text is empty; to write a whole file use write_file"
                if old_text == new_text:
                    return "error: old_text and new_text are the same"
                n = before.count(old_text)
                if n == 0:
                    alt = _normalised_match(before, old_text)
                    if alt is not None and (replace_all or before.count(alt) == 1):
                        old_text, n = alt, before.count(alt)       # only line-ending or trailing-space differences
                    else:
                        return "error: old_text was not found in " + path + _closest(before, old_text)
                if n > 1 and not replace_all:
                    lines = [i + 1 for i, ln in enumerate(before.splitlines()) if old_text.splitlines()[0] in ln][:10] if old_text.strip() else []
                    return (f"error: old_text occurs {n} times in {path} (lines {', '.join(map(str, lines))}); add surrounding text to make "
                            "it unique, or set replace_all")
                after = before.replace(old_text, new_text) if replace_all else before.replace(old_text, new_text, 1)
                p = ws.resolve(path)
                ws._write(p, after)
                ws.seen.add(ws.rel(p))
                ws._record(ws.rel(p), before, after, "edit_file")
                return f"edited {ws.rel(p)}: {n if replace_all else 1} replacement(s)\n" + _snippet(after, new_text)

        @tool("Delete a file (it is moved to the workspace trash and can be restored with undo).", kind="write",
              path=("string", "file path relative to the workspace"))
        def delete_file(path):
            with ws.lock:
                p = ws.resolve(path)
                before = ws.text(path)
                if before is None:
                    return f"error: {path} is not a file"
                dst = os.path.join(ws.root, TRASH, f"{int(time.time() * 1000)}_{os.path.basename(p)}")
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                shutil.move(p, dst)
                ws._record(ws.rel(p), before, None, "delete_file")
                return f"deleted {ws.rel(p)}"

        @tool("Show every change made to the workspace in this session as a unified diff.", path=("string", "only this file", ""))
        def show_changes(path=""):
            d = ws.diff(path or None)
            return d or "(no changes)"

        @tool("Undo the most recent change(s) to the workspace.", kind="write", steps=("integer", "how many changes to undo", 1))
        def undo(steps=1):
            done = ws.undo(int(steps))
            return ("undid changes to " + ", ".join(done)) if done else "(nothing to undo)"

        return tools + [write_file, edit_file, delete_file, show_changes, undo]


def _near(ws: Workspace, path: str) -> str:
    """Suggest existing files with a similar name."""
    name = os.path.basename(str(path))
    cands = []
    for d, dirs, fs in os.walk(ws.root):
        dirs[:] = [x for x in dirs if x not in SKIP_DIRS]
        cands += [ws.rel(os.path.join(d, f)) for f in fs]
        if len(cands) > 5000:
            break
    m = difflib.get_close_matches(name, [os.path.basename(c) for c in cands], n=3, cutoff=0.6)
    full = [c for c in cands if os.path.basename(c) in m][:3]
    return f"; similar files: {', '.join(full)}" if full else ""


def _normalised_match(text: str, old: str) -> Optional[str]:
    """If old_text differs from a passage of the file only by line endings or trailing spaces, return that passage."""

    def norm(s):
        return "\n".join(ln.rstrip() for ln in s.replace("\r\n", "\n").split("\n"))
    t_lines, o_lines = text.split("\n"), norm(old).split("\n")
    k = len(o_lines)
    for i in range(len(t_lines) - k + 1):
        win = "\n".join(t_lines[i:i + k])
        if norm(win) == "\n".join(o_lines):
            return win
    return None


def _closest(text: str, old: str) -> str:
    first = next((ln for ln in old.splitlines() if ln.strip()), "").strip()
    if not first:
        return ""
    lines = text.splitlines()
    scored = sorted(((difflib.SequenceMatcher(None, first, ln.strip()).ratio(), i) for i, ln in enumerate(lines)), reverse=True)[:3]
    good = [(r, i) for r, i in scored if r > 0.5]
    if not good:
        return "; read the file first to copy the exact text"
    return "; the closest lines are:\n" + "\n".join(f"{i + 1:>6}\t{lines[i]}" for _, i in sorted(good, key=lambda x: x[1]))


def _snippet(text: str, new: str, ctx: int = 2) -> str:
    if not new:
        return ""
    i = text.find(new)
    if i < 0:
        return ""
    start = text.count("\n", 0, i)
    end = start + new.count("\n")
    lines = text.splitlines()
    lo, hi = max(0, start - ctx), min(len(lines), end + ctx + 1)
    return "\n".join(f"{j + 1:>6}\t{lines[j]}" for j in range(lo, hi))


__all__ = ["Workspace", "Change", "Param"]
