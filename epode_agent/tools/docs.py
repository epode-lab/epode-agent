"""Document tools on top of the workspace: structure-aware editing of Markdown, and reading / editing Word (.docx) files.

Markdown: `outline` lists the headings with their line numbers; `replace_section` swaps the body under one heading (up to the next
heading of the same or a higher level) and `insert_section` adds a new section after one. These are journaled like any other write.

Word: `read_docx` returns the paragraphs (numbered) and tables as text; `edit_docx` replaces an exact text inside one paragraph,
keeping the paragraph's style. They need python-docx; without it the tools say so. A .docx change is journaled as a binary-safe copy:
undo restores the previous file.
"""
from __future__ import annotations

import os
import re
import shutil
import time

from .base import tool
from .files import TRASH, Workspace

HEAD = re.compile(r"^(#{1,6})\s+(.*?)\s*#*\s*$")


def _sections(text):
    """[(level, title, start_line_index, end_line_index_exclusive)] for every Markdown heading outside code fences."""
    lines, heads, fence = text.split("\n"), [], False
    for i, ln in enumerate(lines):
        if ln.strip().startswith("```"):
            fence = not fence
        if not fence:
            m = HEAD.match(ln)
            if m:
                heads.append((len(m.group(1)), m.group(2), i))
    out = []
    for k, (lv, title, i) in enumerate(heads):
        end = len(lines)
        for lv2, _, j in heads[k + 1:]:
            if lv2 <= lv:
                end = j
                break
        out.append((lv, title, i, end))
    return out


def _find(secs, heading):
    h = heading.strip().lstrip("#").strip().lower()
    exact = [s for s in secs if s[1].lower() == h]
    if len(exact) == 1:
        return exact[0], None
    if len(exact) > 1:
        return None, f"error: {len(exact)} headings are called {heading!r}; use the line number form 'L<n>' from outline"
    part = [s for s in secs if h in s[1].lower()]
    if len(part) == 1:
        return part[0], None
    titles = ", ".join(repr(s[1]) for s in secs[:30])
    return None, f"error: no single heading matches {heading!r}; headings are: {titles}"


def doc_tools(ws: Workspace, writable: bool = True):
    @tool("List the headings of a Markdown file with their levels and line numbers.", path=("string", "Markdown file"))
    def outline(path):
        t = ws.text(path)
        if t is None:
            return f"error: {path} does not exist"
        ws.seen.add(ws.rel(ws.resolve(path)))
        secs = _sections(t)
        return "\n".join(f"L{i + 1}\t{'#' * lv} {title}\t({end - i} lines)" for lv, title, i, end in secs) or "(no headings)"

    def locate(secs, heading):
        m = re.fullmatch(r"L(\d+)", heading.strip())
        if m:
            hit = [s for s in secs if s[2] + 1 == int(m.group(1))]
            return (hit[0], None) if hit else (None, f"error: no heading on line {m.group(1)}")
        return _find(secs, heading)

    tools = [outline]
    if writable:
        @tool("Replace the body of one Markdown section (the text under the heading, up to the next heading of the same or a higher "
              "level). The heading line itself stays unless new_heading is given.", kind="write",
              path=("string", "Markdown file"), heading=("string", "heading text, or 'L<line>' from outline"),
              body=("string", "new body text (without the heading)"), new_heading=("string", "optional new heading text", ""))
        def replace_section(path, heading, body, new_heading=""):
            with ws.lock:
                t = ws.text(path)
                if t is None:
                    return f"error: {path} does not exist"
                lines = t.split("\n")
                sec, err = locate(_sections(t), heading)
                if err:
                    return err
                lv, title, i, end = sec
                head = lines[i] if not new_heading else "#" * lv + " " + new_heading.strip().lstrip("#").strip()
                new_body = body.strip("\n").split("\n") if body.strip() else []
                tail = lines[end:]
                block = [head, ""] + new_body + ([""] if tail else [])
                after = "\n".join(lines[:i] + block + tail)
                p = ws.resolve(path)
                ws._write(p, after)
                ws.seen.add(ws.rel(p))
                ws._record(ws.rel(p), t, after, "replace_section")
                return f"replaced section {title!r} of {ws.rel(p)} ({len(new_body)} lines)"

        @tool("Insert a new Markdown section right after an existing section (or at the end of the file if after is empty).",
              kind="write", path=("string", "Markdown file"), title=("string", "new heading text"),
              body=("string", "section body"), after=("string", "heading to insert after, or empty for the end", ""),
              level=("integer", "heading level 1-6; 0 = same level as the section it follows", 0))
        def insert_section(path, title, body, after="", level=0):
            with ws.lock:
                t = ws.text(path)
                if t is None:
                    return f"error: {path} does not exist"
                lines, secs = t.split("\n"), _sections(t)
                if after:
                    sec, err = locate(secs, after)
                    if err:
                        return err
                    lv, _, _, end = sec
                else:
                    lv, end = (secs[-1][0] if secs else 2), len(lines)
                lv = level if 1 <= int(level) <= 6 else lv
                while end > 0 and end <= len(lines) and lines[end - 1].strip() == "":
                    end -= 1
                block = ["", "#" * lv + " " + title.strip().lstrip("#").strip(), ""] + body.strip("\n").split("\n")
                rest = lines[end:]
                after_txt = "\n".join(lines[:end] + block + ([""] + [x for x in rest] if rest and any(x.strip() for x in rest) else [""]))
                p = ws.resolve(path)
                ws._write(p, after_txt)
                ws.seen.add(ws.rel(p))
                ws._record(ws.rel(p), t, after_txt, "insert_section")
                return f"inserted section {title!r} in {ws.rel(p)}"

        tools += [replace_section, insert_section]

    @tool("Read a Word document (.docx): numbered paragraphs, then tables as rows of cells.", path=("string", ".docx file"))
    def read_docx(path):
        Document = _docx()
        if isinstance(Document, str):
            return Document
        d = Document(ws.resolve(path))
        ws.seen.add(ws.rel(ws.resolve(path)))
        out = [f"[{i}] ({p.style.name}) {p.text}" for i, p in enumerate(d.paragraphs) if p.text.strip()]
        for k, tb in enumerate(d.tables):
            out.append(f"--- table {k + 1}")
            out += [" | ".join(c.text.strip() for c in row.cells) for row in tb.rows]
        return "\n".join(out) or "(empty document)"

    tools.append(read_docx)
    if writable:
        @tool("Replace an exact text inside the paragraphs of a Word document (.docx), keeping each paragraph's style.", kind="write",
              path=("string", ".docx file"), old_text=("string", "exact text to replace"), new_text=("string", "replacement"),
              replace_all=("boolean", "replace every occurrence", False))
        def edit_docx(path, old_text, new_text, replace_all=False):
            Document = _docx()
            if isinstance(Document, str):
                return Document
            with ws.lock:
                p = ws.resolve(path)
                d = Document(p)
                paras = [x for x in d.paragraphs] + [x for tb in d.tables for row in tb.rows for c in row.cells for x in c.paragraphs]
                hits = [x for x in paras if old_text in x.text]
                n = sum(x.text.count(old_text) for x in hits)
                if n == 0:
                    return f"error: old_text was not found in {path}"
                if n > 1 and not replace_all:
                    return f"error: old_text occurs {n} times; add surrounding text or set replace_all"
                for x in hits:
                    new = x.text.replace(old_text, new_text) if replace_all else x.text.replace(old_text, new_text, 1)
                    for r in x.runs[1:]:
                        r.text = ""
                    if x.runs:
                        x.runs[0].text = new
                    else:
                        x.add_run(new)
                    if not replace_all:
                        break
                backup = os.path.join(ws.root, TRASH, f"{int(time.time() * 1000)}_{os.path.basename(p)}")
                os.makedirs(os.path.dirname(backup), exist_ok=True)
                shutil.copy2(p, backup)
                d.save(p)
                ws._record(ws.rel(p), f"<docx backup {backup}>", f"<docx edited: {old_text!r} -> {new_text!r}>", "edit_docx")
                return f"edited {ws.rel(p)}: {n if replace_all else 1} replacement(s)"

        tools.append(edit_docx)
    return tools


def _docx():
    try:
        from docx import Document
        return Document
    except ImportError:
        return "error: python-docx is not installed (pip install python-docx)"
