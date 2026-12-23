"""Tools, toolbox argument handling, permissions, workspace journal."""
import json
import os

import pytest

from epode_agent import READ_ONLY, Policy, Toolbox, Workspace, calculator, default_toolbox, doc_tools, tool

FULL = ("read", "write", "exec")


def tb_for(tmp_path, **kw):
    kw.setdefault("allow", FULL)
    return default_toolbox(str(tmp_path), **kw)


def call(tb, name, **args):
    return tb.call(name, args)


# ------------------------------------------------------------------ toolbox
def test_argument_errors_are_text():
    tb = Toolbox([calculator])
    assert call(tb, "nope").text.startswith("error: unknown tool")
    assert "Did you mean 'calculator'" in tb.call("calc", {}).text
    assert tb.call("calculator", "{bad").text.startswith("error: the arguments are not valid JSON")
    assert tb.call("calculator", []).text.startswith("error: the arguments must be a JSON object")
    assert tb.call("calculator", {}).text.startswith("error: missing argument")
    assert "unknown argument" in tb.call("calculator", {"expression": "1", "x": 2}).text
    assert not tb.call("calculator", {"expression": "__import__('os')"}).ok


def test_coercion_and_types():
    @tool("t", n=("integer", "n"), flag=("boolean", "f", False), xs=("array", "xs", None))
    def t(n, flag=False, xs=None):
        return json.dumps([n, flag, xs])
    tb = Toolbox([t])
    assert tb.call("t", {"n": "3", "flag": "true", "xs": "a"}).text == '[3, true, ["a"]]'
    assert tb.call("t", {"n": 2.0}).text == "[2, false, null]"
    assert "must be a integer" in tb.call("t", {"n": "x"}).text
    assert "must be a integer" in tb.call("t", {"n": True}).text


def test_output_is_clipped():
    @tool("big")
    def big():
        return "x" * 50000
    r = Toolbox([big], max_output_chars=1000).call("big", {})
    assert len(r.text) < 1200 and "characters cut" in r.text


@pytest.mark.parametrize("expr,want", [("(17 * 23) / 4", "97.75"), ("2^10", "1024"), ("sqrt(16) + pi - pi", "4"), ("7 // 2", "3"),
                                       ("factorial(5)", "120"), ("0.1 + 0.2", "0.3")])
def test_calculator(expr, want):
    assert Toolbox([calculator]).call("calculator", {"expression": expr}).text == want


def test_policy_blocks_kinds_and_asks(tmp_path):
    tb = tb_for(tmp_path, allow=("read",))
    assert "permission denied" in call(tb, "write_file", path="a.txt", content="x").text
    assert [s["function"]["name"] for s in tb.schemas()] == ["read_file", "list_files", "grep", "show_changes", "outline", "read_docx",
                                                              "calculator", "update_plan"]
    asked = []
    tb2 = tb_for(tmp_path, confirm=("write",), ask=lambda n, k, a: asked.append(n) or False)
    assert "declined" in call(tb2, "write_file", path="a.txt", content="x").text and asked == ["write_file"]
    assert READ_ONLY.allow == ("read",) and isinstance(Policy(), Policy)


def test_defaults_allow_reading_only(tmp_path):
    """Nothing but `read` runs unless the caller names more: Policy(), Toolbox(...) and default_toolbox(...) all start read-only."""
    assert Policy().allow == ("read",)
    (tmp_path / "a.txt").write_text("one\n")
    tb = default_toolbox(str(tmp_path))
    assert {s["function"]["name"] for s in tb.schemas()} == {"read_file", "list_files", "grep", "show_changes", "outline", "read_docx",
                                                             "calculator", "update_plan"}
    assert call(tb, "read_file", path="a.txt").ok and call(tb, "calculator", expression="2+2").text == "4"
    for name, args in (("write_file", dict(path="b.txt", content="x")), ("edit_file", dict(path="a.txt", old_text="one", new_text="two")),
                       ("delete_file", dict(path="a.txt")), ("run_command", dict(command="touch c.txt")), ("python", dict(code="print(1)"))):
        r = tb.call(name, args)
        assert not r.ok and "permission denied" in r.text, name
    assert sorted(p.name for p in tmp_path.iterdir()) == ["a.txt"] and (tmp_path / "a.txt").read_text() == "one\n"

    @tool("Run something.", kind="exec")
    def run_it():
        return "ran"
    assert "permission denied" in Toolbox([run_it]).call("run_it").text                      # a bare Toolbox is read-only too
    assert Toolbox([run_it], Policy(allow=("read", "exec"))).call("run_it").text == "ran"
    with pytest.raises(ValueError, match="unknown tool kind"):
        Policy(allow=("read", "all"))


def test_exec_environment_drops_secrets(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "placeholder-not-a-key")
    tb = tb_for(tmp_path)
    assert call(tb, "python", code="import os\nprint('OPENAI_API_KEY' in os.environ)").text == "False"
    assert call(tb, "run_command", command="echo ${OPENAI_API_KEY:-unset}").text == "unset"


# ------------------------------------------------------------------ files
def test_read_write_edit_flow(tmp_path):
    tb = tb_for(tmp_path)
    assert call(tb, "write_file", path="src/a.py", content="x = 1\ny = 2\n").text.startswith("created src/a.py")
    (tmp_path / "b.txt").write_text("hello\nworld\n")
    assert "read it with read_file before replacing" in call(tb, "write_file", path="b.txt", content="new").text
    r = call(tb, "read_file", path="b.txt")
    assert r.text.splitlines()[0].split("\t") == ["     1", "hello"]
    assert call(tb, "write_file", path="b.txt", content="new\n").text.startswith("replaced b.txt")
    assert call(tb, "edit_file", path="src/a.py", old_text="y = 2", new_text="y = 3").ok
    assert (tmp_path / "src/a.py").read_text() == "x = 1\ny = 3\n"


def test_edit_errors_are_helpful(tmp_path):
    tb = tb_for(tmp_path)
    (tmp_path / "c.py").write_text("def f():\n    return 1\n\ndef g():\n    return 1\n")
    t = call(tb, "edit_file", path="c.py", old_text="return 1", new_text="return 2").text
    assert "occurs 2 times" in t and "lines 2, 5" in t
    t = call(tb, "edit_file", path="c.py", old_text="def ff():", new_text="x").text
    assert "not found" in t and "closest lines" in t and "def f():" in t
    assert "does not exist" in call(tb, "edit_file", path="nope.py", old_text="a", new_text="b").text
    assert call(tb, "edit_file", path="c.py", old_text="return 1", new_text="return 2", replace_all=True).ok
    assert (tmp_path / "c.py").read_text().count("return 2") == 2


def test_edit_tolerates_trailing_spaces(tmp_path):
    tb = tb_for(tmp_path)
    (tmp_path / "d.txt").write_text("alpha  \nbeta\n")
    assert call(tb, "edit_file", path="d.txt", old_text="alpha\nbeta", new_text="gamma\nbeta").ok
    assert (tmp_path / "d.txt").read_text() == "gamma\nbeta\n"


def test_paths_stay_inside(tmp_path):
    tb = tb_for(tmp_path / "ws")
    for bad in ("../x.txt", "/etc/passwd", "a/../../x"):
        assert "outside the workspace" in call(tb, "read_file", path=bad).text
    os.symlink("/etc", tmp_path / "ws" / "link")
    assert "outside the workspace" in call(tb, "read_file", path="link/passwd").text


def test_list_grep_read_paging(tmp_path):
    tb = tb_for(tmp_path)
    (tmp_path / "pkg").mkdir()
    (tmp_path / "pkg/m.py").write_text("\n".join(f"line {i}" for i in range(1, 501)) + "\nTARGET = 7\n")
    (tmp_path / "notes.md").write_text("target is documented here\n")
    assert call(tb, "list_files", pattern="*.py").text == "pkg/m.py"
    g = call(tb, "grep", pattern="TARGET", ignore_case=True).text
    assert "pkg/m.py:501: TARGET = 7" in g and "notes.md:1:" in g
    r = call(tb, "read_file", path="pkg/m.py", limit=10).text
    assert "read with offset=11" in r
    assert call(tb, "read_file", path="pkg/m.py", offset=501, limit=5).text.strip().endswith("TARGET = 7")
    assert "bad regular expression" in call(tb, "grep", pattern="(").text


def test_journal_diff_undo_delete(tmp_path):
    tb = tb_for(tmp_path)
    ws = tb.workspace
    (tmp_path / "a.txt").write_text("one\n")
    call(tb, "edit_file", path="a.txt", old_text="one", new_text="two")
    call(tb, "write_file", path="b.txt", content="new file\n")
    call(tb, "delete_file", path="a.txt")
    assert not (tmp_path / "a.txt").exists() and os.listdir(tmp_path / ".epode_trash")
    d = call(tb, "show_changes").text
    assert "-one" in d and "+new file" in d
    assert ws.undo(3) == ["a.txt", "b.txt", "a.txt"]
    assert (tmp_path / "a.txt").read_text() == "one\n" and not (tmp_path / "b.txt").exists()
    assert "trash folder" in call(tb, "read_file", path=".epode_trash/x").text


# ------------------------------------------------------------------ documents
DOC = "# T\n\nintro\n\n## Usage\n\nold usage\n\n### Detail\n\nd\n\n## License\n\nMIT\n"


def test_markdown_sections(tmp_path):
    ws = Workspace(str(tmp_path))
    tb = Toolbox(doc_tools(ws), Policy(allow=("read", "write")))
    (tmp_path / "R.md").write_text(DOC)
    o = tb.call("outline", {"path": "R.md"}).text
    assert "L5\t## Usage" in o and "L9\t### Detail" in o
    assert tb.call("replace_section", {"path": "R.md", "heading": "Usage", "body": "new usage"}).ok
    t = (tmp_path / "R.md").read_text()
    assert "new usage" in t and "old usage" not in t and "### Detail" not in t and "## License\n\nMIT" in t
    assert tb.call("insert_section", {"path": "R.md", "title": "FAQ", "body": "- q", "after": "Usage"}).ok
    t = (tmp_path / "R.md").read_text()
    assert t.index("## FAQ") < t.index("## License") and t.index("## Usage") < t.index("## FAQ")
    assert "no single heading" in tb.call("replace_section", {"path": "R.md", "heading": "Nope", "body": "x"}).text


def test_docx_roundtrip(tmp_path):
    docx = pytest.importorskip("docx")
    d = docx.Document()
    d.add_heading("Report", 1)
    d.add_paragraph("Revenue grew 5% in Q3.")
    d.save(tmp_path / "r.docx")
    tb = tb_for(tmp_path)
    assert "Revenue grew 5% in Q3." in tb.call("read_docx", {"path": "r.docx"}).text
    assert tb.call("edit_docx", {"path": "r.docx", "old_text": "5%", "new_text": "7%"}).ok
    assert "7%" in tb.call("read_docx", {"path": "r.docx"}).text


# ------------------------------------------------------------------ run tools
def test_python_and_shell_run_in_workspace(tmp_path):
    tb = tb_for(tmp_path, python_timeout=3)
    (tmp_path / "mod.py").write_text("VALUE = 41\n")
    assert call(tb, "python", code="import mod\nprint(mod.VALUE + 1)").text == "42"
    assert "timed out" in call(tb, "python", code="while True: pass").text
    assert "exit code 1" in call(tb, "python", code="raise ValueError('x')").text
    assert call(tb, "run_command", command="ls").text == "mod.py"
    assert "exit code 3" in call(tb, "run_command", command="exit 3").text
    assert not (tmp_path / "__pycache__").exists()


def test_plan_tool(tmp_path):
    tb = tb_for(tmp_path)
    assert call(tb, "update_plan", plan="1. read\n2. edit").text.startswith("plan saved")
