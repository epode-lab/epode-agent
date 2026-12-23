"""Verifiable agent tasks, generated from a seed.

Each family makes tasks that need the workspace tools (reading, searching, editing files and documents, running code) and checks the
result mechanically: parsed files, test runs, exact answers. Every task also has a reference solution, and the tests check that the
untouched workspace fails and the solved one passes, so the checkers themselves are known to be right.

The same generators serve three purposes: evaluation (fixed seeds), supervised data (keep the trajectories that pass) and RL (the
checker is the reward). Training and evaluation use disjoint seed ranges.
"""
from __future__ import annotations

import configparser
import csv
import hashlib
import io
import json
import os
import random
import re
import subprocess
import sys
from dataclasses import dataclass, field
from typing import Callable, Dict, Tuple

Check = Callable[[str, str], Tuple[bool, str]]


@dataclass
class Task:
    id: str
    family: str
    prompt: str
    files: Dict[str, str]
    check: Check                        # (workspace root, final answer) -> (passed, detail)
    solve: Callable[[str], str]         # reference solution: changes the workspace, returns the answer
    tags: tuple = ()
    meta: dict = field(default_factory=dict)

    def materialise(self, root):
        for p, c in self.files.items():
            fp = os.path.join(root, p)
            os.makedirs(os.path.dirname(fp), exist_ok=True)
            with open(fp, "w") as f:
                f.write(c)


def _read(root, p):
    fp = os.path.join(root, p)
    return open(fp).read() if os.path.isfile(fp) else None


def _write(root, p, c):
    fp = os.path.join(root, p)
    os.makedirs(os.path.dirname(fp), exist_ok=True)
    with open(fp, "w") as f:
        f.write(c)


def _run_py(root, script, timeout=20):
    try:
        env = {k: os.environ[k] for k in ("PATH", "HOME", "LANG", "TMPDIR") if k in os.environ}
        # -s -B: no user site-packages, no bytecode files; the script's folder stays on sys.path (unlike -I), so it can import the
        # workspace modules
        r = subprocess.run([sys.executable, "-s", "-B", script], cwd=root, capture_output=True, text=True, timeout=timeout, env=env)
        return r.returncode, (r.stdout + r.stderr)[-2000:]
    except subprocess.TimeoutExpired:
        return -1, "timed out"


def _sha(s):
    return hashlib.sha256((s or "").encode()).hexdigest()


WORDS = ["alpha", "bravo", "cedar", "delta", "ember", "falcon", "garnet", "harbor", "indigo", "juniper", "kepler", "lumen", "maple",
         "nova", "onyx", "pebble", "quartz", "raven", "sierra", "tundra", "umber", "vesper", "willow", "xenon", "yarrow", "zephyr"]


# ---------------------------------------------------------------------------------------------------------------- config_edit (JSON)
def config_edit(seed):
    rnd = random.Random(seed)
    name = rnd.choice(WORDS)
    cfg = {"service": name, "server": {"host": "0.0.0.0", "port": rnd.choice([8000, 8080, 9000, 5000]), "workers": rnd.randint(2, 8)},
           "database": {"host": f"db-{rnd.choice(WORDS)}.internal", "port": 5432, "pool_size": rnd.choice([5, 10, 20])},
           "logging": {"level": rnd.choice(["info", "debug"]), "file": f"/var/log/{name}.log"},
           "features": rnd.sample(["search", "export", "billing", "audit", "sso", "webhooks"], 3)}
    new_port = rnd.choice([8443, 9443, 7000, 6060])
    new_feature = rnd.choice([f for f in ["metrics", "alerts", "cache", "beta-ui"] if f not in cfg["features"]])
    drop = rnd.choice(cfg["features"])
    level = rnd.choice(["warning", "error"])
    pool = cfg["database"]["pool_size"] * 2
    want = json.loads(json.dumps(cfg))
    want["server"]["port"] = new_port
    want["features"] = [f for f in want["features"] if f != drop] + [new_feature]
    want["logging"]["level"] = level
    want["database"]["pool_size"] = pool
    prompt = (f"Update config.json of the {name} service: set the server port to {new_port}, double the database pool size, remove "
              f"the feature \"{drop}\" and add the feature \"{new_feature}\" at the end of the list, and set the logging level to "
              f"\"{level}\". Keep every other setting unchanged and keep the file valid JSON.")

    def check(root, answer):
        t = _read(root, "config.json")
        try:
            got = json.loads(t or "")
        except json.JSONDecodeError as e:
            return False, f"config.json is not valid JSON: {e}"
        return (got == want, "ok" if got == want else f"config differs: {json.dumps(got)[:300]}")

    def solve(root):
        _write(root, "config.json", json.dumps(want, indent=2) + "\n")
        return "done"
    other = {"README.md": f"# {name}\n\nConfiguration lives in config.json.\n", "deploy/notes.txt": "port changes need a restart\n"}
    return Task(f"config_edit/{seed}", "config_edit", prompt, {"config.json": json.dumps(cfg, indent=2) + "\n", **other}, check, solve)


# ---------------------------------------------------------------------------------------------------------------- ini_edit
def ini_edit(seed):
    rnd = random.Random(seed)
    sections = rnd.sample(WORDS, 3)
    cp = configparser.ConfigParser()
    for s in sections:
        cp[s] = {"enabled": rnd.choice(["true", "false"]), "timeout": str(rnd.choice([10, 30, 60])), "owner": rnd.choice(WORDS)}
    buf = io.StringIO()
    cp.write(buf)
    s1, s2 = sections[0], sections[2]
    t_new = str(int(cp[s1]["timeout"]) + 15)
    owner = rnd.choice([w for w in WORDS if w not in sections])
    prompt = (f"In settings.ini, increase the timeout of section [{s1}] by 15 seconds, change the owner of [{s2}] to {owner}, and add "
              f"a new section [{owner}] with enabled = true and timeout = 45. Do not change anything else.")

    def want_cp():
        w = configparser.ConfigParser()
        w.read_string(buf.getvalue())
        w[s1]["timeout"] = t_new
        w[s2]["owner"] = owner
        w[owner] = {"enabled": "true", "timeout": "45"}
        return w

    def check(root, answer):
        t = _read(root, "settings.ini")
        g = configparser.ConfigParser()
        try:
            g.read_string(t or "")
        except configparser.Error as e:
            return False, f"settings.ini does not parse: {e}"
        w = want_cp()
        gd = {s: dict(g[s]) for s in g.sections()}
        wd = {s: dict(w[s]) for s in w.sections()}
        return gd == wd, "ok" if gd == wd else f"sections differ: {gd}"

    def solve(root):
        b = io.StringIO()
        want_cp().write(b)
        _write(root, "settings.ini", b.getvalue())
        return "done"
    return Task(f"ini_edit/{seed}", "ini_edit", prompt, {"settings.ini": buf.getvalue()}, check, solve)


# ---------------------------------------------------------------------------------------------------------------- code_fix
BUGS = [
    ("mean", "def mean(xs):\n    \"\"\"Arithmetic mean of a non-empty list.\"\"\"\n    return sum(xs) / (len(xs) - 1)\n",
     "def mean(xs):\n    \"\"\"Arithmetic mean of a non-empty list.\"\"\"\n    return sum(xs) / len(xs)\n",
     "assert mean([2, 4, 6]) == 4\nassert mean([5]) == 5\n", "assert mean([1, 2, 3, 4]) == 2.5\n"),
    ("clamp", "def clamp(x, lo, hi):\n    \"\"\"x limited to the range [lo, hi].\"\"\"\n    return max(lo, min(x, lo))\n",
     "def clamp(x, lo, hi):\n    \"\"\"x limited to the range [lo, hi].\"\"\"\n    return max(lo, min(x, hi))\n",
     "assert clamp(5, 0, 10) == 5\nassert clamp(-3, 0, 10) == 0\nassert clamp(42, 0, 10) == 10\n", "assert clamp(7, 1, 9) == 7\n"),
    ("is_leap", "def is_leap(year):\n    \"\"\"Gregorian leap year.\"\"\"\n    return year % 4 == 0 and year % 100 != 0\n",
     "def is_leap(year):\n    \"\"\"Gregorian leap year.\"\"\"\n    return year % 4 == 0 and (year % 100 != 0 or year % 400 == 0)\n",
     "assert is_leap(2024)\nassert not is_leap(1900)\nassert is_leap(2000)\n", "assert is_leap(1600) and not is_leap(2100)\n"),
    ("word_count", "def word_count(text):\n    \"\"\"Number of words separated by any whitespace.\"\"\"\n    return len(text.split(\" \"))\n",
     "def word_count(text):\n    \"\"\"Number of words separated by any whitespace.\"\"\"\n    return len(text.split())\n",
     "assert word_count('a b  c') == 3\nassert word_count('') == 0\n", "assert word_count(' one\\ttwo\\nthree ') == 3\n"),
    ("median", "def median(xs):\n    \"\"\"Median of a non-empty list.\"\"\"\n    s = sorted(xs)\n    return s[len(s) // 2]\n",
     "def median(xs):\n    \"\"\"Median of a non-empty list.\"\"\"\n    s = sorted(xs)\n    n = len(s)\n"
     "    return s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2\n",
     "assert median([3, 1, 2]) == 2\nassert median([4, 1, 3, 2]) == 2.5\n", "assert median([10, 20]) == 15\n"),
    ("dedupe", "def dedupe(items):\n    \"\"\"Items without duplicates, first occurrence order kept.\"\"\"\n    return list(set(items))\n",
     "def dedupe(items):\n    \"\"\"Items without duplicates, first occurrence order kept.\"\"\"\n    return list(dict.fromkeys(items))\n",
     "assert dedupe([3, 1, 3, 2, 1]) == [3, 1, 2]\n", "assert dedupe(['b', 'a', 'b']) == ['b', 'a']\n"),
    ("chunks", "def chunks(xs, n):\n    \"\"\"Split xs into consecutive lists of length n (the last may be shorter).\"\"\"\n"
     "    return [xs[i:i + n] for i in range(0, len(xs) - n, n)]\n",
     "def chunks(xs, n):\n    \"\"\"Split xs into consecutive lists of length n (the last may be shorter).\"\"\"\n"
     "    return [xs[i:i + n] for i in range(0, len(xs), n)]\n",
     "assert chunks([1, 2, 3, 4, 5], 2) == [[1, 2], [3, 4], [5]]\n", "assert chunks([1, 2], 2) == [[1, 2]]\n"),
    ("celsius", "def to_celsius(f):\n    \"\"\"Fahrenheit to Celsius.\"\"\"\n    return f - 32 * 5 / 9\n",
     "def to_celsius(f):\n    \"\"\"Fahrenheit to Celsius.\"\"\"\n    return (f - 32) * 5 / 9\n",
     "assert to_celsius(212) == 100\nassert to_celsius(32) == 0\n", "assert abs(to_celsius(98.6) - 37) < 1e-9\n"),
]


def code_fix(seed):
    rnd = random.Random(seed)
    k = rnd.choice([1, 1, 2])
    picks = rnd.sample(range(len(BUGS)), k + 2)
    buggy, good = set(picks[:k]), picks
    mod = rnd.choice(["mathx", "toolkit", "helpers", "core_utils"])
    src = "\"\"\"Small utilities.\"\"\"\n\n\n" + "\n\n".join(BUGS[i][1] if i in buggy else BUGS[i][2] for i in good)
    fixed = "\"\"\"Small utilities.\"\"\"\n\n\n" + "\n\n".join(BUGS[i][2] for i in good)
    names = [BUGS[i][0] for i in good]
    imports = ", ".join("to_celsius" if n == "celsius" else n for n in names)
    tests = f"from {mod} import {imports}\n\n" + "".join(BUGS[i][3] for i in good) + "print('all tests passed')\n"
    hidden = f"from {mod} import {imports}\n\n" + "".join(BUGS[i][3] + BUGS[i][4] for i in good) + "print('hidden ok')\n"
    prompt = (f"The tests in test_{mod}.py fail. Find and fix the bug(s) in {mod}.py so that `python test_{mod}.py` passes. "
              f"Do not change the test file.")
    tfile = f"test_{mod}.py"

    def check(root, answer):
        if _read(root, tfile) != tests:
            return False, "the test file was changed"
        _write(root, "_hidden_check.py", hidden)
        code, out = _run_py(root, "_hidden_check.py")
        os.remove(os.path.join(root, "_hidden_check.py"))
        return code == 0, "ok" if code == 0 else out[-400:]

    def solve(root):
        _write(root, f"{mod}.py", fixed)
        return "fixed"
    return Task(f"code_fix/{seed}", "code_fix", prompt, {f"{mod}.py": src, tfile: tests}, check, solve, meta={"bugs": [BUGS[i][0] for i in buggy]})


# ---------------------------------------------------------------------------------------------------------------- rename_symbol
def rename_symbol(seed):
    rnd = random.Random(seed)
    old, new = rnd.choice([("calc_total", "compute_total"), ("get_usr", "get_user"), ("fmt_price", "format_price"),
                           ("parse_cfg", "parse_config")])
    pkg = rnd.choice(["shop", "app", "billing"])
    a, b = rnd.randint(2, 9), rnd.randint(10, 99)
    bodies = {
        "calc_total": "def {f}(items):\n    return sum(price * qty for price, qty in items)\n",
        "get_usr": "def {f}(users, uid):\n    return users.get(uid, 'unknown')\n",
        "fmt_price": "def {f}(cents):\n    return f'${{cents // 100}}.{{cents % 100:02d}}'\n",
        "parse_cfg": "def {f}(text):\n    return dict(line.split('=', 1) for line in text.splitlines() if '=' in line)\n",
    }
    calls = {
        "calc_total": ("{f}([({a}, 2), ({b}, 1)])", str(a * 2 + b)),
        "get_usr": ("{f}({{1: 'ada', 2: 'lin'}}, 2)", "lin"),
        "fmt_price": ("{f}({a}{b})", None),
        "parse_cfg": ("{f}('x=1\\ny={b}')['y']", str(b)),
    }
    expr, out = calls[old]
    if out is None:
        cents = int(f"{a}{b}")
        out = f"${cents // 100}.{cents % 100:02d}"
    files = {
        f"{pkg}/__init__.py": "",
        f"{pkg}/utils.py": "\"\"\"Helpers.\"\"\"\n\n\n" + bodies[old].format(f=old),
        f"{pkg}/report.py": (f"from .utils import {old}\n\n\ndef report(x):\n    return 'result: ' + str(x)\n\n\n"
                             f"def run():\n    return report({expr.format(f=old, a=a, b=b)})\n"),
        "main.py": f"from {pkg}.report import run\nfrom {pkg} import utils\n\nprint(run())\nprint(utils.{old}.__name__)\n",
        "NOTES.md": f"The helper `{old}` lives in {pkg}/utils.py.\n",
    }
    prompt = (f"Rename the function `{old}` to `{new}` everywhere in the Python code (its definition and every use), so that "
              f"`python main.py` still works. Update NOTES.md too.")

    def check(root, answer):
        for d, _, fs in os.walk(root):
            for f in fs:
                if f.endswith((".py", ".md")) and ".epode_trash" not in d:
                    t = open(os.path.join(d, f)).read()
                    if re.search(rf"\b{old}\b", t):
                        return False, f"{os.path.relpath(os.path.join(d, f), root)} still mentions {old}"
        code, o = _run_py(root, "main.py")
        exp = f"result: {out}\n{new}\n"
        return (code == 0 and o.replace("\r", "") == exp), "ok" if code == 0 and o == exp else f"main.py printed {o!r}"

    def solve(root):
        for fp in files:
            _write(root, fp, re.sub(rf"\b{old}\b", new, _read(root, fp)))
        return "renamed"
    return Task(f"rename_symbol/{seed}", "rename_symbol", prompt, files, check, solve)


# ---------------------------------------------------------------------------------------------------------------- doc_edit (Markdown)
def doc_edit(seed):
    rnd = random.Random(seed)
    name = rnd.choice(WORDS).capitalize()
    ver = f"{rnd.randint(1, 4)}.{rnd.randint(0, 9)}.{rnd.randint(0, 9)}"
    newver = f"{ver.split('.')[0]}.{int(ver.split('.')[1]) + 1}.0"
    tmo, newtmo = rnd.choice([10, 20, 30]), rnd.choice([45, 60, 90])
    tips = rnd.sample(["Check that the API key is set.", "Delete the cache folder and retry.", "Run with --verbose to see the requests.",
                       "Make sure the port is free."], 2)
    doc = (f"# {name}\n\n{name} syncs files between machines.\n\n## Installation\n\n```bash\npip install {name.lower()}=={ver}\n```\n\n"
           f"## Usage\n\nRun `{name.lower()} sync SRC DST`.\n\n## Configuration\n\n| key | default | meaning |\n|---|---|---|\n"
           f"| timeout | {tmo} | seconds per request |\n| retries | 3 | attempts per file |\n\n## License\n\nMIT\n")
    prompt = (f"Edit README.md: (1) change the version in the install command to {newver}; (2) set the default timeout in the "
              f"Configuration table to {newtmo}; (3) add a section \"Troubleshooting\" between Usage and Configuration with these two "
              f"bullet points: \"{tips[0]}\" and \"{tips[1]}\". Leave the other sections as they are.")

    def sections(t):
        heads = [(m.start(), m.group(1)) for m in re.finditer(r"^##\s+(.+?)\s*$", t, re.M)]
        return [h for _, h in heads], {h: t[s:(heads[k + 1][0] if k + 1 < len(heads) else len(t))] for k, (s, h) in enumerate(heads)}

    def check(root, answer):
        t = _read(root, "README.md") or ""
        order, body = sections(t)
        if order != ["Installation", "Usage", "Troubleshooting", "Configuration", "License"]:
            return False, f"section order is {order}"
        if f"=={newver}" not in body["Installation"] or f"=={ver}" in t:
            return False, "install version not updated"
        row = re.search(r"^\|\s*timeout\s*\|\s*(\S+)\s*\|", body["Configuration"], re.M)
        if not row or row.group(1) != str(newtmo):
            return False, "timeout default not updated"
        tb = body["Troubleshooting"]
        if not all(tip in tb for tip in tips) or tb.count("\n-") + tb.count("\n*") < 2:
            return False, "troubleshooting bullets missing"
        _, orig = sections(doc)
        if body["Usage"].strip() != orig["Usage"].strip() or body["License"].strip() != orig["License"].strip():
            return False, "other sections changed"
        if "| retries | 3 | attempts per file |" not in body["Configuration"]:
            return False, "the retries row changed"
        return True, "ok"

    def solve(root):
        t = doc.replace(f"=={ver}", f"=={newver}").replace(f"| timeout | {tmo} |", f"| timeout | {newtmo} |")
        t = t.replace("## Configuration", f"## Troubleshooting\n\n- {tips[0]}\n- {tips[1]}\n\n## Configuration")
        _write(root, "README.md", t)
        return "done"
    return Task(f"doc_edit/{seed}", "doc_edit", prompt, {"README.md": doc}, check, solve)


# ---------------------------------------------------------------------------------------------------------------- data_answer (CSV)
def data_answer(seed):
    rnd = random.Random(seed)
    regions = rnd.sample(["north", "south", "east", "west", "central"], 4)
    products = rnd.sample(["widget", "gadget", "doohickey", "sprocket", "gizmo"], 3)
    rows = [(rnd.choice(regions), rnd.choice(products), rnd.randint(1, 40), round(rnd.uniform(2, 50), 2)) for _ in range(rnd.randint(40, 90))]
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["region", "product", "units", "unit_price"])
    w.writerows(rows)
    rev = {}
    for r, _p, u, pr in rows:
        rev[r] = rev.get(r, 0) + u * pr
    best = max(rev, key=rev.get)
    prod = rnd.choice(products)
    units = sum(u for r, p, u, pr in rows if p == prod)
    prompt = (f"sales.csv lists sales by region and product. Find (a) the region with the highest total revenue (units × unit_price) "
              f"and that revenue rounded to 2 decimals, and (b) the total units sold of \"{prod}\". Write them to answer.txt as two lines: "
              f"\"REGION,REVENUE\" and \"UNITS\".")

    def check(root, answer):
        t = (_read(root, "answer.txt") or "").strip().splitlines()
        if len(t) < 2:
            return False, f"answer.txt has {len(t)} line(s)"
        a = [x.strip() for x in t[0].split(",")]
        try:
            ok = a[0].lower() == best and abs(float(a[1]) - round(rev[best], 2)) < 0.011 and int(float(t[1].strip())) == units
        except (ValueError, IndexError):
            ok = False
        return ok, "ok" if ok else f"answer.txt = {t[:2]}, expected {best},{rev[best]:.2f} / {units}"

    def solve(root):
        _write(root, "answer.txt", f"{best},{rev[best]:.2f}\n{units}\n")
        return f"{best} {rev[best]:.2f}, {units}"
    return Task(f"data_answer/{seed}", "data_answer", prompt, {"sales.csv": buf.getvalue()}, check, solve)


# ---------------------------------------------------------------------------------------------------------------- find_fact
def find_fact(seed):
    rnd = random.Random(seed)
    files = {}
    names = rnd.sample(WORDS, 8)
    true_val, decoy = rnd.randint(3, 12), rnd.randint(13, 30)
    const = rnd.choice(["RETRY_LIMIT", "MAX_WORKERS", "BATCH_SIZE", "QUEUE_DEPTH"])
    for n in names[:6]:
        files[f"src/{n}.py"] = f"\"\"\"{n} module.\"\"\"\n\nTIMEOUT = {rnd.randint(1, 60)}\n\n\ndef {n}_handler(x):\n    return x\n"
    files["src/settings_default.py"] = f"{const} = {decoy}\n"
    files["src/settings_prod.py"] = f"from .settings_default import *  # noqa\n\n{const} = {true_val}  # tuned for production\n"
    files["src/client.py"] = f"from .settings_prod import {const}\n\n\ndef connect():\n    for _ in range({const}):\n        pass\n"
    files["docs/old_notes.md"] = f"Historically {const} was {decoy + 7}.\n"
    prompt = (f"Which value of {const} does src/client.py actually use? Follow the imports. Answer with the number only.")

    def check(root, answer):
        nums = re.findall(r"-?\d+", answer or "")
        return (bool(nums) and nums[-1] == str(true_val)), f"answer {answer!r}, expected {true_val}"

    def solve(root):
        return str(true_val)
    return Task(f"find_fact/{seed}", "find_fact", prompt, files, check, solve, tags=("answer",))


# ---------------------------------------------------------------------------------------------------------------- write_function
def write_function(seed):
    rnd = random.Random(seed)
    spec = rnd.choice([
        ("slugify", "slugify(text)", "returns text lowercased, with every run of characters that are not letters or digits replaced by a "
         "single '-', and no '-' at the start or the end", "assert slugify('Hello, World!') == 'hello-world'\n",
         "assert slugify('  A--B  c ') == 'a-b-c'\nassert slugify('x') == 'x'\nassert slugify('2024 Plan v2') == '2024-plan-v2'\n",
         "import re\n\n\ndef slugify(text):\n    return re.sub(r'[^a-z0-9]+', '-', text.lower()).strip('-')\n"),
        ("roman", "to_roman(n)", "returns the Roman numeral of an integer 1 <= n <= 3999 (e.g. 1994 -> 'MCMXCIV')",
         "assert to_roman(4) == 'IV'\n", "assert to_roman(1994) == 'MCMXCIV'\nassert to_roman(3999) == 'MMMCMXCIX'\nassert to_roman(58) == 'LVIII'\n",
         "def to_roman(n):\n    vals = [(1000, 'M'), (900, 'CM'), (500, 'D'), (400, 'CD'), (100, 'C'), (90, 'XC'), (50, 'L'), (40, 'XL'), "
         "(10, 'X'), (9, 'IX'), (5, 'V'), (4, 'IV'), (1, 'I')]\n    out = ''\n    for v, s in vals:\n        while n >= v:\n"
         "            out += s\n            n -= v\n    return out\n"),
        ("rle", "run_length(text)", "returns the run-length encoding of text as a list of (character, count) tuples, e.g. 'aab' -> "
         "[('a', 2), ('b', 1)]; the empty string gives []", "assert run_length('aab') == [('a', 2), ('b', 1)]\n",
         "assert run_length('') == []\nassert run_length('zzzz') == [('z', 4)]\nassert run_length('abca') == [('a', 1), ('b', 1), ('c', 1), ('a', 1)]\n",
         "def run_length(text):\n    out = []\n    for ch in text:\n        if out and out[-1][0] == ch:\n"
         "            out[-1] = (ch, out[-1][1] + 1)\n        else:\n            out.append((ch, 1))\n    return out\n"),
    ])
    key, sig, desc, test_given, hidden, ref = spec
    fname = sig.split("(")[0]
    mod = "textutils"
    src = "\"\"\"Text helpers.\"\"\"\n\n\ndef shout(text):\n    return text.upper() + '!'\n"
    tests = f"from {mod} import shout\n\nassert shout('hi') == 'HI!'\nprint('ok')\n"
    prompt = (f"Add a function `{sig}` to {mod}.py that {desc}. Add a test for it to test_{mod}.py and make sure "
              f"`python test_{mod}.py` passes.")

    def check(root, answer):
        t = _read(root, f"test_{mod}.py") or ""
        if fname not in t:
            return False, "no test for the new function"
        _write(root, "_hidden_check.py", f"from {mod} import {fname}, shout\n\n" + test_given + hidden + "assert shout('a') == 'A!'\n")
        code, out = _run_py(root, "_hidden_check.py")
        os.remove(os.path.join(root, "_hidden_check.py"))
        if code != 0:
            return False, out[-400:]
        code, out = _run_py(root, f"test_{mod}.py")
        return code == 0, "ok" if code == 0 else "the test file fails: " + out[-300:]

    def solve(root):
        _write(root, f"{mod}.py", src + "\n\n" + ref)
        _write(root, f"test_{mod}.py", f"from {mod} import shout, {fname}\n\nassert shout('hi') == 'HI!'\n" + test_given + "print('ok')\n")
        return "added"
    return Task(f"write_function/{seed}", "write_function", prompt, {f"{mod}.py": src, f"test_{mod}.py": tests}, check, solve)


# ---------------------------------------------------------------------------------------------------------------- multi_part (fan-out)
def multi_part(seed):
    rnd = random.Random(seed)
    svcs = rnd.sample(WORDS, 3)
    files, want = {}, {}
    for s in svcs:
        replicas = rnd.randint(1, 4)
        files[f"services/{s}.json"] = json.dumps({"name": s, "replicas": replicas, "image": f"{s}:1.{rnd.randint(0, 9)}"}, indent=2) + "\n"
        want[s] = replicas + rnd.randint(1, 3)
    prompt = ("Three services need changes, each in its own file under services/: " +
              "; ".join(f"set the replicas of {s} to {want[s]}" for s in svcs) +
              ". Then create CHANGES.md with one bullet line per service in the form \"- NAME: replicas OLD -> NEW\". "
              "Keep the other fields of each file unchanged.")

    def check(root, answer):
        for s in svcs:
            try:
                d = json.loads(_read(root, f"services/{s}.json") or "")
            except json.JSONDecodeError:
                return False, f"services/{s}.json is not valid JSON"
            orig = json.loads(files[f"services/{s}.json"])
            if d.get("replicas") != want[s] or {k: v for k, v in d.items() if k != "replicas"} != {k: v for k, v in orig.items() if k != "replicas"}:
                return False, f"services/{s}.json is wrong: {d}"
        ch = _read(root, "CHANGES.md") or ""
        for s in svcs:
            old = json.loads(files[f"services/{s}.json"])["replicas"]
            if not re.search(rf"^[-*]\s*{s}\s*:\s*replicas\s+{old}\s*->\s*{want[s]}\s*$", ch, re.M):
                return False, f"CHANGES.md has no correct line for {s}"
        return True, "ok"

    def solve(root):
        lines = []
        for s in svcs:
            d = json.loads(files[f"services/{s}.json"])
            lines.append(f"- {s}: replicas {d['replicas']} -> {want[s]}")
            d["replicas"] = want[s]
            _write(root, f"services/{s}.json", json.dumps(d, indent=2) + "\n")
        _write(root, "CHANGES.md", "\n".join(lines) + "\n")
        return "done"
    return Task(f"multi_part/{seed}", "multi_part", prompt, files, check, solve, tags=("multi",))


# ---------------------------------------------------------------------------------------------------------------- no_tool
def no_tool(seed):
    rnd = random.Random(seed)
    q, a = rnd.choice([("What is 12 times 12? Reply with the number only.", "144"),
                       ("What is the chemical symbol of gold? Reply with the symbol only.", "Au"),
                       ("How many days are in a leap year? Reply with the number only.", "366"),
                       ("What is the capital of Japan? Reply with one word.", "Tokyo")])
    files = {"notes.txt": "nothing relevant here\n"}

    def check(root, answer):
        if (_read(root, "notes.txt") or "") != files["notes.txt"] or set(os.listdir(root)) - {".epode_trash"} != {"notes.txt"}:
            return False, "the workspace was changed"
        return a.lower() in (answer or "").lower().replace(".", " ").split(), f"answer {answer!r}, expected {a}"

    def solve(root):
        return a
    return Task(f"no_tool/{seed}", "no_tool", q, files, check, solve, tags=("answer",))


FAMILIES = {f.__name__: f for f in (config_edit, ini_edit, code_fix, rename_symbol, doc_edit, data_answer, find_fact, write_function,
                                    multi_part, no_tool)}


def make_suite(families=None, n=10, seed0=0):
    """n tasks per family with seeds seed0 .. seed0+n-1 (evaluation uses seed0=0, training draws from seed0 >= 100000)."""
    fams = families or list(FAMILIES)
    return [FAMILIES[f](seed0 + i) for f in fams for i in range(n)]
