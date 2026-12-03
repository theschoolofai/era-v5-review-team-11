"""Checks of the release documents: manifest hashes, links, pins and the versions that the text names.

Needs only the Python standard library. Run from the root of the repository:

    python tests/release/test_release_docs.py        # or: python -m pytest -q tests/release
"""
import hashlib
import json
import os
import re
import sys

ROOT = os.environ.get("RELEASE_ROOT") or os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
PINS = "docker/requirements-pinned.txt"
DOCS = ("README.md", "docker/README.md", "v5/ckpt/TEAM7_README.md")


def read(path):
    with open(os.path.join(ROOT, path), "rb") as f:
        return f.read()


def text(path):
    return read(path).decode("utf-8").replace("\r\n", "\n")


def parse_pins(s):
    """(pins, options, problems) of a requirements text."""
    pins, options, problems = {}, [], []
    for n, line in enumerate(s.split("\n"), 1):
        line = line.split(" #")[0].strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("-"):
            options.append(line)
            continue
        m = re.fullmatch(r"([A-Za-z0-9][A-Za-z0-9._-]*)==([A-Za-z0-9.!+_-]+)", line)
        if not m:
            problems.append(f"line {n}: not an exact pin: {line}")
            continue
        name = re.sub(r"[-_.]+", "-", m.group(1)).lower()
        if name in pins:
            problems.append(f"line {n}: {name} is pinned twice")
        pins[name] = m.group(2)
    return pins, options, problems


def local_version_problems(pins, options):
    """A version such as 2.14.1+cu130 is not on PyPI, so the file or its README must name the index that has it."""
    out = []
    for name, version in pins.items():
        local = version.partition("+")[2]
        if local and not any("index-url" in o and o.rstrip("/").endswith("/" + local) for o in options):
            out.append(f"{name}=={version}: no index is named for +{local}")
    return out


def broken_links(doc, s):
    out = []
    for link in re.findall(r"\]\(([^)\s]+)\)", s):
        target = link.split("#")[0]
        if not target or re.match(r"[a-z]+:", target):
            continue
        if not os.path.exists(os.path.join(ROOT, os.path.dirname(doc), target)):
            out.append(link)
    return out


def doubled_words(s):
    return re.findall(r"\b(the the|a a|of of|to to|is is)\b", s)


def test_manifest_hashes():
    bad = [f["file"] for f in json.loads(text("MANIFEST.json"))["files"]
           if hashlib.sha256(read(f["file"])).hexdigest() != f["sha256"]]
    assert not bad, f"sha256 differs from MANIFEST.json: {bad}"


def test_manifest_lists_every_file():
    listed = {f["file"] for f in json.loads(text("MANIFEST.json"))["files"]} | {"MANIFEST.json"}
    found = set()
    for base, dirs, files in os.walk(ROOT):
        dirs[:] = [d for d in dirs if d not in (".git", "__pycache__", ".pytest_cache")]
        found |= {os.path.relpath(os.path.join(base, f), ROOT).replace(os.sep, "/") for f in files}
    assert found - {".git"} == listed, f"not listed: {sorted(found - listed)}; missing: {sorted(listed - found)}"


def test_manifest_lines():
    bad = [f["file"] for f in json.loads(text("MANIFEST.json"))["files"]
           if len(text(f["file"]).split("\n")) != f["lines"]]
    assert not bad, f"line count differs from MANIFEST.json: {bad}"


def test_every_link_opens():
    bad = {d: broken_links(d, text(d)) for d in DOCS}
    bad = {d: b for d, b in bad.items() if b}
    assert not bad, f"broken links: { {d: len(b) for d, b in bad.items()} }"


def test_pins_are_exact():
    pins, _, problems = parse_pins(text(PINS))
    assert pins and not problems, problems


def test_local_versions_have_an_index():
    pins, options, _ = parse_pins(text(PINS))
    options += re.findall(r"--(?:extra-)?index-url [^\s`]+", text("docker/README.md"))
    bad = local_version_problems(pins, options)
    assert not bad, bad


def test_text_names_the_pinned_versions():
    pins, _, _ = parse_pins(text(PINS))
    row = next(x for x in text("docker/README.md").split("\n") if x.startswith("| `requirements-pinned.txt`"))
    bad = []
    for name in ("torch", "triton", "fla-core", "liger-kernel", "numpy", "pyarrow", "safetensors"):
        m = re.search(re.escape(name) + r" ([0-9][0-9A-Za-z.+]*)", row)
        if not m or m.group(1) != pins.get(name):
            bad.append((name, m and m.group(1), pins.get(name)))
    assert not bad, f"(name, text, pin): {bad}"


def test_no_doubled_words():
    bad = {d: doubled_words(text(d)) for d in DOCS if doubled_words(text(d))}
    assert not bad, bad


def test_edge_empty_and_length_one():
    assert parse_pins("") == ({}, [], [])
    assert parse_pins("numpy==2.5.5") == ({"numpy": "2.5.5"}, [], [])
    assert parse_pins("numpy>=2")[2] and parse_pins("a==1\nA==2")[2]
    assert local_version_problems({"torch": "2.14.1+cu130"}, [])
    assert local_version_problems({"torch": "2.14.1+cu130"}, ["--extra-index-url https://x/whl/cu126"])
    assert not local_version_problems({"torch": "2.14.1+cu130"}, ["--extra-index-url https://x/whl/cu130"])
    assert broken_links("README.md", "") == [] and broken_links("README.md", "[a](no/such/file.md)")


if __name__ == "__main__":
    failed = 0
    for name, fn in sorted(globals().copy().items()):
        if name.startswith("test_"):
            try:
                fn()
                print("pass ", name)
            except AssertionError as e:
                failed += 1
                print("FAIL ", name, "|", str(e)[:230])
    print(f"{failed} failed")
    sys.exit(1 if failed else 0)
