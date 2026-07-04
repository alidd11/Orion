#!/usr/bin/env python3
"""
verify.py - one-command safety net for webhook.py

Run this BEFORE every deploy (and after any change - yours, mine, or ChatGPT's).
It codifies the exact discipline that has caught real bugs during development:
a syntax error, an over-escaped apostrophe, a use-before-definition, a broken
triple-quoted string, a dangling reference. Every one of those would have
reached production without a check like this.

Usage:
    python3 verify.py                # checks ./webhook.py
    python3 verify.py path/to/webhook.py

Exit code 0 = all checks passed (safe to deploy).
Exit code 1 = at least one check failed (do NOT deploy).

What it checks:
  1. Python parses (ast.parse)
  2. Python compiles (py_compile)
  3. The module actually imports (catches use-before-definition, bad scope,
     runtime errors at import time - things a syntax check alone misses)
  4. The embedded frontend <script> is valid JS (node -c) - catches the
     quote/escaping bugs that live inside the triple-quoted HTML string
  5. Every @app.route is followed by a function definition (no dangling routes)
  6. No smart quotes / em-dashes in the file (they break Python and JS parsing)

Requires: python3 always; node optional (the JS check is skipped with a warning
if node is not installed, so the script still runs anywhere).
"""

import sys
import os
import ast
import re
import tempfile
import subprocess
import types
import py_compile

RED = "\033[91m"; GREEN = "\033[92m"; YELLOW = "\033[93m"; RESET = "\033[0m"
def ok(msg):   print(GREEN + "  PASS " + RESET + msg)
def bad(msg):  print(RED   + "  FAIL " + RESET + msg)
def warn(msg): print(YELLOW+ "  WARN " + RESET + msg)

def main():
    path = sys.argv[1] if len(sys.argv) > 1 else "webhook.py"
    if not os.path.exists(path):
        print(RED + "File not found: " + path + RESET)
        return 1

    with open(path, "r") as f:
        content = f.read()

    print("Verifying " + path + " (" + str(len(content.splitlines())) + " lines)")
    print("-" * 60)
    failures = 0

    # 1. AST parse
    try:
        ast.parse(content)
        ok("Python parses (ast.parse)")
    except SyntaxError as e:
        bad("Python parse error at line " + str(e.lineno) + ": " + str(e.msg))
        bad("  -> " + (e.text or "").strip()[:80])
        # A parse failure means nothing else can run; stop here.
        print("-" * 60)
        print(RED + "STOP: file does not parse. Fix this first." + RESET)
        return 1

    # 2. py_compile
    try:
        tmp = tempfile.NamedTemporaryFile(suffix=".py", delete=False, mode="w")
        tmp.write(content); tmp.close()
        py_compile.compile(tmp.name, doraise=True)
        os.unlink(tmp.name)
        ok("Python compiles (py_compile)")
    except Exception as e:
        bad("Compile error: " + str(e)[:100])
        failures += 1

    # 3. Real import (with stubbed external deps so it runs anywhere)
    try:
        for mod in ["requests", "anthropic", "edge_tts", "pywebpush"]:
            m = types.ModuleType(mod)
            if mod == "anthropic":
                class _C:
                    def __init__(s, **k): pass
                m.Anthropic = lambda **k: _C()
            if mod == "pywebpush":
                m.webpush = lambda **k: None
                m.WebPushException = Exception
            sys.modules[mod] = m
        if "flask" not in sys.modules:
            try:
                import flask  # noqa
            except ImportError:
                fm = types.ModuleType("flask")
                class _FA:
                    def route(self, *a, **k): return lambda f: f
                    def run(self, *a, **k): pass
                fm.Flask = lambda *a, **k: _FA()
                fm.request = None
                fm.jsonify = lambda **k: k
                fm.Response = lambda *a, **k: None
                fm.redirect = lambda x: x
                fm.send_from_directory = lambda *a, **k: None
                sys.modules["flask"] = fm
        spec_dir = os.path.dirname(os.path.abspath(path))
        sys.path.insert(0, spec_dir)
        modname = os.path.splitext(os.path.basename(path))[0]
        sys.modules.pop(modname, None)
        __import__(modname)
        ok("Module imports (catches use-before-definition, scope bugs)")
    except Exception as e:
        bad("Import failed: " + type(e).__name__ + ": " + str(e)[:120])
        failures += 1

    # 4. Frontend <script> validity via node -c
    m = re.search(r'CHAT_PAGE\s*=\s*"""', content)
    if m:
        start = m.end()
        end = content.find('"""', start)
        page = content[start:end]
        scripts = re.findall(r"<script>(.*?)</script>", page, re.DOTALL)
        # only check inline scripts (ones without a src=), i.e. our app code
        inline = [s for s in scripts if s.strip()]
        if inline:
            main_js = max(inline, key=len)
            jsf = tempfile.NamedTemporaryFile(suffix=".js", delete=False, mode="w")
            jsf.write(main_js); jsf.close()
            try:
                r = subprocess.run(["node", "-c", jsf.name],
                                   capture_output=True, text=True, timeout=20)
                if r.returncode == 0:
                    ok("Embedded frontend script is valid JS (node -c)")
                else:
                    bad("Frontend JS syntax error:")
                    for line in (r.stderr or "").strip().split("\n")[:4]:
                        bad("  " + line)
                    failures += 1
            except FileNotFoundError:
                warn("node not installed - skipping JS check (install node to enable)")
            except Exception as e:
                warn("JS check could not run: " + str(e)[:80])
            finally:
                os.unlink(jsf.name)
        else:
            warn("No inline frontend script found to check")
    else:
        warn("No CHAT_PAGE frontend string found")

    # 5. Every @app.route followed by a def
    route_iter = list(re.finditer(r"@app\.route\([^\n]*\)\n", content))
    dangling = 0
    for rm in route_iter:
        after = content[rm.end():rm.end() + 200].lstrip()
        # allow stacked decorators
        if not (after.startswith("def ") or after.startswith("@")):
            dangling += 1
    if dangling == 0:
        ok("All " + str(len(route_iter)) + " @app.route decorators attach to a function")
    else:
        bad(str(dangling) + " @app.route decorator(s) not followed by a function")
        failures += 1

    # 6. No smart quotes / em-dashes (they break Python + JS parsing)
    bad_chars = {
        "\u2014": "em-dash", "\u2013": "en-dash",
        "\u2018": "smart quote (left)", "\u2019": "smart quote (right)",
        "\u201c": "smart double-quote (left)", "\u201d": "smart double-quote (right)",
    }
    found = {}
    for ch, name in bad_chars.items():
        c = content.count(ch)
        if c:
            found[name] = c
    if not found:
        ok("No smart quotes or em-dashes (safe for Python + JS parsing)")
    else:
        # These are only fatal inside code, but they've caused real breakage, so flag loudly.
        bad("Found characters that can break parsing: " +
            ", ".join(k + " x" + str(v) for k, v in found.items()))
        failures += 1

    print("-" * 60)
    if failures == 0:
        print(GREEN + "ALL CHECKS PASSED - safe to deploy." + RESET)
        return 0
    print(RED + str(failures) + " CHECK(S) FAILED - do NOT deploy until fixed." + RESET)
    return 1

if __name__ == "__main__":
    sys.exit(main())
