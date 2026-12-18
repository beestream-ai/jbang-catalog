#!/usr/bin/env python3
# Copyright (c) 2026 Beestream Ltd.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Points the jitnn alias at another jitNN release.

usage: scripts/bump_jitnn.py <version>          e.g. scripts/bump_jitnn.py 0.2.0

Checks that jitnn-bom <version> is on Maven Central and that jitNN has a v<version> tag, then
rewrites JitnnCli.java from that tag: the default version, the //SOURCES and //FILES lists of the
examples and their resources, and the EXAMPLES list (in the order of jitnn-examples/README.md).
The resource files are copied into resources/ and //FILES names them by that relative path: JBang
on Windows cannot take a URL as a //FILES target (it treats it as a file path).
README.md follows the version. Prints the old and new version; changes nothing when they match.
"""
import re
import shutil
import subprocess
import sys
import tempfile
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "JitnnCli.java"
README = ROOT / "README.md"
LOCAL_RESOURCES = ROOT / "resources"
REPO = "https://github.com/beestream-ai/jitNN"
RAW = "https://raw.githubusercontent.com/beestream-ai/jitNN/v${jitnn.version:%s}"
CENTRAL = "https://repo1.maven.org/maven2/ai/beestream/jitnn-bom/{0}/jitnn-bom-{0}.pom"
EXAMPLES_DIR = "jitnn-examples/src/main/java/ai/beestream/jitnn/examples"
RESOURCES_DIR = "jitnn-examples/src/main/resources"
DEFAULT = re.compile(r"\$\{jitnn\.version:([^}]+)\}")


def fail(message):
    print("error: " + message, file=sys.stderr)
    sys.exit(1)


def on_central(version):
    request = urllib.request.Request(CENTRAL.format(version), method="HEAD")
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            return response.status == 200
    except urllib.error.HTTPError:
        return False


def checkout(version, into):
    """A shallow checkout of the v<version> tag, or None when there is no such tag."""
    result = subprocess.run(["git", "clone", "--quiet", "--depth", "1", "--branch", "v" + version, REPO, into],
                            capture_output=True, text=True)
    return Path(into) if result.returncode == 0 else None


def examples_at(tag):
    """The example sources (top-level package only: the djl subpackage needs DJL), the runnable
    examples among them in README order, and the resource files."""
    src = tag / EXAMPLES_DIR
    if not src.is_dir():
        fail(f"{EXAMPLES_DIR} is missing at this tag")
    sources = sorted(p.name for p in src.glob("*.java"))
    runnable = [n[:-5] for n in sources if "public static void main(" in (src / n).read_text(encoding="utf-8")]
    readme = tag / "jitnn-examples" / "README.md"
    listed = re.findall(r"^\|\s*`([A-Za-z0-9]+)`", readme.read_text(encoding="utf-8"), re.M) if readme.exists() else []
    order = [n for n in listed if n in runnable] + sorted(n for n in runnable if n not in listed)
    resources_dir = tag / RESOURCES_DIR
    resources = sorted(p.name for p in resources_dir.iterdir() if p.is_file()) if resources_dir.is_dir() else []
    return sources, order, resources


def rewrite_script(text, version, sources, examples, resources):
    lines = text.split("\n")
    raw = RAW % version
    block = [f"//SOURCES {raw}/{EXAMPLES_DIR}/{name}" for name in sources]
    block += [f"//FILES {name}={LOCAL_RESOURCES.name}/{name}" for name in resources]
    first = next((i for i, l in enumerate(lines) if l.startswith(("//SOURCES ", "//FILES "))), None)
    if first is None:
        fail("JitnnCli.java has no //SOURCES or //FILES lines to replace")
    kept = [l for l in lines if not l.startswith(("//SOURCES ", "//FILES "))]
    kept[first:first] = block
    text = DEFAULT.sub("${jitnn.version:%s}" % version, "\n".join(kept))

    names = ", ".join(f'"{n}"' for n in examples)
    wrapped, line = [], ""
    for part in names.split(", "):
        if line and len(line) + len(part) + 2 > 96:
            wrapped.append(line + ",")
            line = part
        else:
            line = f"{line}, {part}" if line else part
    wrapped.append(line)
    body = "\n".join("            " + l for l in wrapped)
    pattern = re.compile(r"(static final List<String> EXAMPLES = List\.of\(\n)(.*?)(\);)", re.S)
    if not pattern.search(text):
        fail("JitnnCli.java has no EXAMPLES list")
    return pattern.sub(lambda m: m.group(1) + body + m.group(3), text, count=1)


def main():
    if len(sys.argv) != 2 or not re.fullmatch(r"\d+\.\d+\.\d+", sys.argv[1]):
        fail("give a release version such as 0.2.0")
    version = sys.argv[1]
    script = SCRIPT.read_text(encoding="utf-8")
    current = DEFAULT.search(script)
    if current is None:
        fail("JitnnCli.java has no ${jitnn.version:...} default")
    current = current.group(1)

    if not on_central(version):
        fail(f"ai.beestream:jitnn-bom:{version} is not on Maven Central")
    with tempfile.TemporaryDirectory() as tmp:
        tag = checkout(version, tmp + "/jitNN")
        if tag is None:
            fail(f"jitNN has no tag v{version}")
        sources, examples, resources = examples_at(tag)
        if LOCAL_RESOURCES.exists():
            shutil.rmtree(LOCAL_RESOURCES)
        LOCAL_RESOURCES.mkdir()
        for name in resources:
            shutil.copyfile(tag / RESOURCES_DIR / name, LOCAL_RESOURCES / name)

    SCRIPT.write_text(rewrite_script(script, version, sources, examples, resources), encoding="utf-8")
    readme = README.read_text(encoding="utf-8")
    README.write_text(readme.replace(f"v{current}", f"v{version}"), encoding="utf-8")
    print(f"jitnn: {current} -> {version}, {len(examples)} examples, {len(resources)} resource files")


if __name__ == "__main__":
    main()
