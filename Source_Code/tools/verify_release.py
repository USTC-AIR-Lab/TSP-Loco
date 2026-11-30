#!/usr/bin/env python3
"""Validate the source release without importing training code or running robots."""

import argparse
import ast
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import tokenize
from urllib.parse import unquote, urlsplit
import xml.etree.ElementTree as ET


FORBIDDEN_DIRS = {
    ".git", "__pycache__", ".pytest_cache", ".mypy_cache", ".ipynb_checkpoints",
    ".venv", "venv", "node_modules", "build", "devel", "install", "logs", "dist",
}
TASK_CONFIGS = {
    "go2": "go2/go2_config.py",
    "go2_recovery": "go2_recovery/go2_recovery_config.py",
    "go2_stairs": "go2_stairs/go2_stairs_config.py",
    "go2_qrc": "go2_qrc/go2_qrc_config.py",
    "pallets": "go2_qrc/pallets_config.py",
    "krails": "go2_qrc/krails_config.py",
    "terrain_a": "go2_qrc/terrain_a_config.py",
    "terrain_d": "go2_qrc/terrain_d_config.py",
    "stepfield": "go2_qrc/stepfield_config.py",
    "stepover": "go2_qrc/stepover_config.py",
}


def scrub(value, root):
    """Make reports portable and avoid disclosing the checkout's absolute path."""
    if isinstance(value, str):
        return value.replace(str(root), "$REPO_ROOT")
    if isinstance(value, list):
        return [scrub(item, root) for item in value]
    if isinstance(value, dict):
        return {key: scrub(item, root) for key, item in value.items()}
    return value


def source_files(root, errors):
    files = []
    libraries = []
    for directory, dirs, names in os.walk(str(root)):
        base = Path(directory)
        for name in list(dirs):
            path = base / name
            if name in FORBIDDEN_DIRS or name.endswith(".egg-info"):
                errors.append("Generated/cache directory: " + path.relative_to(root).as_posix())
                dirs.remove(name)
            elif path.is_symlink():
                errors.append("Symlink directory is not a self-contained source: " +
                              path.relative_to(root).as_posix())
                dirs.remove(name)
        for name in names:
            path = base / name
            relative = path.relative_to(root).as_posix()
            if path.is_symlink():
                errors.append("Symlink file is not a self-contained source: " + relative)
                continue
            if (path.suffix in (".pyc", ".pyo", ".o", ".obj.tmp") or
                    name in ("CMakeCache.txt", ".DS_Store", "Thumbs.db") or
                    "Zone.Identifier" in name):
                errors.append("Generated/cache file: " + relative)
            if path.suffix in (".a", ".so", ".dll", ".dylib") or ".so." in name:
                libraries.append(relative)
            files.append(path)
    return sorted(files), libraries


def check_python(files, errors):
    count = 0
    for path in files:
        if path.suffix != ".py":
            continue
        try:
            with tokenize.open(str(path)) as stream:
                ast.parse(stream.read(), filename=str(path))
            count += 1
        except (SyntaxError, UnicodeError, LookupError) as exc:
            errors.append("Python syntax: {}: {}".format(path, exc))
    return count


def check_tasks(root, errors):
    envs = root / "training/legged_gym/legged_gym/envs"
    registry = envs / "__init__.py"
    registered = set()
    if not registry.is_file():
        errors.append("Missing training task registry: " + str(registry))
        return []
    try:
        tree = ast.parse(registry.read_text(encoding="utf-8"))
        for call in ast.walk(tree):
            if (isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute) and
                    call.func.attr == "register" and call.args and
                    isinstance(call.args[0], ast.Constant) and
                    isinstance(call.args[0].value, str)):
                registered.add(call.args[0].value)
    except (SyntaxError, UnicodeError) as exc:
        errors.append("Cannot parse task registry: " + str(exc))
    for name, config in TASK_CONFIGS.items():
        if name not in registered:
            errors.append("Missing registered training task: " + name)
        if not (envs / config).is_file():
            errors.append("Missing task configuration: " + str(envs / config))
    return sorted(registered)


def check_training_resources(root, errors):
    resource_root = root / "training/legged_gym/resources"
    packages = {"legged_gym": root / "training/legged_gym"}
    # Resolve package:// only through actual package metadata; do not guess by
    # matching mesh basenames, which can silently select the wrong resource.
    for manifest in root.rglob("package.xml"):
        try:
            name = ET.parse(str(manifest)).getroot().findtext("name")
            if name:
                packages[name] = manifest.parent
        except ET.ParseError as exc:
            errors.append("Invalid package manifest: {}: {}".format(manifest, exc))
    references = set()

    def require(source, uri):
        if "$" in uri or "{" in uri:
            errors.append("Unresolved training resource expression: {}: {}".format(source, uri))
            return
        if uri.startswith("package://"):
            parts = uri[len("package://"):].split("/", 1)
            if len(parts) != 2 or parts[0] not in packages:
                errors.append("Unresolved training package URI: {}: {}".format(source, uri))
                return
            path = packages[parts[0]] / unquote(parts[1])
        elif uri.startswith("file://"):
            path = Path(unquote(uri[len("file://"):]))
        elif "://" in uri:
            errors.append("Non-local training resource: {}: {}".format(source, uri))
            return
        else:
            path = source.parent / unquote(uri)
        references.add((str(source), uri))
        try:
            path.resolve().relative_to(root)
        except ValueError:
            errors.append("Training resource escapes repository: {}: {}".format(source, uri))
            return
        if not path.is_file():
            errors.append("Missing training resource: {}: {}".format(source, uri))

    urdfs = sorted(resource_root.rglob("*.urdf"))
    if not urdfs:
        errors.append("No training URDF resources found.")
    for path in urdfs:
        try:
            document = ET.parse(str(path))
        except ET.ParseError as exc:
            errors.append("Invalid training URDF: {}: {}".format(path, exc))
            continue
        for node in document.iter():
            if node.tag.rsplit("}", 1)[-1] in ("mesh", "texture"):
                uri = node.attrib.get("filename")
                if uri:
                    require(path, uri)
    for path in resource_root.rglob("*.obj"):
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            fields = line.split()
            if fields and fields[0] == "mtllib":
                for material in fields[1:]:
                    require(path, material)
    for path in resource_root.rglob("*.mtl"):
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            fields = line.split()
            if fields and (fields[0].lower().startswith("map_") or
                           fields[0].lower() in ("bump", "disp", "decal", "refl")):
                # Texture names follow any MTL options; release assets use
                # unquoted, whitespace-free names.
                require(path, fields[-1])
    return {"urdf_files": len(urdfs), "resource_references": len(references)}


def check_links(root, errors):
    documents = [root / "README.md", root / "THIRD_PARTY_NOTICES.md",
                 root / "training/README.md", root / "training/legged_gym/README.md",
                 root / "training/rsl_rl/README.md", root / "deployment/README.md",
                 root / "tools/README.md"]
    documents.extend(sorted((root / "docs").rglob("*.md")))
    count = 0
    for path in documents:
        if not path.is_file():
            errors.append("Missing maintained documentation: " + str(path))
            continue
        text = re.sub(r"```.*?```", "", path.read_text(encoding="utf-8"), flags=re.S)
        targets = re.findall(r"!?\[[^\]\n]*\]\(\s*(<[^>]+>|[^\s)]+)", text)
        targets += re.findall(r"^\s*\[[^\]]+\]:\s*(<[^>]+>|\S+)", text, re.M)
        for target in targets:
            target = target.strip("<>")
            parts = urlsplit(target)
            if parts.scheme or parts.netloc or not parts.path:
                continue
            count += 1
            destination = (path.parent / unquote(parts.path)).resolve()
            try:
                destination.relative_to(root)
            except ValueError:
                errors.append("Documentation link escapes repository: {}: {}".format(path, target))
                continue
            if not destination.exists():
                errors.append("Broken documentation link: {}: {}".format(path, target))
    return {"documents_checked": len(documents), "relative_links_checked": count}


def check_policy_ignore(root, errors, notes):
    policy_dir = root / "deployment/src/legged_control/legged_controllers/NetController"
    config_path = policy_dir / "config/config.info"
    if not (root / ".gitignore").is_file():
        errors.append("Missing root .gitignore.")
    if not config_path.is_file():
        errors.append("Missing deployment policy configuration: " + str(config_path))
        return []
    match = re.search(r"policy_names\s*\{([^}]+)\}", config_path.read_text(), re.S)
    slots = re.findall(r"\[(\d+)\]\s+(\S+)", match.group(1)) if match else []
    expected_slots = list(enumerate(["A.pt", "recovery.pt", "A.pt", "B.pt", "C.pt", "D.pt", "E.pt", "F.pt"]))
    if [(int(index), name) for index, name in slots] != expected_slots:
        errors.append("Deployment policy slots differ from the configured A–F mapping.")
    recovery = re.search(r"^recovery_policy\s+(\S+)", config_path.read_text(), re.M)
    if not recovery or recovery.group(1) != "recovery.pt":
        errors.append("Expected recovery_policy recovery.pt.")
    names = [name for _, name in slots]
    if recovery:
        names.append(recovery.group(1))
    expected_files = {"recovery.pt", "A.pt", "B.pt", "C.pt", "D.pt", "E.pt", "F.pt"}
    actual_files = {path.name for path in (policy_dir / "policy").glob("*.pt")}
    if actual_files != expected_files:
        errors.append("Deployment policy files differ from the seven expected models.")
    models = sorted({(policy_dir / "policy" / name).relative_to(root).as_posix() for name in names})
    for model in models:
        if not (root / model).is_file():
            errors.append("Missing deployment policy: " + model)
    if not shutil.which("git"):
        notes.append("Git unavailable; ignore-rule check skipped.")
        return models
    env = os.environ.copy()
    env.update({"GIT_CONFIG_NOSYSTEM": "1", "GIT_CONFIG_GLOBAL": os.devnull})
    with tempfile.TemporaryDirectory(prefix="qrc-ignore-check-") as temporary:
        proc = subprocess.run(["git", "init", "-q", temporary], env=env,
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        if proc.returncode:
            errors.append("Could not create isolated Git ignore check: " + proc.stderr.strip())
            return models
        command = ["git", "--git-dir", str(Path(temporary) / ".git"),
                   "--work-tree", str(root), "-c", "core.excludesFile=" + os.devnull,
                   "check-ignore", "--no-index", "-z", "--stdin"]
        proc = subprocess.run(command, input="\0".join(models) + "\0", cwd=str(root),
                              env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        if proc.returncode not in (0, 1):
            errors.append("Git ignore check failed: " + proc.stderr.strip())
        for ignored in proc.stdout.split("\0"):
            if ignored:
                errors.append("Supplied deployment policy is ignored by Git: " + ignored)
    return models


def verify(root, skip_deployment=False):
    errors, notes = [], []
    files, libraries = source_files(root, errors)
    result = {
        "scope": "Static checks only; no training, ROS nodes, or Torch models executed.",
        "python_files_parsed": check_python(files, errors),
        "registered_tasks": check_tasks(root, errors),
        "training_resources": check_training_resources(root, errors),
        "documentation": check_links(root, errors),
        "deployment_policy_files": check_policy_ignore(root, errors, notes),
        "precompiled_libraries": libraries,
    }
    if skip_deployment:
        notes.append("Deployment resource/xacro/launch checks explicitly skipped.")
    else:
        checker = root / "deployment/scripts/check_package.py"
        if not checker.is_file():
            errors.append("Missing deployment checker: " + str(checker))
        else:
            try:
                proc = subprocess.run([sys.executable, str(checker)], cwd=str(checker.parent.parent),
                                      stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                      text=True, timeout=420)
                try:
                    result["deployment"] = json.loads(proc.stdout)
                except ValueError:
                    result["deployment"] = {"stdout": proc.stdout, "stderr": proc.stderr}
                if proc.returncode:
                    errors.append("Deployment static checker failed; see deployment report.")
            except (OSError, subprocess.TimeoutExpired) as exc:
                errors.append("Could not complete deployment static checker: " + str(exc))
    result.update({"passed": not errors, "files_scanned": len(files),
                   "errors": errors, "notes": notes})
    return scrub(result, root)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-deployment", action="store_true",
                        help="skip the nested deployment resource/xacro/launch checker")
    parser.add_argument("--report", type=Path, help="write the JSON result to this file")
    args = parser.parse_args()
    root = Path(__file__).resolve().parent.parent
    result = verify(root, args.skip_deployment)
    text = json.dumps(result, indent=2, ensure_ascii=True) + "\n"
    if args.report:
        args.report.write_text(text, encoding="utf-8")
    print(text, end="")
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
