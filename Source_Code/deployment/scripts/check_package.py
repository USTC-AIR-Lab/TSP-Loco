#!/usr/bin/env python3
"""Check the distributed source/resources without starting ROS nodes or models."""
import argparse
import csv
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
import xml.etree.ElementTree as ET
import zipfile


def check(root):
    src = root / 'src'
    errors, notes = [], []
    manifests = list(src.rglob('package.xml'))
    packages = {}
    for p in manifests:
        name = ET.parse(p).getroot().findtext('name')
        if name in packages:
            errors.append('Duplicate ROS package: ' + name)
        packages[name] = p.parent
    parsed = 0
    for p in src.rglob('*'):
        if p.is_file() and p.suffix in ('.launch', '.urdf', '.xacro', '.world'):
            try:
                doc = ET.parse(p)
                parsed += 1
            except ET.ParseError as e:
                errors.append(f'{p.relative_to(root)}: {e}')
                continue
            for node in doc.iter():
                for value in node.attrib.values():
                    refs = re.findall(r'\$\(find\s+([\w-]+)\)(/[^\s\"\'<>]*)', value)
                    refs += re.findall(r'package://([\w-]+)(/[^\s\"\'<>]*)', value)
                    for package, tail in refs:
                        if '$' in tail:
                            continue
                        if package in packages and not (packages[package] / tail.lstrip('/')).exists():
                            errors.append(f'{p.relative_to(root)}: missing {package}{tail}')
    for p in src.rglob('*.obj'):
        for line in p.read_text(errors='replace').splitlines():
            if line.startswith('mtllib '):
                for name in line.split()[1:]:
                    if not (p.parent / name).is_file():
                        errors.append(f'{p.relative_to(root)}: missing material {name}')
    for p in (root / 'scripts').glob('*.sh'):
        proc = subprocess.run(['bash', '-n', str(p)], capture_output=True, text=True)
        if proc.returncode:
            errors.append(proc.stderr.strip())
    policy_dir = packages['legged_controllers'] / 'NetController'
    config = (policy_dir / 'config/config.info').read_text()
    block = re.search(r'policy_names\s*\{([^}]+)\}', config, re.S).group(1)
    model_slots = re.findall(r'\[\d+\]\s+(\S+)', block)
    recovery = re.search(r'^recovery_policy\s+(\S+)', config, re.M)
    if recovery is None:
        errors.append('Missing recovery_policy setting')
    model_names = sorted(set(model_slots + ([recovery.group(1)] if recovery else [])))
    models = []
    for name in model_names:
        p = policy_dir / 'policy' / name
        if not p.is_file():
            errors.append('Missing configured policy ' + name)
            continue
        with zipfile.ZipFile(p) as z:
            code = '\n'.join(z.read(n).decode('utf-8', 'replace') for n in z.namelist()
                             if '/code/' in n and n.endswith('.py'))
        models.append({'file': name, 'contains_body_encoder': 'body_encoder' in code})
    navigation = packages.get('spline_tracking')
    if navigation:
        for settings in (navigation / 'region/model_settings').glob('*.csv'):
            rows = list(csv.reader(settings.open()))
            points_file = navigation / 'region/points' / settings.name
            if not points_file.is_file():
                errors.append('Missing polygon CSV for ' + settings.stem)
                continue
            points = list(csv.reader(points_file.open()))
            polygon_count = sum(any(i < len(row) and row[i].strip().lower() not in ('', 'nan')
                                    for row in points[1:])
                                for i in range(0, len(points[0]), 2))
            if len(rows) != polygon_count:
                errors.append('Polygon/model row count differs: ' + settings.stem)
            for row in rows:
                if len(row) != 2 or not (0 <= int(row[0]) < len(model_slots)):
                    errors.append('Invalid region model index: ' + settings.stem)
    ros_checks = []
    env = os.environ.copy()
    env['ROS_PACKAGE_PATH'] = str(src) + ':/opt/ros/noetic/share'
    env['ROS_DISTRO'] = 'noetic'
    env['CMAKE_PREFIX_PATH'] = '/opt/ros/noetic'
    env['PYTHONPATH'] = '/opt/ros/noetic/lib/python3/dist-packages:' + env.get('PYTHONPATH', '')
    env['PATH'] = '/opt/ros/noetic/bin:/usr/bin:/bin:' + env.get('PATH', '')
    xacro = Path('/opt/ros/noetic/bin/xacro')
    roslaunch = Path('/opt/ros/noetic/bin/roslaunch')
    if xacro.is_file() and roslaunch.is_file():
        with tempfile.TemporaryDirectory(prefix='qrc-package-check-') as temp:
            env['ROS_HOME'] = temp
            descriptions = [
                ('go2', packages['legged_unitree_description'] / 'urdf/robot.xacro', ['robot_type:=go2']),
                ('course', packages['QRCMap'] / 'urdf/map_0.urdf', []),
            ]
            for name, path, args in descriptions:
                command = ['/usr/bin/python3', str(xacro), str(path)] + args
                proc = subprocess.run(command, env=env, capture_output=True, text=True, timeout=90)
                entry = {'check': name + '_xacro', 'returncode': proc.returncode}
                if proc.returncode:
                    errors.append(name + ' xacro: ' + proc.stderr[-2000:])
                else:
                    doc = ET.fromstring(proc.stdout)
                    for mesh in doc.iter('mesh'):
                        uri = mesh.attrib.get('filename', '')
                        if uri.startswith('package://'):
                            package, tail = uri[len('package://'):].split('/', 1)
                            if package in packages and not (packages[package] / tail).is_file():
                                errors.append('Expanded mesh missing: ' + uri)
                ros_checks.append(entry)
            for joy, auto in (('true', 'false'), ('false', 'false'), ('true', 'true'), ('false', 'true')):
                command = ['/usr/bin/python3', str(roslaunch), '--files',
                           'legged_unitree_description', 'submission_simulation.launch',
                           'gui:=false', 'rviz:=false', 'joy:=' + joy, 'auto:=' + auto]
                proc = subprocess.run(command, env=env, capture_output=True, text=True, timeout=90)
                ros_checks.append({'check': 'simulation_launch_joy_' + joy + '_auto_' + auto,
                                   'returncode': proc.returncode,
                                   'files': proc.stdout.splitlines()})
                if proc.returncode:
                    errors.append('Launch resolution: ' + proc.stderr[-2000:])
    else:
        notes.append('ROS Noetic unavailable; xacro/launch resolution checks skipped.')
    if any(models) and not any(m['contains_body_encoder'] for m in models):
        notes.append('Included policies have no explicit body-contact encoder branch.')
    return {'passed': not errors, 'package_count': len(packages),
            'xml_files_parsed': parsed, 'configured_models': models,
            'configured_model_slots': model_slots,
            'recovery_policy': recovery.group(1) if recovery else None,
            'ros_checks': ros_checks, 'errors': errors, 'notes': notes,
            'scope': 'Static resource and launch parsing only; no ROS nodes or policies executed.'}


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--report', type=Path)
    args = parser.parse_args()
    result = check(Path(__file__).resolve().parent.parent)
    text = json.dumps(result, indent=2) + '\n'
    if args.report:
        args.report.write_text(text)
    print(text)
    raise SystemExit(0 if result['passed'] else 1)
