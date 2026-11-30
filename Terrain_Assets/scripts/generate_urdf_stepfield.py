"""
tile_urdf.py

Treat a block made of multiple stepfields as one tile, then copy and translate
it on the XY plane to build a larger terrain.

Python 3.9+ (uses xml.etree.ElementTree.indent)
Usage:
  python3 tile_urdf.py input.urdf output.urdf
Optional arguments:
  --block-w, --block-h    single block size in x and y (default 2.4, 1.2)
  --target-w, --target-h  target map size (default 7.2, 7.2)
  --prefix                generated stepfield name prefix (default "stepfield")
"""
import xml.etree.ElementTree as ET
import os
LEGGED_GYM_ROOT_DIR = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
import argparse
import re
import copy
import sys
from typing import Tuple

def display_path(path: str) -> str:
    try:
        return os.path.relpath(path, LEGGED_GYM_ROOT_DIR)
    except ValueError:
        return os.path.basename(path)

def parse_xyz(xyz: str) -> Tuple[float, float, float]:
    parts = xyz.strip().split()
    return float(parts[0]), float(parts[1]), float(parts[2]) if len(parts) > 2 else 0.0

def format_xyz(t: Tuple[float, float, float]) -> str:
    return " ".join(f"{v:.6f}" for v in t)

def find_stepfields(root: ET.Element):
    """Find original stepfield links and their matching joints, when present."""
    stepfields = []
    # Build a link lookup.
    link_map = {}
    for link in root.findall('link'):
        name = link.get('name', '')
        m = re.match(r'^stepfield_(\d+)$', name)
        if m:
            link_map[name] = link

    # Find the joint for each link where joint child/link matches the link name.
    for linkname, link in link_map.items():
        joint_elem = None
        for joint in root.findall('joint'):
            child = joint.find('child')
            if child is not None and child.get('link') == linkname:
                joint_elem = joint
                break
        idx = re.match(r'^stepfield_(\d+)$', linkname).group(1)
        stepfields.append((idx, joint_elem, link))
    # Preserve the source link order, which may matter for downstream tools.
    return stepfields

def build_tiled_urdf(infile: str, outfile: str,
                     block_w: float = 2.4, block_h: float = 1.2,
                     target_w: float = 7.2, target_h: float = 7.2,
                     prefix: str = "stepfield"):
    tree = ET.parse(infile)
    root = tree.getroot()

    stepfields = find_stepfields(root)
    if not stepfields:
        raise RuntimeError("No link matching 'stepfield_\\d+' was found in the input URDF.")

    # Compute the tile count.
    tiles_x = int(round(target_w / block_w))
    tiles_y = int(round(target_h / block_h))
    if tiles_x <= 0 or tiles_y <= 0:
        raise ValueError("Tile counts must be positive. Check the block and target sizes.")
    # Warn if the target size is not an exact multiple of the block size.
    if abs(tiles_x * block_w - target_w) > 1e-6 or abs(tiles_y * block_h - target_h) > 1e-6:
        print(f"Note: target ({target_w},{target_h}) / block ({block_w},{block_h}) gives tiles ({tiles_x},{tiles_y}); "
              "the division may not be exact, so the script uses the rounded tile count.", file=sys.stderr)

    # Create a new robot root with the original tag and attributes.
    new_root = ET.Element(root.tag, root.attrib)

    # Copy all children except the source stepfield links and joints.
    for child in root:
        skip = False
        if child.tag == 'link':
            name = child.get('name', '')
            if re.match(r'^stepfield_\d+$', name):
                skip = True
        elif child.tag == 'joint':
            c = child.find('child')
            if c is not None and re.match(r'^stepfield_\d+$', c.get('link', '')):
                skip = True
        if not skip:
            new_root.append(copy.deepcopy(child))

    # Copy stepfields for each tile, including the source tile at tx=0, ty=0.
    total_created = 0
    for tx in range(tiles_x):
        for ty in range(tiles_y):
            offset_x = tx * block_w
            offset_y = ty * block_h
            for idx, joint_elem, link_elem in stepfields:
                # new names
                new_link_name = f"{prefix}_{tx}_{ty}_{idx}"
                new_joint_name = f"{new_link_name}_joint"

                # Copy the link and rename it.
                new_link = copy.deepcopy(link_elem)
                new_link.set('name', new_link_name)

                # Copy the joint, when present, then update its child link, origin, and name.
                if joint_elem is not None:
                    new_joint = copy.deepcopy(joint_elem)
                    new_joint.set('name', new_joint_name)
                    child = new_joint.find('child')
                    if child is not None:
                        child.set('link', new_link_name)
                    # Update only the joint origin xyz.
                    origin = new_joint.find('origin')
                    if origin is not None and origin.get('xyz'):
                        try:
                            x, y, z = parse_xyz(origin.get('xyz'))
                            x += offset_x
                            y += offset_y
                            origin.set('xyz', format_xyz((x, y, z)))
                        except Exception:
                            # Leave malformed xyz values unchanged.
                            pass
                    new_root.append(new_joint)

                new_root.append(new_link)
                total_created += 1

    new_tree = ET.ElementTree(new_root)
    ET.indent(new_tree, space="  ", level=0)
    new_tree.write(outfile, encoding='utf-8', xml_declaration=True)

    print(f"Done: generated {total_created} stepfields from {len(stepfields)} source stepfields ({tiles_x} x {tiles_y} tiles).")
    print(f"Output file: {display_path(outfile)}")

def main():
    p = argparse.ArgumentParser(description="Tile a stepfield block on the XY plane to build a larger terrain.")
    p.add_argument("--infile", type=str, default=f"{LEGGED_GYM_ROOT_DIR}/scripts/temp.txt", help="input URDF file with source stepfields")
    p.add_argument("--outfile", type=str, default=f"{LEGGED_GYM_ROOT_DIR}/scripts/temp1.txt", help="output URDF file")
    p.add_argument("--block-w", type=float, default=2.4, help="block width along x in meters, default 2.4")
    p.add_argument("--block-h", type=float, default=2.4, help="block height along y in meters, default 1.2")
    p.add_argument("--target-w", type=float, default=7.2, help="target map width in meters, default 7.2")
    p.add_argument("--target-h", type=float, default=7.2, help="target map height in meters, default 7.2")
    p.add_argument("--prefix", type=str, default="stepfield", help="generated stepfield name prefix, default 'stepfield'")
    args = p.parse_args()

    build_tiled_urdf(args.infile, args.outfile,
                     block_w=args.block_w, block_h=args.block_h,
                     target_w=args.target_w, target_h=args.target_h,
                     prefix=args.prefix)

if __name__ == "__main__":
    main()
