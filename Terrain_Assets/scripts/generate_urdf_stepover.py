import xml.etree.ElementTree as ET
import xml.dom.minidom as minidom
import os
LEGGED_GYM_ROOT_DIR = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
def generate_tiled_urdf(template_file, output_file, num_x=5, num_y=5, tile_size=1.2):
    # Read the template URDF.
    tree = ET.parse(template_file)
    root = tree.getroot()

    # Find the source link.
    template_link = root.find("link[@name='stepover_1']")

    for i in range(num_x):
        for j in range(num_y):
            name = f"stepover_{i}_{j}"

            # joint
            joint = ET.Element("joint", {
                "name": f"{name}_joint",
                "type": "fixed"
            })
            ET.SubElement(joint, "origin", {
                "rpy": "0 0 0",
                "xyz": f"{(i+0.5)*tile_size} {(j+0.5)*tile_size} 0.05"
            })
            ET.SubElement(joint, "parent", {"link": "world"})
            ET.SubElement(joint, "child", {"link": name})
            root.append(joint)

            # link
            link = ET.fromstring(ET.tostring(template_link))  # Deep copy.
            link.set("name", name)
            root.append(link)

    ET.indent(tree, space="  ")
    # Write the generated file.
    tree.write(output_file, encoding="utf-8", xml_declaration=True)

if __name__ == "__main__":
    template_file = f'{LEGGED_GYM_ROOT_DIR}/urdf/map_test.urdf'
    output_file = f'{LEGGED_GYM_ROOT_DIR}/urdf/map_stepover.urdf'
    generate_tiled_urdf(template_file, output_file, num_x=6, num_y=6, tile_size=1.2)
