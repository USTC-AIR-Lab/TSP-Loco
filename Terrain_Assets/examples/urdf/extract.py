import re
import numpy as np

def extract_joint_xyz(urdf_text):
    # Match the xyz attribute in joint origins.
    pattern = r'(<joint[^>]*>\s*<origin[^>]*xyz=")([^"]+)(")'
    matches = list(re.finditer(pattern, urdf_text))
    return matches

if __name__ == "__main__":
    # Read the URDF file.
    file_path = "./urdf/temp.txt"
    with open(file_path, "r", encoding="utf-8") as f:
        urdf_text = f.read()

    matches = extract_joint_xyz(urdf_text)

    coords = []
    for m in matches:
        parts = [float(x) for x in m.group(2).split()]
        coords.append(parts)

    coords = np.array(coords)
    print("Original coordinates:")
    print(coords)

    # Create an array with the same shape to store transformed coordinates.
    coords1 = np.zeros_like(coords)
    for i in range(coords.shape[0]):
        # coords1[i,0] = (coords[i,0] - 1.945) * np.cos(15 / 180 * np.pi) - coords[i,2] * np.sin(15 / 180 * np.pi) + 1.945
        # coords1[i,1] = coords[i,1]
        # coords1[i,2] = (coords[i,0] - 1.945) * np.sin(15 / 180 * np.pi) + coords[i,2] * np.cos(15 / 180 * np.pi)

        coords1[i,0] = (coords[i,0] - 4.345) * np.cos(15 / 180 * np.pi) + coords[i,2] * np.sin(15 / 180 * np.pi) + 4.345
        coords1[i,1] = coords[i,1]
        coords1[i,2] = (4.345 - coords[i,0]) * np.sin(15 / 180 * np.pi) + coords[i,2] * np.cos(15 / 180 * np.pi)

        # coords1[i,0] = (coords[i,0] + 3.923) * np.cos(15 / 180 * np.pi) - coords[i,2] * np.sin(15 / 180 * np.pi) - 3.923
        # coords1[i,1] = coords[i,1]
        # coords1[i,2] = (coords[i,0] + 3.923) * np.sin(15 / 180 * np.pi) + coords[i,2] * np.cos(15 / 180 * np.pi)

        # coords1[i,0] = (coords[i,0] + 1.523) * np.cos(15 / 180 * np.pi) + coords[i,2] * np.sin(15 / 180 * np.pi) - 1.523
        # coords1[i,1] = coords[i,1]
        # coords1[i,2] = (-1.523 - coords[i,0]) * np.sin(15 / 180 * np.pi) + coords[i,2] * np.cos(15 / 180 * np.pi)

    print("\nTransformed coordinates:")
    print(coords1)

    # Replace xyz values in the URDF.
    new_urdf = urdf_text
    for m, new_xyz in zip(matches, coords1):
        xyz_str = f"{new_xyz[0]:.6f} {new_xyz[1]:.6f} {new_xyz[2]:.6f}"
        new_urdf = new_urdf.replace(m.group(0), f'{m.group(1)}{xyz_str}{m.group(3)}', 1)

    # Save the updated URDF.
    with open(file_path, "w", encoding="utf-8") as f:
        f.write(new_urdf)

    print("\nTransformed coordinates were written to:", file_path)
