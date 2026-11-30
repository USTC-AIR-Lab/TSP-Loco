import sys
import os
LEGGED_GYM_ROOT_DIR = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
def scale_obj_z(input_file: str, n: int, denominator: int = 8):
    """
    Scale z coordinates in an OBJ file by n/denominator.
    The output file is named stepfield_n.obj.
    """
    scale = n / denominator
    output_file = f"{LEGGED_GYM_ROOT_DIR}/meshes/stepfield/stepfield_{n}.obj"

    with open(input_file, "r") as fin, open(output_file, "w") as fout:
        for line in fin:
            if line.startswith("v "):  # Vertex row.
                parts = line.strip().split()
                x, y, z = map(float, parts[1:4])
                z *= scale
                fout.write(f"v {x} {y} {z}\n")
            else:
                fout.write(line)

    print(f"Generated: {os.path.relpath(output_file, LEGGED_GYM_ROOT_DIR)}")

if __name__ == "__main__":

    input_file = f"{LEGGED_GYM_ROOT_DIR}/meshes/stepfield/stepfield_8.obj"

    for n in range(1, 11):  # 1/8 to 10/8.
        if n == 8: continue
        scale_obj_z(input_file, n)
