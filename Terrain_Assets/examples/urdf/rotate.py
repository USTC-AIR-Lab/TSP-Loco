import numpy as np

xyz = np.array([[-2.7229999990905753, -2.402500000000005, 0.3000000000000003]])
xyz1 = np.zeros_like(xyz)
for i in range(xyz.shape[0]):
    # xyz1[i,0] = (xyz[i,0] - 4.345) * np.cos(15 / 180 * np.pi) + xyz[i,2] * np.sin(15 / 180 * np.pi) + 4.345
    # xyz1[i,1] = xyz[i,1]
    # xyz1[i,2] = (4.345 - xyz[i,0]) * np.sin(15 / 180 * np.pi) + xyz[i,2] * np.cos(15 / 180 * np.pi)

    # xyz1[i,0] = (xyz[i,0] - 1.945) * np.cos(15 / 180 * np.pi) - xyz[i,2] * np.sin(15 / 180 * np.pi) + 1.945
    # xyz1[i,1] = xyz[i,1]
    # xyz1[i,2] = (xyz[i,0] - 1.945) * np.sin(15 / 180 * np.pi) + xyz[i,2] * np.cos(15 / 180 * np.pi)

    # xyz1[i,0] = (xyz[i,0] + 3.923) * np.cos(15 / 180 * np.pi) - xyz[i,2] * np.sin(15 / 180 * np.pi) - 3.923
    # xyz1[i,1] = xyz[i,1]
    # xyz1[i,2] = (xyz[i,0] + 3.923) * np.sin(15 / 180 * np.pi) + xyz[i,2] * np.cos(15 / 180 * np.pi)

    xyz1[i,0] = (xyz[i,0] + 1.523) * np.cos(15 / 180 * np.pi) + xyz[i,2] * np.sin(15 / 180 * np.pi) - 1.523
    xyz1[i,1] = xyz[i,1]
    xyz1[i,2] = (-1.523 - xyz[i,0]) * np.sin(15 / 180 * np.pi) + xyz[i,2] * np.cos(15 / 180 * np.pi)
print(xyz1)
print(np.arctan(0.1722/0.55))