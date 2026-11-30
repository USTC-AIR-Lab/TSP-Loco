from scipy.spatial.transform import Rotation as R

# Source Euler angles in XYZ order.
euler_xyz = [0, -15, 45]  # Unit: degrees.
r = R.from_euler('xyz', euler_xyz, degrees=True)

# Convert to ZYX order.
euler_zyx = r.as_euler('zyx', degrees=True)
print(euler_zyx)

euler_xyz = [45.9929728, -10.54529059, 10.72858312]  # Unit: degrees.
r = R.from_euler('zyx', euler_xyz, degrees=True)

# Convert to XYZ order.
euler_zyx = r.as_euler('xyz', degrees=True)
print(euler_zyx)
