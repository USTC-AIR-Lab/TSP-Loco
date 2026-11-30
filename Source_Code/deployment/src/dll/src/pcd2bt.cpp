#include <octomap/octomap.h>
#include <pcl/io/pcd_io.h>
#include <pcl/point_types.h>
#include <iostream>
#include <vector>
#include <cmath>

#include <pcl/common/transforms.h>  // <- 关键头文件
#include <Eigen/Dense>
#include <iostream>

using std::cout;
using std::endl;

// 以米为单位的半径判断邻居数量
static int countOccupiedNeighborsRadius(const octomap::OcTree& tree,
                                        const octomap::OcTreeKey& center_key,
                                        double radius_m) {
    int count = 0;
    double res = tree.getResolution();
    // 需要检查的步长（向外扩展多少 voxels）
    int steps = std::max(1, (int)std::ceil(radius_m / res));

    // 中心点坐标（体素中心）
    octomap::point3d center_coord = tree.keyToCoord(center_key);

    for (int dx = -steps; dx <= steps; ++dx) {
        for (int dy = -steps; dy <= steps; ++dy) {
            for (int dz = -steps; dz <= steps; ++dz) {
                if (dx == 0 && dy == 0 && dz == 0) continue; // 跳过自身

                octomap::OcTreeKey nk(center_key.k[0] + dx,
                                      center_key.k[1] + dy,
                                      center_key.k[2] + dz);

                // neighbor 的体素中心
                octomap::point3d nk_coord = tree.keyToCoord(nk);

                // 欧氏距离判断：只有在半径内才进一步检查是否占据
                double dist = std::sqrt(
                    (center_coord.x() - nk_coord.x()) * (center_coord.x() - nk_coord.x()) +
                    (center_coord.y() - nk_coord.y()) * (center_coord.y() - nk_coord.y()) +
                    (center_coord.z() - nk_coord.z()) * (center_coord.z() - nk_coord.z())
                );
                if (dist > radius_m) continue;

                // 在叶子层查找该 key 是否存在且占据
                octomap::OcTreeNode* n = const_cast<octomap::OcTree&>(tree).search(nk, tree.getTreeDepth());
                if (n && tree.isNodeOccupied(n)) ++count;
            }
        }
    }
    return count;
}

pcl::PointCloud<pcl::PointXYZ>::Ptr transformPointCloud(
    const pcl::PointCloud<pcl::PointXYZ>::Ptr& cloud,
    float tx, float ty, float tz,
    float roll, float pitch, float yaw)
{
    // 创建输出点云
    pcl::PointCloud<pcl::PointXYZ>::Ptr cloud_transformed(new pcl::PointCloud<pcl::PointXYZ>);

    // 构造刚体变换矩阵
    Eigen::Affine3f transform = Eigen::Affine3f::Identity();
    transform.translation() << tx, ty, tz;
    transform.rotate(Eigen::AngleAxisf(roll,  Eigen::Vector3f::UnitX()));
    transform.rotate(Eigen::AngleAxisf(pitch, Eigen::Vector3f::UnitY()));
    transform.rotate(Eigen::AngleAxisf(yaw,   Eigen::Vector3f::UnitZ()));

    // 对点云应用变换
    pcl::transformPointCloud(*cloud, *cloud_transformed, transform);

    return cloud_transformed;
}

int main(int argc, char** argv)  {
    // ====== 参数（按需调整） ======
    std::string pcd_path = argv[1];
    float tx = std::stof(argv[2]);
    float ty = std::stof(argv[3]);
    float tz = std::stof(argv[4]);
    float rx = std::stof(argv[5]);
    float ry = std::stof(argv[6]);
    float rz = std::stof(argv[7]);

    double resolution = 0.02;       // octree 分辨率
    double neighbor_radius_m = 0.2; // 邻域半径（米） —— 把它调小以“减少临近范围”
    int min_neighbors = 3;          // 少于此邻居数视为孤立点（outlier）
    std::string raw_bt = "map_raw.bt";
    std::string out_bt = "map_filtered.bt";
    // ==============================

    // 1) 载入点云
    pcl::PointCloud<pcl::PointXYZ>::Ptr cloud(new pcl::PointCloud<pcl::PointXYZ>);
    if (pcl::io::loadPCDFile<pcl::PointXYZ>(pcd_path, *cloud) == -1) {
        PCL_ERROR("Couldn't read file %s\n", pcd_path.c_str());
        return -1;
    }
    cout << "Loaded PCD: " << cloud->size() << " points\n";

    cloud = transformPointCloud(cloud, tx, ty, tz, rx, ry, rz);


    // 2) 构建 OctoMap 并插入点云
    octomap::OcTree tree(resolution);
    for (const auto& p : cloud->points) {
        tree.updateNode(octomap::point3d(p.x, p.y, p.z), true);
    }
    tree.updateInnerOccupancy();
    tree.writeBinary(raw_bt);
    cout << "Saved raw OctoMap: " << raw_bt << endl;

    // 3) 邻域半径滤波（先收集再移除）
    std::vector<octomap::OcTreeKey> to_remove;
    to_remove.reserve(100000);

    for (auto it = tree.begin_leafs(), end = tree.end_leafs(); it != end; ++it) {
        if (!tree.isNodeOccupied(*it)) continue;
        // 只处理叶子（最大深度）
        if (it.getDepth() != tree.getTreeDepth()) continue;

        octomap::OcTreeKey key = it.getKey();
        int neighbors = countOccupiedNeighborsRadius(tree, key, neighbor_radius_m);
        if (neighbors < min_neighbors) {
            to_remove.push_back(key);
        }
    }

    cout << "Detected outliers (to remove): " << to_remove.size() << endl;

    // 统一移除（update 为 free）
    for (const auto& k : to_remove) {
            octomap::point3d coord = tree.keyToCoord(k);
            tree.deleteNode(coord, tree.getTreeDepth());
        }
        tree.updateInnerOccupancy();

    if (!tree.writeBinary(out_bt)) {
        std::cerr << "Failed to write " << out_bt << std::endl;
        return -1;
    }
    cout << "Saved filtered OctoMap: " << out_bt << std::endl;

    cout << "Params: res=" << resolution
         << ", neighbor_radius_m=" << neighbor_radius_m
         << ", min_neighbors=" << min_neighbors << endl;

    return 0;
}
