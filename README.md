# TSP-Loco

**Terrain-Specific Policies for Quadruped Locomotion**

This repository provides the source code and terrain assets listed in Table II of the accompanying paper.

*Advancing Terrain-Specific Policies for Robust Deployment: Practical Quadruped Locomotion in IROS 2025 Quadruped Robot Challenges*

**Accepted for publication in [IEEE Robotics and Automation Practice (RA-P)](https://www.ieee-ras.org/publications/ra-p/).**

RA-P is a peer-reviewed journal of the IEEE Robotics and Automation Society that emphasizes real-world validation, reproducibility, and practical impact in robotics and automation.

## Demonstrations

| Gazebo traversal | Real robot |
| --- | --- |
| ![Go2 switches from policy B to C during a Gazebo traversal](media/gazebo-policy-switch.gif) | [![Go2 climbing onto the pallets in terrain C](media/real-robot-pallets.gif)](media/real-robot-pallets.mp4) |
| Recorded switch from policy B to C using Gazebo ground-truth localization. | Go2 crossing the pallets in terrain C. [Watch the video (MP4)](media/real-robot-pallets.mp4). |

## Repository contents

| Directory | Contents |
| --- | --- |
| [`Source_Code`](Source_Code/README.md) | Isaac Gym training code, body contact estimation, and ROS/Gazebo deployment, including exported policies for terrains A–F and fall recovery. |
| [`Terrain_Assets`](Terrain_Assets/README.md) | URDF models and meshes of QRC-inspired terrains at multiple difficulty levels. |

## Getting started

- [Train and export a policy in Isaac Gym](Source_Code/training/README.md)
- [Run the A–F Gazebo demo with the provided policies](Source_Code/deployment/README.md)
