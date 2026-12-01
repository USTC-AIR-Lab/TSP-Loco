# Advancing Terrain-Specific Policies for Robust Deployment: Practical Quadruped Locomotion in IROS 2025 Quadruped Robot Challenges

**TSP-Loco** takes its name from **T**errain-**S**pecific **P**olicies for Quadruped **Loco**motion.

Accepted for publication in **[IEEE Robotics and Automation Practice (RA-P)](https://www.ieee-ras.org/publications/ra-p/)**, a peer-reviewed journal of the IEEE Robotics and Automation Society focused on real-world validation and practical impact.

We developed six locomotion policies for the Unitree Go2 to handle obstacles ranging from pallets and pipes to open-riser stairs. The system earned **Second Prize** at the IROS 2025 Quadruped Robot Challenges (QRC).

## See the Go2 in action

### Terrain-specific locomotion

<p>
  <a href="media/real-robot-pallets.mp4"><img src="media/real-robot-pallets.gif" width="400" alt="Go2 stepping onto a pallet on terrain C"></a>
  <a href="media/stepfield-backward.mp4"><img src="media/stepfield-backward.gif" width="400" alt="Go2 walking backward across staggered wooden blocks on terrain E"></a>
</p>

On [pallets and pipes (11 s)](media/real-robot-pallets.mp4), the Go2 steps up and crosses gaps between platforms. On [cubic stepfields (8 s)](media/stepfield-backward.mp4), it walks backward using the policy trained for that lane.

### Body contact estimation and fall recovery

<p>
  <a href="media/box-contact-estimates.mp4"><img src="media/box-contact-estimates.gif" width="400" alt="Go2 crossing a box alongside estimated contact probabilities for its head and four legs"></a>
  <a href="media/box-fall-recovery.mp4"><img src="media/box-fall-recovery.gif" width="400" alt="Go2 rolling over and standing up from an inverted position inside a shallow wooden box"></a>
</p>

The [contact traces (12 s)](media/box-contact-estimates.mp4) show how predicted head and leg contact probabilities change as the robot crosses a 30 cm box in both directions. In the [recovery trial (4 s)](media/box-fall-recovery.mp4), the robot starts on its back inside a box and regains its footing.

### Outdoor steps and full-course simulation

<p>
  <a href="media/outdoor-steps.mp4"><img src="media/outdoor-steps.gif" width="400" alt="Go2 climbing uneven stone steps outdoors"></a>
  <a href="media/gazebo-course.mp4"><img src="media/gazebo-policy-switch.gif" width="400" alt="Gazebo replay showing the active policy changing from B to C at the region boundary"></a>
</p>

The [outdoor trial (10 s)](media/outdoor-steps.mp4) shows the Go2 climbing uneven stone steps. The [full A–F Gazebo replay (1 min 21 s, 1.5× playback)](media/gazebo-course.mp4) shows the active policy and the robot’s location on the course map.

## How the system works

**Terrain-specific training.** Each course lane has its own training curriculum. In Isaac Gym we vary the obstacle geometry across ten difficulty levels and tailor velocity commands to the maneuver. For example, the policy for cubic stepfields learns to traverse them backward.

![Six simulated training terrains, each shown at levels 0 and 9: static ramps, sloped stepover, pallets and pipes, diagonal K-rails, cubic stepfields, and open-riser stairs](media/terrain-curriculum.jpg)

*Each pair shows the easiest and hardest training levels. Lanes A and B use static ramps and a sloped stepover in simulation. Their competition counterparts are rotating ramps and soft foam, respectively.*

**Body contact estimation.** An estimator learns from contact labels in simulation to infer body contact from recent proprioceptive measurements. The locomotion policy uses these estimates when a leg catches on an obstacle or the robot’s head makes contact.

![Learning architecture showing how proprioceptive history feeds the body contact estimator and how estimated contacts reach the locomotion policy](media/contact-aware-training.jpg)

**Policy switching and recovery.** On the robot, LiDAR-based localization determines which mapped terrain region the Go2 occupies, and a finite-state machine selects that region’s policy. If the IMU detects a fall, a recovery policy takes over. Once the Go2 regains its posture, terrain-specific control can resume. The Gazebo demonstration uses ground-truth localization.

![Deployment diagram showing how LiDAR localization and IMU measurements guide selection of a terrain-specific policy or the recovery policy](media/policy-switching.jpg)

## Use the release

The two directories correspond to the source code and terrain assets in Table II of the paper.

- [Source_Code](Source_Code/README.md) includes instructions to [train and export a policy](Source_Code/training/README.md) and [run the A–F Gazebo demo](Source_Code/deployment/README.md), along with the [switching and recovery logic](Source_Code/docs/deployment_fsm.md).
- [Terrain_Assets](Terrain_Assets/README.md) contains the [terrain URDFs](Terrain_Assets/urdf/), meshes, and [assembled examples](Terrain_Assets/examples/).
