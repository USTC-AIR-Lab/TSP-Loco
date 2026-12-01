# Advancing Terrain-Specific Policies for Robust Deployment: Practical Quadruped Locomotion in IROS 2025 Quadruped Robot Challenges

**TSP-Loco** takes its name from **T**errain-**S**pecific **P**olicies for Quadruped **Loco**motion.

Accepted for publication in **[IEEE Robotics and Automation Practice (RA-P)](https://www.ieee-ras.org/publications/ra-p/)**, a peer-reviewed journal of the IEEE Robotics and Automation Society focused on real-world validation and practical impact.

We developed six locomotion policies for the Unitree Go2 to handle obstacles ranging from pallets and pipes to open-riser stairs. The system earned **Second Prize** at the IROS 2025 Quadruped Robot Challenges (QRC).

## See the Go2 in action

<table>
  <tr>
    <th width="50%">Terrain C · Pallets and pipes</th>
    <th width="50%">Terrain E · Cubic stepfields</th>
  </tr>
  <tr>
    <td><a href="media/real-robot-pallets.mp4"><img src="media/real-robot-pallets.gif" width="480" alt="Unitree Go2 stepping onto a pallet on terrain C"></a></td>
    <td><a href="media/stepfield-backward.mp4"><img src="media/stepfield-backward.gif" width="480" alt="Real Go2 walking backward across staggered wooden blocks"></a></td>
  </tr>
  <tr>
    <td valign="top">The Go2 steps up onto pallets and crosses gaps between platforms. <a href="media/real-robot-pallets.mp4">Watch (11 s)</a></td>
    <td valign="top">The Go2 traverses the staggered blocks backward using the policy trained for this lane. <a href="media/stepfield-backward.mp4">Watch (8 s)</a></td>
  </tr>
  <tr>
    <th>Body contact estimation</th>
    <th>Autonomous fall recovery</th>
  </tr>
  <tr>
    <td><a href="media/box-contact-estimates.mp4"><img src="media/box-contact-estimates.gif" width="480" alt="Go2 crossing a box beside traces of the estimated contact probabilities for its head and four legs"></a></td>
    <td><a href="media/box-fall-recovery.mp4"><img src="media/box-fall-recovery.gif" width="480" alt="Go2 self-righting from an inverted position inside a shallow wooden box"></a></td>
  </tr>
  <tr>
    <td valign="top">The traces show predicted head and leg contact probabilities as the robot crosses a 30 cm box in both directions. <a href="media/box-contact-estimates.mp4">View the traces (12 s)</a></td>
    <td valign="top">Starting on its back inside a box, the Go2 rolls over and regains its footing. <a href="media/box-fall-recovery.mp4">Watch (4 s)</a></td>
  </tr>
  <tr>
    <th>Outdoor deployment</th>
    <th>Full-course Gazebo replay</th>
  </tr>
  <tr>
    <td><a href="media/outdoor-steps.mp4"><img src="media/outdoor-steps.gif" width="480" alt="Real Go2 climbing uneven stone steps outdoors"></a></td>
    <td><a href="media/gazebo-course.mp4"><img src="media/gazebo-policy-switch.gif" width="480" alt="Gazebo replay showing the active policy changing from B to C at the region boundary"></a></td>
  </tr>
  <tr>
    <td valign="top">Outside the competition arena, the robot climbs uneven stone steps. <a href="media/outdoor-steps.mp4">Watch (10 s)</a></td>
    <td valign="top">Follow the active policy and map position as the Go2 traverses A–F using Gazebo ground truth. <a href="media/gazebo-course.mp4">Watch the run (1 min 21 s, 1.5× playback)</a></td>
  </tr>
</table>

## How the system works

**Terrain-specific training.** Each course lane has its own training curriculum. In Isaac Gym we vary the obstacle geometry across ten difficulty levels and tailor velocity commands to the maneuver. For example, the policy for cubic stepfields learns to traverse them backward.

![Six simulated training terrains, each shown at levels 0 and 9: static ramps, sloped stepover, pallets and pipes, diagonal K-rails, cubic stepfields, and open-riser stairs](media/terrain-curriculum.jpg)

*Each pair shows the easiest and hardest training levels. Lanes A and B use static ramps and a sloped stepover in simulation. Their competition counterparts are rotating ramps and soft foam, respectively.*

**Body contact estimation.** An estimator learns from contact labels in simulation to infer body contact from recent proprioceptive measurements. The locomotion policy uses these estimates when a leg catches on an obstacle or the robot’s head makes contact.

**Policy switching and recovery.** On the robot, LiDAR-based localization determines which mapped terrain region the Go2 occupies, and a finite-state machine selects that region’s policy. If the IMU detects a fall, a recovery policy takes over. Once the Go2 regains its posture, terrain-specific control can resume. The Gazebo demonstration uses ground-truth localization.

## Use the release

The two directories correspond to the source code and terrain assets in Table II of the paper.

| Directory | Where to start |
| :--- | :--- |
| [Source_Code](Source_Code/README.md) | [Train and export a policy in Isaac Gym](Source_Code/training/README.md), [run the A–F Gazebo demo with the supplied policies](Source_Code/deployment/README.md), or [inspect the switching and recovery logic](Source_Code/docs/deployment_fsm.md). |
| [Terrain_Assets](Terrain_Assets/README.md) | [Browse the terrain URDFs](Terrain_Assets/urdf/) and [assembled examples](Terrain_Assets/examples/) with their meshes. |
