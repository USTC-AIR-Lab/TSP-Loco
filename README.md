<h1 align="center">Advancing Terrain-Specific Policies for Robust Deployment: Practical Quadruped Locomotion in IROS 2025 Quadruped Robot Challenges</h1>

<h3 align="center">Yiming&nbsp;Jiang, Shuwei&nbsp;Yao, Chengzhen&nbsp;Yan, Xinhao&nbsp;Lu, Qingchen&nbsp;Liu<sup>*</sup>, and Jiahu&nbsp;Qin</h3>

<p align="center">
  Department of Automation, University of Science and Technology of China
</p>

<p align="center">
  Accepted for publication in <a href="https://www.ieee-ras.org/publications/ra-p/"><strong>IEEE Robotics and Automation Practice (RA-P)</strong></a><br>
  <em>A peer-reviewed journal of the IEEE Robotics and Automation Society focused on real-world validation.</em>
</p>

## The QRC course

**TSP-Loco** (**T**errain-**S**pecific **P**olicies for Quadruped **Loco**motion) earned **Second Place** at the IROS 2025 Quadruped Robot Challenges (QRC) in Hangzhou. The six obstacle lanes pictured below tested foot placement on terrain ranging from soft foam to open-riser stairs. Our Unitree Go2 used a dedicated locomotion policy for each lane. [Official QRC event page](https://rise.skku.edu/iros2025qrc)

![QRC course layout with photos of the Go2 on A (rotating ramps), B (soft foam), C (pallets and pipes), D (diagonal K-rails), E (cubic stepfields), and F (stairs)](media/qrc-course.jpg)

## See the Go2 in action

### Terrain-specific locomotion

<p>
  <a href="media/rotating-ramps.mp4"><img src="media/rotating-ramps.webp" width="400" alt="A. Go2 crossing tilted circular platforms and stepping onto the floor"></a>
  <a href="media/soft-foam-stepover.mp4"><img src="media/soft-foam-stepover.webp" width="400" alt="B. Go2 entering the sloped stepover, crossing the wooden bars and stepping down on the far side"></a>
</p>

[**A · Rotating ramps** (12 s)](media/rotating-ramps.mp4) follows the Go2 across tilted disks and back onto the floor. [**B · Sloped stepover** (19 s)](media/soft-foam-stepover.mp4) shows the B policy on its physical test rig, from approach until the hind feet clear the last bar. The corresponding QRC lane used soft foam.

<p>
  <a href="media/real-robot-pallets.mp4"><img src="media/real-robot-pallets.webp" width="400" alt="C. Go2 crossing pallets of different heights and stepping off the last platform"></a>
  <a href="media/diagonal-k-rails.mp4"><img src="media/diagonal-k-rails.webp" width="400" alt="D. Go2 entering the diagonal K-rails, crossing successive beams and leaving the wooden lane"></a>
</p>

On [**C · Pallets and pipes** (22 s)](media/real-robot-pallets.mp4), the Go2 changes height between platforms, crosses a pipe and steps back onto level ground. On [**D · Diagonal K-rails** (20 s)](media/diagonal-k-rails.mp4), it crosses successive angled beams and clears the final rail with all four feet.

<p>
  <a href="media/stepfield-backward.mp4"><img src="media/stepfield-backward.webp" width="400" alt="E. Go2 backing onto the first blocks, turning and continuing across the cubic stepfield"></a>
  <a href="media/open-riser-stairs.mp4"><img src="media/open-riser-stairs.webp" width="400" alt="F. Go2 climbing open-riser stairs and reaching the landing"></a>
</p>

On [**E · Cubic stepfield** (27 s)](media/stepfield-backward.mp4), the Go2 backs onto the first row, changes direction among the blocks and continues across the gaps. On [**F · Open-riser stairs** (6 s)](media/open-riser-stairs.mp4), it climbs from the foot of the stairs to the top landing.

### Outdoor locomotion

<p>
  <a href="media/outdoor-gravel-and-grass.mp4"><img src="media/outdoor-gravel-and-grass.webp" width="400" alt="Go2 walking over loose gravel and up a grassy bank beside a fence"></a>
  <a href="media/outdoor-terraced-steps.mp4"><img src="media/outdoor-terraced-steps.webp" width="400" alt="Go2 climbing and descending broad terraced steps"></a>
</p>

[**Gravel and grass** (11 s)](media/outdoor-gravel-and-grass.mp4) · [**Terraced steps** (17 s)](media/outdoor-terraced-steps.mp4)

<p>
  <a href="media/outdoor-wooden-platforms.mp4"><img src="media/outdoor-wooden-platforms.webp" width="400" alt="Go2 climbing from a grassy depression onto wooden platforms with overhanging edges"></a>
  <a href="media/outdoor-uneven-stone-steps.mp4"><img src="media/outdoor-uneven-stone-steps.webp" width="400" alt="Go2 climbing uneven stone steps with gaps between slabs"></a>
</p>

[**Wooden platforms** (15 s)](media/outdoor-wooden-platforms.mp4) · [**Uneven stone steps** (13 s)](media/outdoor-uneven-stone-steps.mp4)

<p>
  <a href="media/outdoor-concrete-barrier.mp4"><img src="media/outdoor-concrete-barrier.webp" width="400" alt="Go2 stepping over a concrete barrier and landing on the pavement beyond it"></a>
</p>

[**Concrete barrier** (7 s)](media/outdoor-concrete-barrier.mp4)

### Body contact estimation and fall recovery

<p>
  <a href="media/box-contact-estimates.mp4"><img src="media/box-contact-estimates.gif" width="400" alt="Go2 crossing a box alongside estimated contact probabilities for its head and four legs"></a>
  <a href="media/box-fall-recovery.mp4"><img src="media/box-fall-recovery.gif" width="400" alt="Go2 rolling over and standing up from an inverted position inside a shallow wooden box"></a>
</p>

The [contact traces (12 s)](media/box-contact-estimates.mp4) show how predicted head and leg contact probabilities change as the robot crosses a 30 cm box in both directions. In the [recovery trial (4 s)](media/box-fall-recovery.mp4), the robot starts on its back inside a box and regains its footing.

### Full-course Gazebo replay

<p>
  <a href="media/gazebo-course.mp4"><img src="media/gazebo-policy-switch.gif" width="560" alt="Gazebo replay showing the active policy changing from B to C at the region boundary"></a>
</p>

The [full A–F replay (1 min 21 s, 1.5× playback)](media/gazebo-course.mp4) shows the active policy and the robot’s location using Gazebo ground truth. At **0:50–1:14**, the robot turns for the cubic stepfield, walks backward through E and switches to the stair policy for F.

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
