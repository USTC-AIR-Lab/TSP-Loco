# Source code supplementary material

This package contains Isaac Gym training environments and reinforcement learning code, exported Go2 policies, and ROS/Gazebo deployment code for terrain-specific locomotion and recovery.

- [Training](training/README.md): dependencies, training, and policy export.
- [Deployment](deployment/README.md): build, simulation, and control.
- [FSM and recovery](docs/deployment_fsm.md): region selection and policy transitions.
- [Release tools](tools/README.md): source checks.
- [Third-party notices](THIRD_PARTY_NOTICES.md).

The deployment policies are `A.pt`–`F.pt` and `recovery.pt`. They accept a history of six 45-value observations and output 12 joint actions. Inference runs at 50 Hz with an action scale of 0.25.

Each command block starts from `Source_Code/`.

## Training

Set up the [training environment](training/README.md), then run from `Source_Code/`:

```bash
cd training
python legged_gym/legged_gym/scripts/train.py --task terrain_a --manuscript_commands --headless
```

## Gazebo demonstration

Set up the [deployment environment](deployment/README.md), then run:

```bash
cd deployment
./scripts/build_sim.sh
./scripts/run_demo.sh gui:=true
```

The demo uses Gazebo ground-truth localization. The deployment guide also describes manual control and optional LiDAR setup.
