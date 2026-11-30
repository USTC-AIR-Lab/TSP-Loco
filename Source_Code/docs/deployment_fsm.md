# Region selection and recovery

The ROS controller, region selector, and inference node coordinate terrain policies and recovery:

```text
/map -> /base TF -> region_detection -> /rl_model (requested policy)
                -> spline_tracking -> /cmd_vel
Joystick -> /doggy_cmd -> RLController -> /rl_input_vector
NetController -> /rl_output -> joint targets
```

In manual RL mode, the controller selects the policy and the joystick supplies velocity commands. In AUTO, region selection and tracking supply these requests. The inference node gives recovery priority and publishes state on `/net_controller_node/controller_state`.

| Mode or condition | Action |
| --- | --- |
| Start | Stand up and enter manual RL |
| RB+X / RB+A | Enter AUTO / return to manual RL |
| Absolute roll > 60° or absolute pitch > 90° | Select recovery policy |
| Both angles remain within their limits for 1.0 s | Resume the latest valid locomotion request |
| LB+Start | Enter passive damping |
| AUTO TF unavailable or older than 0.5 s | Stop velocity and region policy requests until valid TF returns |

Recovery thresholds and hold time are configured in `deployment/src/legged_control/legged_controllers/NetController/config/recovery.yaml`.

## Regions and models

The region selector chooses the deepest containing polygon or, outside all polygons, the nearest polygon. Ties use the first matching row. Region vertices and route points must use the localization map frame; configure frame names and TF timeout in `deployment/src/spline_tracking/launch/spline_tracking.launch`.

Model settings use zero-based indices, converted to one-based policy requests. Controller slots 1 and 3 use `A.pt`, slot 2 uses `recovery.pt`, and slots 3–8 use `A.pt`–`F.pt`. Model paths are configured in `deployment/src/legged_control/legged_controllers/NetController/config/config.info`.

The [deployment guide](../deployment/README.md) describes the `simulation_course` automatic Gazebo entry point and its ground-truth transform. For physical deployment, supply the transform from the configured localization system and align region and route coordinates with its map frame.
