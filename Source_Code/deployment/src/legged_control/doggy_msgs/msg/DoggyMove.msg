float32 vel_x
float32 vel_y
float32 yaw_rate
float32 body_height
float32 body_yaw
float32 body_roll
float32 body_pitch
float32 reverve_val1
float32 reverve_val2

int8 gait_code
int8 ctrl_mode
int8 cmd_code

int8 GAIT_EMERGENCY = -1
int8 GAIT_STANCE = 0
int8 GAIT_TYPE1 = 1
int8 GAIT_TYPE2 = 2
int8 GAIT_TYPE3 = 3
int8 GAIT_TYPE4 = 4
int8 GAIT_TYPE5 = 5
int8 GAIT_TYPE6 = 6
int8 GAIT_TYPE7 = 7
int8 GAIT_TYPE8 = 8

int8 CMD_EMPTY = 0
int8 CMD_STAND_UP = 1
int8 CMD_LAY_DOWN = 2

int8 CMD_GAIT_SWITCH_1 = 3
int8 CMD_GAIT_SWITCH_2 = 4
int8 CMD_GAIT_SWITCH_3 = 5
int8 CMD_GAIT_SWITCH_4 = 6

int8 CTRL_MODE_PASSIVE = 0
int8 CTRL_MODE_RL = 1
int8 CTRL_MODE_WBCRL = 2
int8 CTRL_MODE_AUTO = 3
