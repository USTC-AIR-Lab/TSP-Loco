class PIDController:
    """
    一个带有积分饱和限制 (i_max) 的 PID 控制器类。
    """
    def __init__(self, Kp, Ki, Kd, setpoint, i_max=None, output_limit=None, dT=0.02):
        """
        初始化 PID 控制器参数和状态。

        Args:
            Kp (float): 比例增益 (Proportional Gain)。
            Ki (float): 积分增益 (Integral Gain)。
            Kd (float): 微分增益 (Derivative Gain)。
            setpoint (float): 目标设定值 (Target Setpoint)。
            i_max (float, optional): 积分项的最大绝对值限制（积分饱和）。
                                     如果为 None，则不限制。默认 None。
            output_limit (tuple or None, optional): 输出的最小和最大限制，
                                                     如 (min_val, max_val)。
                                                     如果为 None，则不限制。默认 None。
        """
        self.Kp = Kp
        self.Ki = Ki
        self.Kd = Kd
        self.setpoint = setpoint
        
        # 积分饱和限制
        self.i_max = abs(i_max) if i_max is not None and i_max > 0 else None
        
        # 输出限制 (Optional)
        self.output_limit = output_limit
        if output_limit is not None and len(output_limit) == 2:
            self.output_min = min(output_limit)
            self.output_max = max(output_limit)
        else:
            self.output_min = None
            self.output_max = None
        
        # 状态变量初始化
        self.integral = 0.0      # 误差积分项
        self.last_error = 0.0    # 上一次的误差
        self.last_time = None    # 上一次调用 update() 的时间
        
        # 输出的各个部分（可选，用于查看和调试）
        self.P_term = 0.0
        self.I_term = 0.0
        self.D_term = 0.0
        self.output = 0.0
        self.dT = dT

    def update(self, current_value, current_time=None):
        """
        根据当前值计算控制器的输出。

        Args:
            current_value (float): 当前的测量值 (Process Variable)。
            current_time (float, optional): 当前时间（用于计算 dT）。
                                            如果为 None，则假设 dT=1.0。默认 None。

        Returns:
            float: 控制器的计算输出。
        """
        error = self.setpoint - current_value
        
        # --- 计算时间差 dT ---
        if self.dT <= 0:
            # 避免除以零或时间倒流，直接返回上一个输出
            print("警告: dT <= 0，使用上一次的输出。")
            return self.output
        
        # --- 比例项 (P term) ---
        self.P_term = self.Kp * error
        
        # --- 积分项 (I term) ---
        # 更新积分项
        self.integral += error * self.dT
        self.I_term = self.Ki * self.integral
        # 应用积分饱和限制 (i_max)
        if self.i_max is not None:
            if self.I_term > self.i_max:
                self.I_term = self.i_max
            elif self.I_term < -self.i_max:
                self.I_term = -self.i_max
                
        
        
        # --- 微分项 (D term) ---
        # 使用误差变化率 (dError/dT)
        if self.dT > 0:
            dError = error - self.last_error
            self.D_term = self.Kd * (dError / self.dT)
        else:
            self.D_term = 0.0 # 理论上 dT>0
            
        # --- 总输出 ---
        self.output = self.P_term + self.I_term + self.D_term
        
        # --- 输出限幅 (Optional Output Limiting) ---
        if self.output_min is not None and self.output_max is not None:
            if self.output > self.output_max:
                self.output = self.output_max
            elif self.output < self.output_min:
                self.output = self.output_min
                
        # --- 更新状态 ---
        self.last_error = error
        self.last_time = current_time
        
        return self.output

    def set_setpoint(self, new_setpoint):
        """
        设置新的目标设定值。
        """
        self.setpoint = new_setpoint

    def reset(self):
        """
        重置 PID 控制器的内部状态 (积分项和历史误差)。
        """
        self.integral = 0.0
        self.last_error = 0.0
        self.last_time = None
        self.P_term = 0.0
        self.I_term = 0.0
        self.D_term = 0.0
        self.output = 0.0