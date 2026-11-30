#!/usr/bin/env python3
"""Check region selection and recovery coordination without ROS nodes or models.

Requires NumPy, pandas, SciPy, and a C++14 compiler. ROS interfaces are mocked;
these checks exercise source logic, not Gazebo or robot dynamics.
"""
import argparse
import ast
import contextlib
import importlib.util
import io
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import types
import numpy as np

sys.dont_write_bytecode = True


def check_navigation(repository):
    root = repository / 'deployment/src/spline_tracking'
    sys.path.insert(0, str(root / 'script'))
    class Stamp:
        def __init__(self, seconds=0): self.seconds = seconds
        def __sub__(self, other): return Stamp(self.seconds - other.seconds)
        def to_sec(self): return self.seconds
        @staticmethod
        def now(): return Stamp(10)
    class Pub:
        def __init__(self, *args, **kwargs): self.messages = []
        def publish(self, message): self.messages.append(message)
    class Dummy:
        def __init__(self, **kwargs): self.__dict__.update(kwargs)
    class Twist:
        def __init__(self): self.linear = Dummy(x=0.,y=0.,z=0.); self.angular = Dummy(x=0.,y=0.,z=0.)
    class Int32:
        def __init__(self): self.data=0
    class Bool:
        def __init__(self, data=False): self.data=bool(data)
    class String:
        def __init__(self, data=''): self.data=data
    class DoggyMove:
        CTRL_MODE_AUTO = 3
        def __init__(self): self.ctrl_mode=0
    class Listener:
        def __init__(self): self.stamp=9.9; self.fail=False; self.translation=[0.,0.,0.]
        def getLatestCommonTime(self, a,b):
            if self.fail: raise RuntimeError('TF unavailable')
            return Stamp(self.stamp)
        def lookupTransform(self,a,b,c): return self.translation,[0.,0.,0.,1.]
    pid_config = dict(max_vel_x=.7,max_vel_y=.3,cmd_kp_x=1.,cmd_ki_x=.1,cmd_imax_x=.4,cmd_kd_x=.05,cmd_kp_y=.75,cmd_ki_y=.05,cmd_imax_y=.15,cmd_kd_y=.05,cmd_kp_yaw=.5,cmd_ki_yaw=.02,cmd_imax_yaw=1.,cmd_kd_yaw=.005)
    private_params = {}
    rospy = types.ModuleType('rospy')
    rospy.Time=Stamp; rospy.Publisher=Pub; rospy.Subscriber=lambda *a,**k: None
    rospy.get_param=lambda key,default=None: pid_config if key=='/pid_controller' else private_params.get(key,default)
    rospy.has_param=lambda key: key=='/pid_controller'
    rospy.loginfo=rospy.logerr=rospy.logwarn=rospy.logwarn_throttle=lambda *a,**k: None
    sys.modules['rospy']=rospy
    rospkg=types.ModuleType('rospkg'); rospkg.RosPack=lambda: Dummy(get_path=lambda name: str(root)); rospkg.ResourceNotFound=RuntimeError; sys.modules['rospkg']=rospkg
    tf=types.ModuleType('tf'); tf.TransformListener=Listener; tf.transformations=Dummy(euler_from_quaternion=lambda q:(0.,0.,0.)); sys.modules['tf']=tf
    for package, classes in {'geometry_msgs':dict(Point=Dummy,Twist=Twist),'visualization_msgs':dict(Marker=Dummy),'nav_msgs':dict(Odometry=Dummy),'std_msgs':dict(Bool=Bool,Int32=Int32,String=String),'doggy_msgs':dict(DoggyMove=DoggyMove)}.items():
        sys.modules[package]=types.ModuleType(package)
        msg=types.ModuleType(package+'.msg'); msg.__dict__.update(classes); sys.modules[package+'.msg']=msg

    def load(name):
        spec=importlib.util.spec_from_file_location(name,root/'script'/(name+'.py'))
        module=importlib.util.module_from_spec(spec); spec.loader.exec_module(module); return module
    region=load('region_detection'); spline=load('spline_tracking')
    checks=[]
    polygon=np.array([[0.,0.],[2.,0.],[2.,2.],[0.,2.]])
    assert np.isclose(region.point_in_polygon_signed(np.array([1.,1.]),polygon),-1.)
    assert np.isclose(region.point_in_polygon_signed(np.array([3.,1.]),polygon),1.)
    checks.append('Signed polygon distance preserves interior/exterior rule')
    rd=region.RegionDetection('QRC1'); rd.publish_polygons=lambda *a,**k:None; rd.doggy_move.ctrl_mode=3
    assert len(rd.region_points)==6 and rd.model_settings[:,0].tolist()==[2,3,4,5,6,7]
    rd.spin_once(); assert rd.pos is not None and len(rd.rl_mode_pub.messages)==1
    rd.tflistener.stamp=9.; rd.spin_once(); assert rd.pos is None and len(rd.rl_mode_pub.messages)==1
    rd.tflistener.fail=True; rd.spin_once(); assert rd.pos is None and len(rd.rl_mode_pub.messages)==1
    checks.append('Region node loads six examples and suspends policy requests on stale/missing TF')
    # Explicit signed-distance comparison: outside all -> nearest, overlap -> deepest.
    rd.region_points=[polygon,np.array([[10.,0.],[12.,0.],[12.,2.],[10.,2.]])]
    rd.model_settings=np.array([[2,0],[4,1]])
    rd.pos=np.array([8.,1.]); rd.region_detect(); rd.update_rl_mode(); assert rd.min_index==1 and rd.rl_mode_pub.messages[-1].data==5 and rd.track_dir_pub.messages[-1].data==0
    rd.region_points=[polygon,np.array([[0.,0.],[4.,0.],[4.,4.],[0.,4.]])]
    rd.pos=np.array([1.8,1.8]); rd.region_detect(); rd.update_rl_mode(); assert rd.min_index==1 and rd.track_dir_pub.messages[-1].data==1
    checks.append('Nearest region outside and deepest signed interior selection retained')
    st=spline.SplineTracking('QRC1_4',.4,2.,2.,2.,10.,2.,tracking_type=2)
    assert st.pos is None
    st.publish_track=lambda *a,**k: None
    st.doggy_move.ctrl_mode=3; st.cmd[:]=1.; st.set_vel[:]=1.; st.pid_vel_x.integral=10.; st.tflistener.stamp=9.
    st.spin_once(); assert st.pos is None and np.allclose(st.cmd,0) and st.pid_vel_x.integral==0 and len(st.cmd_pub.messages)==1
    msg=st.cmd_pub.messages[-1]; assert msg.linear.x==msg.linear.y==msg.angular.z==0
    st.doggy_move.ctrl_mode=0; st.spin_once(); assert len(st.cmd_pub.messages)==1
    st.tflistener.stamp=9.9; st.update_tf(); assert st.pos is not None and np.isfinite(st.v_body).all()
    st.tflistener.fail=True; st.update_tf(); assert st.pos is None and st.pos_last is None and np.allclose(st.v_body,0)
    checks.append('Tracker initializes without pose, stops and clears PID on stale TF, and does not overwrite manual velocity')
    st.track=np.array([[0.,0.],[1.,0.]])
    st.pos=np.array([1.,0.,0.]); original=st.track.copy(); prior=st.backward_repeating; st.update_repeat()
    assert np.array_equal(st.track,original[::-1]) and st.backward_repeating != prior
    checks.append('Endpoint distance fix triggers existing reversal behavior')
    # A one-shot route completes on measured distance, not a nearest-index jump.
    st.stop_at_end=True; st.stuck_recovery_enabled=False
    st.route_complete=False; st.route_complete_pub.messages.clear()
    st.track=np.column_stack((np.linspace(0.,1.,51),np.zeros(51)))
    original=st.track.copy(); prior=st.backward_repeating
    st.doggy_move.ctrl_mode=3
    st.tflistener.fail=False; st.tflistener.stamp=9.9
    st.tflistener.translation=[.8,0.,0.]; st.pos_last=None
    st.get_refpoint=lambda *args: len(st.track)-1
    def unexpected_stuck_detection():
        raise AssertionError('Disabled fixed-velocity escape was evaluated')
    st.stuck_detect=unexpected_stuck_detection
    st.stuck_value=-10.; st.stuck_count=0
    st.spin_once()
    assert not st.route_complete and st.stuck_count==0
    assert not any(message.data for message in st.route_complete_pub.messages)
    checks.append('Disabling the optional fixed-velocity escape bypasses stuck detection')
    st.cmd[:]=1.; st.set_vel[:]=1.
    for pid in (st.pid_vel_x,st.pid_vel_y,st.pid_vel_yaw): pid.integral=10.
    st.tflistener.translation=[.95,0.,0.]
    st.spin_once()
    assert st.route_complete and np.array_equal(st.track,original) and st.backward_repeating==prior
    assert np.allclose(st.cmd,0) and np.allclose(st.set_vel,0)
    assert all(pid.integral==0 for pid in (st.pid_vel_x,st.pid_vel_y,st.pid_vel_yaw))
    assert st.stuck_count==0 and st.stuck_value==0
    message=st.cmd_pub.messages[-1]
    assert message.linear.x==message.linear.y==message.angular.z==0
    st.tflistener.translation=[.5,0.,0.]
    st.spin_once()
    assert st.route_complete and np.array_equal(st.track,original)
    message=st.cmd_pub.messages[-1]
    assert message.linear.x==message.linear.y==message.angular.z==0
    assert [message.data for message in st.route_complete_pub.messages]==[True]
    checks.append('One-shot tracking stops at the measured endpoint, clears PID, stays stopped and emits completion once')
    # Exercise real compute_cmd with a stationary robot to stress its final cap.
    line=np.column_stack((np.linspace(0.,2.,101),np.full(101,-1.3)))
    legacy=spline.SplineTracking('QRC1_4',.4,2.,2.,2.,10.,2.,tracking_type=2)
    legacy.track=line.copy(); legacy.pos=np.array([0.,-1.3,0.])
    legacy.controller_state_callback(String('LOCOMOTION:5'))
    for _ in range(100): legacy.compute_cmd()
    assert not legacy.c_end_slow_enabled and np.isclose(legacy.set_vel[0],.7)
    assert np.isclose(legacy.cmd[0],1.4)
    checks.append('Absent speed-profile settings retain the original reference and twice-reference final cap')
    private_params.update({'~longitudinal_command_limit':1., '~c_end_slow':
        dict(enabled=True,map_y_max=-1.3,reference_speed=.4,command_limit=.8)})
    previous_x=pid_config['max_vel_x']; pid_config['max_vel_x']=1.
    fast=spline.SplineTracking('QRC1_4',1.,.6,2.,2.,10.,2.,tracking_type=2)
    pid_config['max_vel_x']=previous_x; private_params.clear()
    fast.track=line.copy(); fast.pos=np.array([0.,-1.3,0.])
    resets=[0,0,0]
    for index,pid in enumerate((fast.pid_vel_x,fast.pid_vel_y,fast.pid_vel_yaw)):
        reset=pid.reset
        def count_reset(index=index,reset=reset):
            resets[index]+=1
            reset()
        pid.reset=count_reset
    for state in ('LOCOMOTION:4','LOCOMOTION:6','RECOVERY'):
        fast.controller_state_callback(String(state)); fast.compute_cmd()
        assert np.isclose(fast.set_vel[0],1.) and resets==[0,0,0]
    fast.controller_state_callback(String('LOCOMOTION:5'))
    fast.pos[1]=-1.3+1e-6; fast.compute_cmd()
    assert fast.set_vel[0]>.99 and resets==[0,0,0]
    fast.pid_vel_y.integral=1.; fast.pid_vel_yaw.integral=1.
    fast.pos[1]=-1.3; fast.compute_cmd()
    assert np.isclose(fast.set_vel[0],.4) and resets==[1,0,0]
    assert fast.pid_vel_y.integral==fast.pid_vel_yaw.integral==1.
    checks.append('C slowdown requires active C and includes the exact map boundary; B, D and recovery retain base speed')
    for _ in range(100):
        fast.compute_cmd()
        assert abs(fast.cmd[0])<=.8+1e-12
    assert np.isclose(fast.cmd[0],.8) and resets==[1,0,0]
    fast.controller_state_callback(String('LOCOMOTION:6')); fast.compute_cmd()
    assert np.isclose(fast.set_vel[0],1.) and resets==[2,0,0]
    for _ in range(100):
        fast.compute_cmd()
        assert abs(fast.cmd[0])<=1.+1e-12
    assert np.isclose(fast.cmd[0],1.) and resets==[2,0,0]
    checks.append('Entering and leaving C speed mode resets only longitudinal PID once per change')
    checks.append('Real tracker computation enforces the C command cap and restores the base cap outside C')
    for s in (root/'script').glob('*.py'): ast.parse(s.read_text())
    return checks

CPP_CHECK = r'''
#include "RecoveryState.h"
#include <cassert>
#include <stdexcept>
int main() {
    RecoveryState state(1.0);
    state.requestModel(2);
    assert(state.update(false, true, 10.0) == 2);
    assert(state.update(true, true, 10.1) == -2);
    state.requestModel(7);
    assert(state.update(false, true, 10.2) == -2);
    assert(state.update(false, true, 11.0) == -2);
    assert(state.update(true, true, 11.1) == -2);
    assert(state.update(false, true, 11.2) == -2);
    assert(state.update(false, true, 12.0) == -2);
    assert(state.update(false, true, 12.3) == 7);
    assert(!state.recovering());
    assert(state.update(true, true, 13.0) == -2);
    assert(state.update(true, false, 13.1) == 7);
    assert(!state.recovering());
    assert(state.update(false, true, 13.2) == 7);
    assert(state.update(true, true, 20.0) == -2);
    assert(state.update(false, true, 20.1) == -2);
    assert(state.update(false, true, 1.0) == -2);
    assert(state.update(false, true, 2.1) == 7);
    bool invalid = false;
    try { RecoveryState bad(-0.1); } catch (const std::invalid_argument&) { invalid = true; }
    assert(invalid);
}
'''


def check_recovery(repository):
    compiler = shutil.which('g++') or shutil.which('c++')
    if not compiler:
        raise RuntimeError('A C++14 compiler is required for the recovery check.')
    include = repository / 'deployment/src/legged_control/legged_controllers/NetController/include'
    with tempfile.TemporaryDirectory(prefix='qrc-recovery-check-') as directory:
        temporary = Path(directory)
        source, program = temporary / 'check.cpp', temporary / 'check'
        source.write_text(CPP_CHECK, encoding='utf-8')
        subprocess.run([compiler, '-std=c++14', '-Wall', '-Wextra', '-pedantic',
                        '-I', str(include), str(source), '-o', str(program)],
                       check=True, capture_output=True, text=True)
        subprocess.run([str(program)], check=True, capture_output=True, text=True)
    return [
        'Recovery has priority without waiting for a velocity callback',
        'Latest policy request is retained until continuous upright hold completes',
        'A repeated fall resets the upright hold timer',
        'Passive mode cancels recovery without enabling actuation',
        'Backward simulation time restarts the upright hold',
        'Negative hold duration is rejected',
    ]


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report', type=Path)
    arguments = parser.parse_args()
    repository = Path(__file__).resolve().parent.parent
    with contextlib.redirect_stdout(io.StringIO()):
        navigation = check_navigation(repository)
    result = {'passed': True, 'navigation_checks': navigation,
              'recovery_checks': check_recovery(repository),
              'scope': 'Mocked ROS interfaces and compiled recovery helper only; no models, robot, ROS master or Gazebo executed.'}
    text = json.dumps(result, indent=2) + '\n'
    if arguments.report:
        arguments.report.write_text(text, encoding='utf-8')
    print(text, end='')
