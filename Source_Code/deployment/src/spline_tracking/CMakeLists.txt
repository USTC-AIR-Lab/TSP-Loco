cmake_minimum_required(VERSION 3.0.2)
project(spline_tracking)

find_package(catkin REQUIRED COMPONENTS
  doggy_msgs geometry_msgs nav_msgs rospy std_msgs tf visualization_msgs
)

catkin_package(CATKIN_DEPENDS
  doggy_msgs geometry_msgs nav_msgs rospy std_msgs tf visualization_msgs
)

catkin_install_python(PROGRAMS
  script/region_detection.py
  script/spline_tracking.py
  script/start_simulation_course.py
  DESTINATION ${CATKIN_PACKAGE_BIN_DESTINATION}
)

# Importable helper, not an executable Catkin relay script.
configure_file(script/pid_controller.py
  ${CATKIN_DEVEL_PREFIX}/${CATKIN_PACKAGE_BIN_DESTINATION}/pid_controller.py COPYONLY)
install(FILES script/pid_controller.py DESTINATION ${CATKIN_PACKAGE_BIN_DESTINATION})

install(DIRECTORY cfg launch region way_points
  DESTINATION ${CATKIN_PACKAGE_SHARE_DESTINATION}
)
install(FILES README.md DESTINATION ${CATKIN_PACKAGE_SHARE_DESTINATION})
