cmake_minimum_required(VERSION 3.10)



add_definitions(-DRL_CONTROLLER_PATH=\"${CMAKE_CURRENT_SOURCE_DIR}/\")

find_package(catkin REQUIRED
        COMPONENTS
        roscpp
        std_msgs
        sensor_msgs
        geometry_msgs
        doggy_msgs
        tf2
        )

if(DEFINED ENV{TORCH_PREFIX})
  list(APPEND CMAKE_PREFIX_PATH "$ENV{TORCH_PREFIX}")
endif()
find_package(Torch REQUIRED)
    
find_package(Eigen3 REQUIRED)

include_directories(
  include
  ${catkin_INCLUDE_DIRS}
  ${EIGEN3_INCLUDE_DIRS}
)




add_library(NetController
  src/Net_controller.cpp
)



target_link_libraries(
  NetController
  ${TORCH_LIBRARIES}
  ${catkin_LIBRARIES}
)

target_include_directories(NetController PUBLIC 
  include
  ${catkin_INCLUDE_DIRS}
  ${EIGEN3_INCLUDE_DIRS})



add_executable(net_controller_node
src/net_controller_node.cpp
)

add_dependencies(net_controller_node ${catkin_EXPORTED_TARGETS})

target_link_libraries(net_controller_node
  NetController
  )
