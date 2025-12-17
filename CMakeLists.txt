cmake_minimum_required(VERSION 3.8)
project(rzv_yolov8)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

# find dependencies
find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(geometry_msgs)
find_package(rzv_model REQUIRED)

# create target
add_library(${PROJECT_NAME} SHARED
  src/yolov8_base.cpp
  src/yolov8_utils.cpp
  src/yolov8_obb_model.cpp
  src/yolov8_obb_chess_lying_model.cpp
)

# include directories
target_include_directories(${PROJECT_NAME} PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>
)
target_include_directories(${PROJECT_NAME} SYSTEM PRIVATE
  $<BUILD_INTERFACE:/usr/include/renesas/opencv4>
)

# ROS2 dependencies
ament_target_dependencies(${PROJECT_NAME}
  rclcpp
  ament_index_cpp
  geometry_msgs
  rzv_model
)

# Non-ROS2 dependencies
if(NOT DEFINED RENESAS_LIB_PATH) # Allow overriding via cross compilation
  set(RENESAS_LIB_PATH "/usr/lib/aarch64-linux-gnu/renesas")
endif()

target_link_libraries(${PROJECT_NAME}
  ${RENESAS_LIB_PATH}/libopencv_core.so
  ${RENESAS_LIB_PATH}/libopencv_imgproc.so
  ${RENESAS_LIB_PATH}/libopencv_dnn.so
  pthread
)

install(
  TARGETS ${PROJECT_NAME} EXPORT ${PROJECT_NAME}
  LIBRARY DESTINATION lib
  ARCHIVE DESTINATION lib
  RUNTIME DESTINATION bin
)

install(
  DIRECTORY include/
  DESTINATION include/
)

install(
  DIRECTORY config/
  DESTINATION share/${PROJECT_NAME}/config/
)

ament_export_include_directories(include)
ament_export_libraries(${PROJECT_NAME})
ament_export_targets(${PROJECT_NAME})

if(BUILD_TESTING)
  find_package(ament_lint_auto REQUIRED)
  # the following line skips the linter which checks for copyrights
  # comment the line when a copyright and license is added to all source files
  set(ament_cmake_copyright_FOUND TRUE)
  # the following line skips cpplint (only works in a git repo)
  # comment the line when this package is in a git repo and when
  # a copyright and license is added to all source files
  set(ament_cmake_cpplint_FOUND TRUE)
  ament_lint_auto_find_test_dependencies()
endif()

ament_package()
