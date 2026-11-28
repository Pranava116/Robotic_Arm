cmake_minimum_required(VERSION 3.10)
project(robotic_arm_description)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

# Find required build tools
find_package(ament_cmake REQUIRED)

# Install URDF, launch, RViz configurations, and mesh files
install(
  DIRECTORY
    urdf
    launch
    rviz
    meshes
  DESTINATION share/${PROJECT_NAME}
)

ament_package()
