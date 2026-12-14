cmake_minimum_required(VERSION 3.16)
project(vi_costmap_msgs)

find_package(ament_cmake REQUIRED)
find_package(nav_msgs REQUIRED)
find_package(std_msgs REQUIRED)
find_package(rosidl_default_generators REQUIRED)
find_package(rosidl_generator_rs REQUIRED)

rosidl_generate_interfaces(${PROJECT_NAME}
  "msg/Costmap.msg"
  DEPENDENCIES nav_msgs std_msgs)
# colcon-ros-cargo discovers generated Rust crates through this legacy index.
ament_index_register_resource("rust_packages")
ament_export_dependencies(rosidl_default_runtime)
ament_package()
