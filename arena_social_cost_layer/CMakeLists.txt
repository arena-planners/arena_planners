cmake_minimum_required(VERSION 3.8)
project(arena_social_cost_layer)

if(NOT CMAKE_CXX_STANDARD)
  set(CMAKE_CXX_STANDARD 17)
endif()
if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(nav2_costmap_2d REQUIRED)
find_package(pluginlib REQUIRED)
find_package(arena_people_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(ament_index_cpp REQUIRED)
find_package(yaml_cpp_vendor REQUIRED)
find_package(yaml-cpp REQUIRED)

add_library(arena_social_cost_layer SHARED
  src/social_cost_layer.cpp
  src/agent_class.cpp
)
target_include_directories(arena_social_cost_layer PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>
)
target_link_libraries(arena_social_cost_layer
  rclcpp::rclcpp
  nav2_costmap_2d::nav2_costmap_2d_core
  nav2_costmap_2d::layers
  pluginlib::pluginlib
  ${arena_people_msgs_TARGETS}
  ${geometry_msgs_TARGETS}
  ament_index_cpp::ament_index_cpp
  yaml-cpp
)

pluginlib_export_plugin_description_file(nav2_costmap_2d arena_social_cost_layer.xml)

install(TARGETS arena_social_cost_layer
  ARCHIVE DESTINATION lib
  LIBRARY DESTINATION lib
  RUNTIME DESTINATION bin
)
install(DIRECTORY include/
  DESTINATION include
)

if(BUILD_TESTING)
  find_package(ament_lint_auto REQUIRED)
  ament_lint_auto_find_test_dependencies()

  find_package(ament_cmake_gtest REQUIRED)
  ament_add_gtest(test_cost_math test/test_cost_math.cpp)
  target_include_directories(test_cost_math PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  )

  ament_add_gtest(test_agent_class test/test_agent_class.cpp src/agent_class.cpp)
  target_include_directories(test_agent_class PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  )
  target_link_libraries(test_agent_class ament_index_cpp::ament_index_cpp yaml-cpp)
endif()

ament_export_include_directories(include)
ament_export_libraries(arena_social_cost_layer)
ament_export_dependencies(
  rclcpp nav2_costmap_2d pluginlib arena_people_msgs geometry_msgs ament_index_cpp yaml_cpp_vendor)

ament_package()
