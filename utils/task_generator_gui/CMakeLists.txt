cmake_minimum_required(VERSION 3.8)
project(task_generator_gui)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

# find dependencies
find_package(ament_cmake REQUIRED)
find_package(ament_cmake_ros REQUIRED)
find_package(rclcpp REQUIRED)
find_package(std_msgs REQUIRED)
find_package(pluginlib REQUIRED)
find_package(rviz_common REQUIRED)
if(TARGET Qt6::Core)
  set(QT_VERSION_MAJOR 6)
else()
  set(QT_VERSION_MAJOR 5)
endif()
find_package(Qt${QT_VERSION_MAJOR} REQUIRED COMPONENTS Core Widgets)
find_package(rviz_default_plugins REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(arena_runtime_msgs REQUIRED)
find_package(world_generator_msgs REQUIRED)
find_package(std_srvs REQUIRED)
find_package(rcl_interfaces REQUIRED)
find_package(diagnostic_msgs REQUIRED)

set(CMAKE_AUTOMOC ON)
cmake_language(CALL qt${QT_VERSION_MAJOR}_wrap_cpp MOC_FILES
  include/task_generator_gui/task_generator_panel.hpp
  include/task_generator_gui/spawn_pedestrian_tool.hpp
  include/task_generator_gui/world_generator_panel.hpp
  include/task_generator_gui/fleet_panel.hpp
  include/task_generator_gui/utils/sketch_edit.hpp
  include/task_generator_gui/utils/sketch_canvas.hpp
  include/Qt-MultiSelectComboBox/MultiSelectComboBox.h
  )

  add_library(task_generator_panel
  src/task_generator_panel.cpp
  src/task_generator_panel_getset_params.cpp
  src/fleet_panel.cpp
  src/task_generator_panel_dynamic_params.cpp
  src/utils/dynamic_param_tree.cpp
  src/utils/sketch_edit.cpp
  src/utils/sketch_canvas.cpp
  src/spawn_pedestrian_tool.cpp
  src/world_generator_panel.cpp
  src/Qt-MultiSelectComboBox/MultiSelectComboBox.cpp
  ${MOC_FILES})
target_include_directories(task_generator_panel PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>
)
target_link_libraries(task_generator_panel
  rclcpp::rclcpp
  pluginlib::pluginlib
  rviz_common::rviz_common
  rviz_default_plugins::rviz_default_plugins
  ${std_msgs_TARGETS}
  ${geometry_msgs_TARGETS}
  ${arena_runtime_msgs_TARGETS}
  ${world_generator_msgs_TARGETS}
  ${std_srvs_TARGETS}
  ${rcl_interfaces_TARGETS}
  ${diagnostic_msgs_TARGETS}
  Qt${QT_VERSION_MAJOR}::Widgets
)

install(TARGETS task_generator_panel
        EXPORT export_task_generator_gui
        ARCHIVE DESTINATION lib
        LIBRARY DESTINATION lib
        RUNTIME DESTINATION bin
)
install(DIRECTORY include/
        DESTINATION include
)
install(FILES rviz_common_plugins.xml
        DESTINATION share/${PROJECT_NAME}
)
ament_export_include_directories(include)
ament_export_targets(export_task_generator_gui)
pluginlib_export_plugin_description_file(rviz_common rviz_common_plugins.xml)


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
