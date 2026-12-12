cmake_minimum_required(VERSION 3.16)
project(rtsafe_realcode_probes LANGUAGES C CXX)

# Census probes for the real-code mining image (competition/rtsafe/realcode/Dockerfile). include/rtswe_eval/probe.hpp
# is RT-SWE-Bench's (Apache-2.0, Andreas Loeffler), changed for R+. The guard header and librtplus come from the
# kernel scorer (RTSAFE_SCORER, mounted by census.sh and scripts/evaluate.sh), so both use one copy of R+.
set(RTSAFE_SCORER /rtsafe/scorer CACHE PATH "competition/rtsafe/scorer, for librtplus and the R+ guard header")

find_package(ament_cmake REQUIRED)
find_package(controller_interface REQUIRED)
find_package(controller_manager REQUIRED)
find_package(controller_manager_msgs REQUIRED)
find_package(control_toolbox REQUIRED)
find_package(filters REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(kinematics_interface REQUIRED)
find_package(rclcpp_lifecycle REQUIRED)
find_package(ros2_control_test_assets REQUIRED)
find_package(hardware_interface REQUIRED)
find_package(lifecycle_msgs REQUIRED)
find_package(malloc_guard REQUIRED)
find_package(pluginlib REQUIRED)
find_package(rclcpp REQUIRED)

include(${RTSAFE_SCORER}/rtplus/rtplus.cmake)

function(add_probe target)
  add_executable(${target} src/${target}.cpp)
  target_compile_features(${target} PRIVATE cxx_std_20)
  # The scorer's include folder holds rtswe_eval/guarded_cycle.hpp, which arms librtplus around each guarded cycle.
  target_include_directories(${target} PRIVATE ${RTSAFE_SCORER}/include include)
  target_link_libraries(${target}
    rtplus
    controller_interface::controller_interface
    hardware_interface::hardware_interface
    pluginlib::pluginlib
    rclcpp::rclcpp
    malloc_guard::malloc_guard
    ${lifecycle_msgs_TARGETS}
    ${CMAKE_DL_LIBS}
    ${ARGN}
  )
  install(TARGETS ${target} DESTINATION lib/${PROJECT_NAME})
endfunction()

add_probe(controller_probe)
add_probe(cm_probe controller_manager::controller_manager ${controller_manager_msgs_TARGETS})
add_probe(hw_probe)
add_probe(lib_probe control_toolbox::control_toolbox control_toolbox::low_pass_filter control_toolbox::rate_limiter
  control_toolbox::exponential_filter control_toolbox::gravity_compensation filters::filter_base
  ${geometry_msgs_TARGETS} kinematics_interface::kinematics_interface rclcpp_lifecycle::rclcpp_lifecycle
  ros2_control_test_assets::ros2_control_test_assets)

ament_package()
