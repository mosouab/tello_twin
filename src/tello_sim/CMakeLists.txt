cmake_minimum_required(VERSION 3.8)
project(tello_sim)

find_package(ament_cmake REQUIRED)

install(
  DIRECTORY models worlds config
  DESTINATION share/${PROJECT_NAME}
)

if(BUILD_TESTING)
  find_package(ament_cmake_pytest REQUIRED)
  ament_add_pytest_test(test_tello_sim_assets test/test_tello_sim_assets.py)
endif()

ament_package()
