# add_like_test(<probe> <source> <build folder>): a probe with the compiler flags and the libraries of the package's test
# program that like_test.txt beside the probe's CMakeLists.txt names, for packages that install no libraries.
set(LIKE_TEST_DIR ${CMAKE_CURRENT_LIST_DIR})

function(add_like_test PROBE SOURCE BUILD)
  file(STRINGS ${CMAKE_CURRENT_SOURCE_DIR}/like_test.txt LIKE_TEST)
  set(LISTS ${CMAKE_CURRENT_BINARY_DIR}/like_test.cmake)
  execute_process(
    COMMAND python3 ${LIKE_TEST_DIR}/like_test.py ${BUILD} ${LIKE_TEST}
    OUTPUT_FILE ${LISTS} COMMAND_ERROR_IS_FATAL ANY)
  include(${LISTS})
  add_executable(${PROBE} ${SOURCE})
  target_compile_features(${PROBE} PRIVATE cxx_std_17)
  target_compile_options(${PROBE} PRIVATE ${LIKE_TEST_FLAGS})
  target_include_directories(${PROBE} PRIVATE ${RTSAFE_SCORER}/include)
  target_link_libraries(${PROBE} rtplus malloc_guard::malloc_guard ${LIKE_TEST_LINK} ${CMAKE_DL_LIBS})
  install(TARGETS ${PROBE} DESTINATION lib/${PROJECT_NAME})
endfunction()
