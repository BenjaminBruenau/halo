# The hazard hooks of R+ (librtplus), built as build_hazard_hooks.sh builds them, for the census probe packages of the
# real-code mining images. A probe links rtplus first, so its wrappers of locks, waits, sleeps, I/O and free come
# before libc's for every library the probe loads. Needs RTSAFE_SCORER (this scorer folder).
add_library(rtplus SHARED ${RTSAFE_SCORER}/rtplus/hazard_hooks.c)
target_include_directories(rtplus PRIVATE ${RTSAFE_SCORER}/include)
target_compile_options(rtplus PRIVATE -std=gnu11 -U_FORTIFY_SOURCE -Wall -Wextra -Werror)
target_link_libraries(rtplus ${CMAKE_DL_LIBS})
install(TARGETS rtplus DESTINATION lib)
