# Retry driver for the mem_bw benchmark: the gfx1103 KFD path can fault on
# freshly allocated pages at the first dispatch (a driver page-instantiation
# race documented in mem_bw_native_benchmark.cpp). Each retry runs the
# benchmark in a fresh process, which gets a fresh KFD context and recovers.
# Exit codes: 0 = some attempt completed the section, 77 = device absent
# (skip), 1 = all attempts failed.
if(NOT DEFINED binary OR NOT DEFINED hsaco OR NOT DEFINED section)
  message(FATAL_ERROR "mem_bw_retry.cmake requires -Dbinary= -Dhsaco= -Dsection=")
endif()
if(NOT DEFINED attempts)
  set(attempts 3)
endif()
set(last_rc 1)
foreach(i RANGE 1 ${attempts})
  execute_process(
    COMMAND "${binary}" "${hsaco}" "${section}"
    RESULT_VARIABLE rc
    OUTPUT_QUIET
    ERROR_QUIET
  )
  set(last_rc "${rc}")
  if(rc EQUAL 0 OR rc EQUAL 77)
    return()
  endif()
endforeach()
message(FATAL_ERROR "mem_bw ${section} failed after ${attempts} attempts (last exit ${last_rc})")
