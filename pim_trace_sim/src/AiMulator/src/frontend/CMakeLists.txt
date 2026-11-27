add_library(ramulator-frontend OBJECT)

target_sources(
  ramulator-frontend PRIVATE
  frontend.h

  # impl/memory_trace/loadstore_trace.cpp
  # impl/memory_trace/readwrite_trace.cpp

  # impl/processor/simpleO3/simpleO3.cpp
  # impl/processor/simpleO3/core.h      impl/processor/simpleO3/core.cpp
  # impl/processor/simpleO3/llc.h       impl/processor/simpleO3/llc.cpp
  # impl/processor/simpleO3/trace.h     impl/processor/simpleO3/trace.cpp

  # impl/processor/bhO3/bhO3.h      impl/processor/bhO3/bhO3.cpp
  # impl/processor/bhO3/bhcore.h    impl/processor/bhO3/bhcore.cpp
  # impl/processor/bhO3/bhllc.h     impl/processor/bhO3/bhllc.cpp

  # impl/external_wrapper/gem5_frontend.cpp

  impl/external_wrapper/AiM_wrapper.cpp

  # The packet trace frontend.  It was in the tree but not in the
  # build, so the implementation was never registered and a configuration asking for
  # it failed at startup.  It is the path that lets the device model run on a request
  # stream without the core model, which is what the trace-driven measurement needs.
  impl/memory_trace/AiM_trace.cpp
)

target_link_libraries(
  ramulator
  PRIVATE
  ramulator-frontend
)