# metal/iphone: our own streaming engine (C++17, NEON, Metal) for Qwen3.5/3.6 on the iPhone, plus the model
# converter, a command-line runner and the tests. Built from the repository root (see ../../CMakeLists.txt);
# the binaries land in the build folder's top level (build/glmconvert, build/glmcli, build/test_*).
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR})

if(CMAKE_SYSTEM_PROCESSOR MATCHES "arm64|aarch64")
  add_compile_options(-march=armv8.2-a+dotprod+fp16)
endif()

add_library(glmengine STATIC
  engine/kernels.cpp
  engine/model_file.cpp
  engine/tokenizer.cpp
  engine/glm_engine.cpp
  engine/qwen35.cpp
  engine/convert.cpp
  engine/gpu_stub.cpp)
if(APPLE)
  # Metal backend for batched matmuls (engine/gpu.mm, ARC)
  enable_language(OBJCXX)
  target_sources(glmengine PRIVATE engine/gpu.mm)
  set_source_files_properties(engine/gpu.mm PROPERTIES COMPILE_FLAGS "-fobjc-arc")
  target_link_libraries(glmengine PUBLIC "-framework Metal" "-framework MetalPerformanceShaders" "-framework Foundation")
endif()
target_include_directories(glmengine PUBLIC engine)
find_package(Threads REQUIRED)
target_link_libraries(glmengine PUBLIC Threads::Threads)

add_executable(glmconvert tools/glmconvert.cpp)
find_package(CURL REQUIRED)
target_link_libraries(glmconvert glmengine CURL::libcurl)

add_executable(glmcli tools/glmcli.cpp)
target_link_libraries(glmcli glmengine)

# research: forward-only model edits (tools/weightedit/README.md)
add_executable(glmedit tools/glmedit.cpp)
target_link_libraries(glmedit glmengine)

add_executable(test_tokenizer tests/test_tokenizer.cpp)
target_link_libraries(test_tokenizer glmengine)

add_executable(test_kernels tests/test_kernels.cpp)
target_link_libraries(test_kernels glmengine)
add_executable(test_binmat tests/test_binmat.cpp)
target_link_libraries(test_binmat glmengine)

add_executable(test_spec tests/test_spec.cpp)
target_link_libraries(test_spec glmengine)
add_executable(test_state tests/test_state.cpp)
target_link_libraries(test_state glmengine)
add_executable(test_context tests/test_context.cpp)
target_link_libraries(test_context glmengine)
add_executable(test_gpu tests/test_gpu.cpp)
target_link_libraries(test_gpu glmengine)
