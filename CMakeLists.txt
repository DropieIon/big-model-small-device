cmake_minimum_required(VERSION 3.20)
project(glm_stream CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
set(CMAKE_CXX_FLAGS_RELEASE "-O3")

# Vendored llama.cpp (third_party/llama.cpp, upstream a946eb5 + expert prefetch): the DeepSeek-V4.1 runner.
# Added before the -march option below so ggml keeps its own CPU flags (SME, i8mm).
option(BIGLLM_APP "with BIGLLM_LLAMACPP: build libflashengine.dylib (+ web UI) for the Flash Engine menu bar app" OFF)
option(BIGLLM_LLAMACPP "build the vendored llama.cpp (llama-server, llama-completion, llama-bench, llama-speculative-simple, llama-quantize, llama-perplexity)" OFF)
if(BIGLLM_LLAMACPP)
  # enable the languages here: enabled first inside ggml-metal's scope, they would be half set up at this level
  enable_language(C)
  if(APPLE)
    enable_language(OBJC OBJCXX)
  endif()
  set(LLAMA_BUILD_COMMON ON CACHE BOOL "" FORCE)
  foreach(opt LLAMA_BUILD_TESTS LLAMA_BUILD_TOOLS LLAMA_BUILD_EXAMPLES LLAMA_BUILD_SERVER LLAMA_BUILD_APP
              LLAMA_BUILD_UI LLAMA_USE_PREBUILT_UI LLAMA_BUILD_MTMD LLAMA_CURL)
    set(${opt} OFF CACHE BOOL "" FORCE)
  endforeach()
  set(LLAMA_TOOLS_INSTALL OFF CACHE BOOL "" FORCE)
  if(BIGLLM_APP)
    # the Flash Engine app serves the browser chat too: prebuilt UI assets from llama.cpp's public HF bucket
    set(LLAMA_USE_PREBUILT_UI ON CACHE BOOL "" FORCE)
  endif()
  add_subdirectory(third_party/llama.cpp)
  add_subdirectory(third_party/llama.cpp/tools/completion   ${CMAKE_BINARY_DIR}/llama/completion)
  add_subdirectory(third_party/llama.cpp/tools/llama-bench  ${CMAKE_BINARY_DIR}/llama/llama-bench)
  add_subdirectory(third_party/llama.cpp/examples/speculative-simple ${CMAKE_BINARY_DIR}/llama/speculative-simple)
  add_subdirectory(third_party/llama.cpp/tools/quantize     ${CMAKE_BINARY_DIR}/llama/quantize)
  add_subdirectory(third_party/llama.cpp/tools/perplexity   ${CMAKE_BINARY_DIR}/llama/perplexity)
  # llama-server: the OpenAI-compatible API for agents, without the web UI (no download at build time).
  # These CMake files use PROJECT_SOURCE_DIR for llama.cpp's root.
  set(BIGLLM_SAVED_PSD ${PROJECT_SOURCE_DIR})
  set(PROJECT_SOURCE_DIR ${CMAKE_CURRENT_SOURCE_DIR}/third_party/llama.cpp)
  add_subdirectory(third_party/llama.cpp/tools/mtmd   ${CMAKE_BINARY_DIR}/llama/mtmd)
  add_subdirectory(third_party/llama.cpp/tools/ui     ${CMAKE_BINARY_DIR}/llama/ui)
  add_subdirectory(third_party/llama.cpp/tools/server ${CMAKE_BINARY_DIR}/llama/server)
  set(PROJECT_SOURCE_DIR ${BIGLLM_SAVED_PSD})
  if(BIGLLM_APP)
    # mac/FlashEngine: the server in one dylib for the menu bar app (configure with -DBUILD_SHARED_LIBS=OFF
    # so llama.cpp and ggml are linked in; mac/build-app.sh does this)
    add_library(flashengine SHARED mac/FlashEngine/Engine/flash_engine.cpp)
    target_include_directories(flashengine PRIVATE third_party/llama.cpp/tools/server mac/FlashEngine/Engine)
    target_link_libraries(flashengine PRIVATE llama-server-impl)
    set_target_properties(flashengine PROPERTIES INSTALL_NAME_DIR "@rpath" BUILD_WITH_INSTALL_NAME_DIR ON)
  endif()
endif()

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
