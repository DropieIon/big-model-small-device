cmake_minimum_required(VERSION 3.20)
project(big_model_small_device CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
set(CMAKE_CXX_FLAGS_RELEASE "-O3")

# Layout: metal/iphone (our own engine, iPhone + Mac CPU/Metal), metal/mac (Flash Engine, llama.cpp on Metal),
# cuda (llama.cpp on an NVIDIA GPU). metal/mac and cuda share the vendored llama.cpp in third_party/.
#
#   cmake -S . -B build                                   iPhone engine, glmconvert, glmcli, tests
#   cmake -S . -B build_llama -DBIGLLM_LLAMACPP=ON         + llama.cpp (Metal on a Mac)
#   cmake -S . -B build_cuda -DBIGLLM_ENGINE=OFF -DBIGLLM_LLAMACPP=ON -DGGML_CUDA=ON   llama.cpp on CUDA (cuda/)
option(BIGLLM_ENGINE "metal/iphone: the iPhone engine, glmconvert, glmcli and its tests" ON)

# Vendored llama.cpp (third_party/llama.cpp, upstream a946eb5 + expert prefetch): DeepSeek-V4.1 on the Mac,
# Kimi K3.1 Pro on CUDA.
# Added before the -march option below so ggml keeps its own CPU flags (SME, i8mm).
option(BIGLLM_APP "with BIGLLM_LLAMACPP: build libflashengine.dylib (+ web UI) for the Flash Engine menu bar app" OFF)
option(BIGLLM_WEB_UI "with BIGLLM_LLAMACPP: llama-server also serves the browser chat (prebuilt UI, set HF_UI_VERSION=b12431)" OFF)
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
  if(BIGLLM_APP OR BIGLLM_WEB_UI)
    # the Flash Engine app (and setup-cuda.sh) serve the browser chat too: prebuilt UI assets from llama.cpp's public HF bucket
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
    # metal/mac/FlashEngine: the server in one dylib for the menu bar app (configure with -DBUILD_SHARED_LIBS=OFF
    # so llama.cpp and ggml are linked in; metal/mac/build-app.sh does this)
    add_library(flashengine SHARED metal/mac/FlashEngine/Engine/flash_engine.cpp)
    target_include_directories(flashengine PRIVATE third_party/llama.cpp/tools/server metal/mac/FlashEngine/Engine)
    target_link_libraries(flashengine PRIVATE llama-server-impl)
    set_target_properties(flashengine PROPERTIES INSTALL_NAME_DIR "@rpath" BUILD_WITH_INSTALL_NAME_DIR ON)
  endif()
endif()

if(BIGLLM_ENGINE)
  add_subdirectory(metal/iphone)
endif()
