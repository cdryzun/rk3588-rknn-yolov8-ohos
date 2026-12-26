cmake_minimum_required(VERSION 3.16)
project(rknn_yolo_napi LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(THIRD_PARTY_DIR "${CMAKE_CURRENT_SOURCE_DIR}/third_party")
set(RKNN_INCLUDE_DIR "${THIRD_PARTY_DIR}/rknn/include")
set(RGA_INCLUDE_DIR "${THIRD_PARTY_DIR}/rga/include")

if(NOT EXISTS "${RKNN_INCLUDE_DIR}/rknn_api.h")
    message(FATAL_ERROR "Missing ${RKNN_INCLUDE_DIR}/rknn_api.h. Run scripts/fetch_third_party.sh first.")
endif()
if(NOT EXISTS "${RGA_INCLUDE_DIR}/im2d.h")
    message(FATAL_ERROR "Missing ${RGA_INCLUDE_DIR}/im2d.h. Run scripts/fetch_third_party.sh first.")
endif()

add_library(rknn_yolo_napi SHARED
    napi_bridge.cpp
    rknn_loader.cpp
    rga_loader.cpp
    rknn_engine.cpp
    rga_preprocessor.cpp
    yolo_postprocess.cpp
    ocr_postprocess.cpp
    rknn_ocr_engine.cpp
    lowlight_enhancer.cpp
)

target_include_directories(rknn_yolo_napi PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}"
    "${RKNN_INCLUDE_DIR}"
    "${RGA_INCLUDE_DIR}"
)

target_compile_definitions(rknn_yolo_napi PRIVATE LINUX)
target_compile_options(rknn_yolo_napi PRIVATE -O3 -Wall -Wextra)

# Note: librknnrt and librga are dynamically loaded via dlopen at runtime so the HAP
# remains ABI-compatible across OpenHarmony 6.1 LTS (v1.6.0) and OpenHarmony 7.0+ (v2.x).
target_link_libraries(rknn_yolo_napi PRIVATE
    ace_napi.z
    hilog_ndk.z
    dl
)
