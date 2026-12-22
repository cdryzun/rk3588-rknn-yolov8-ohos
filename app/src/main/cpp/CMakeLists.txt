cmake_minimum_required(VERSION 3.22.1)
project(rknn_yolo_jni LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(JNILIBS_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../jniLibs/${ANDROID_ABI}")

add_library(rknnrt SHARED IMPORTED)
set_target_properties(rknnrt PROPERTIES
    IMPORTED_LOCATION "${JNILIBS_DIR}/librknnrt.so"
)

add_library(rga SHARED IMPORTED)
set_target_properties(rga PROPERTIES
    IMPORTED_LOCATION "${JNILIBS_DIR}/librga.so"
)

add_library(rknn_yolo_jni SHARED
    rga_preprocessor.cpp
    yolo_postprocess.cpp
    rknn_engine.cpp
    jni_bridge.cpp
)

target_include_directories(rknn_yolo_jni
    PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}"
)

target_include_directories(rknn_yolo_jni
    SYSTEM PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/third_party/rknn/include"
        "${CMAKE_CURRENT_SOURCE_DIR}/third_party/rga/include"
)

target_compile_options(rknn_yolo_jni PRIVATE
    -Wall
    -Wextra
    -O3
)

target_link_libraries(rknn_yolo_jni
    PRIVATE
        rknnrt
        rga
        android
        log
        jnigraphics
)
