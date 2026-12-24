cmake_minimum_required(VERSION 3.24)
project(ClearVoice VERSION 0.1.0 LANGUAGES CXX)

include(CTest)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

add_subdirectory(engine)

option(CLEARVOICE_BUILD_DRIVER "Configure the transport-only KMDF/PortCls driver scaffold" OFF)
if(CLEARVOICE_BUILD_DRIVER)
    add_subdirectory(driver)
endif()
