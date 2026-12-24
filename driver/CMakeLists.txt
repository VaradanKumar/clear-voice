cmake_minimum_required(VERSION 3.24)

set(CLEARVOICE_WDK_INCLUDE_HINTS
    "$ENV{WindowsSdkDir}/Include"
    "$ENV{WDKContentRoot}/Include"
    "C:/Program Files (x86)/Windows Kits/10/Include"
)

set(CLEARVOICE_WDK_FOUND OFF)
foreach(include_root IN LISTS CLEARVOICE_WDK_INCLUDE_HINTS)
    file(GLOB wdf_headers
        "${include_root}/wdf/kmdf/*/wdf.h"
        "${include_root}/*/km/wdf.h"
    )
    if(wdf_headers)
        set(CLEARVOICE_WDK_FOUND ON)
        break()
    endif()
endforeach()

if(NOT CLEARVOICE_WDK_FOUND)
    message(FATAL_ERROR
        "CLEARVOICE_BUILD_DRIVER=ON requires a matched Windows 11 SDK and WDK with KMDF headers.")
endif()

message(STATUS "ClearVoice Milestone 5: WDK KMDF headers detected")

find_program(CLEARVOICE_MSBUILD
    NAMES MSBuild.exe
    PATHS
        "C:/Program Files/Microsoft Visual Studio/2022/Community/MSBuild/Current/Bin"
        "C:/Program Files (x86)/Microsoft Visual Studio/2022/BuildTools/MSBuild/Current/Bin"
        "C:/Program Files/Microsoft Visual Studio/2022/Community/MSBuild/Current/Bin"
)

if(CLEARVOICE_MSBUILD)
    add_custom_target(clearvoice_virtual_audio
        COMMAND "${CLEARVOICE_MSBUILD}"
                "${CMAKE_SOURCE_DIR}/driver/ClearVoiceVirtualAudio.vcxproj"
                /t:Build
                /p:Configuration=$<IF:$<CONFIG:Debug>,Debug,Release>
                /p:Platform=x64
                /nologo
        COMMENT "Building transport-only ClearVoice KMDF driver scaffold"
        VERBATIM
        USES_TERMINAL
    )
else()
    message(FATAL_ERROR "CLEARVOICE_BUILD_DRIVER=ON requires MSBuild.")
endif()
