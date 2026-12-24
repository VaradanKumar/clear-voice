add_library(clearvoice_dsp STATIC
    src/dsp_engine.cpp
    src/deepfilter_sidechain.cpp
)

if(WIN32)
    target_sources(clearvoice_dsp PRIVATE src/wasapi_router.cpp)
    target_link_libraries(clearvoice_dsp PRIVATE avrt ole32)
    add_executable(clearvoice_router_cli tools/wasapi_router_cli.cpp)
    target_link_libraries(clearvoice_router_cli PRIVATE clearvoice_dsp)
endif()

target_include_directories(clearvoice_dsp PUBLIC include)
target_compile_features(clearvoice_dsp PUBLIC cxx_std_20)

if(MSVC)
    target_compile_options(clearvoice_dsp PRIVATE /W4 /permissive-)
else()
    target_compile_options(clearvoice_dsp PRIVATE -Wall -Wextra -Wpedantic -Werror)
endif()

option(CLEARVOICE_BUILD_TESTS "Build native DSP tests" ON)
if(CLEARVOICE_BUILD_TESTS)
    enable_testing()
    add_executable(clearvoice_dsp_tests tests/dsp_engine_tests.cpp)
    target_link_libraries(clearvoice_dsp_tests PRIVATE clearvoice_dsp)
    add_test(NAME clearvoice_dsp_tests COMMAND clearvoice_dsp_tests)
endif()
