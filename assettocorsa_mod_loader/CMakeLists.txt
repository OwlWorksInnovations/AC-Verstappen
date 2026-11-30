cmake_minimum_required(VERSION 3.20)
project(ac_mod_loader C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")

if(NOT CMAKE_SIZEOF_VOID_P EQUAL 8)
  message(FATAL_ERROR "Assetto Corsa is 64-bit: configure with -A x64")
endif()

# Dependencies are vendored in third_party/ (imgui, minhook)
set(IMGUI ${CMAKE_SOURCE_DIR}/third_party/imgui)
set(MINHOOK ${CMAKE_SOURCE_DIR}/third_party/minhook)

add_library(imgui STATIC
  ${IMGUI}/imgui.cpp ${IMGUI}/imgui_draw.cpp ${IMGUI}/imgui_tables.cpp ${IMGUI}/imgui_widgets.cpp
  ${IMGUI}/backends/imgui_impl_dx11.cpp ${IMGUI}/backends/imgui_impl_win32.cpp)
target_include_directories(imgui PUBLIC ${IMGUI} ${IMGUI}/backends)

add_library(minhook STATIC
  ${MINHOOK}/src/buffer.c ${MINHOOK}/src/hook.c ${MINHOOK}/src/trampoline.c ${MINHOOK}/src/hde/hde64.c)
set_target_properties(minhook PROPERTIES LINKER_LANGUAGE C)
target_include_directories(minhook PUBLIC ${MINHOOK}/include)

# Loader DLL that runs inside acs.exe
add_library(cmod_loader SHARED loader/dllmain.cpp loader/log.cpp loader/mod_manager.cpp loader/overlay.cpp loader/acrl_bridge.cpp)
target_include_directories(cmod_loader PRIVATE sdk)
target_link_libraries(cmod_loader PRIVATE imgui minhook d3d11 dxgi)

# Injector: writes the loader path into acs.exe's memory and starts it
add_executable(cmod_injector injector/main.cpp)

# ACRL driver cmod: drives the player car with the trained ACRL policy (mods/acrl_driver)
add_library(acrl_driver SHARED mods/acrl_driver/acrl_driver.cpp)
target_include_directories(acrl_driver PRIVATE sdk loader)
target_link_libraries(acrl_driver PRIVATE imgui)
add_executable(acrl_obs_test mods/acrl_driver/obs_test.cpp)
