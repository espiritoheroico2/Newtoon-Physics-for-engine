cmake_minimum_required(VERSION 3.16)
project(Newtoon VERSION 0.1.0 LANGUAGES CXX)

# Newtoon Physics: biblioteca somente com cabecalhos, sem dependencia de engine.
# Paralelismo e injetado com Newtoon::SetParallelBackend (serial por padrao).
add_library(Newtoon INTERFACE)
add_library(Newtoon::Newtoon ALIAS Newtoon)
target_include_directories(Newtoon INTERFACE
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>)
target_compile_features(Newtoon INTERFACE cxx_std_17)

option(NEWTOON_BUILD_TESTS "Compila os testes independentes da engine" ON)
if(NEWTOON_BUILD_TESTS)
    enable_testing()
    add_subdirectory(tests)
endif()
