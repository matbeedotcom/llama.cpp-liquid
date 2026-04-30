add_library(tts_lib STATIC tts_lib.cpp)
target_link_libraries(tts_lib PRIVATE llama common ${CMAKE_THREAD_LIBS_INIT})
target_include_directories(tts_lib PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_compile_features(tts_lib PRIVATE cxx_std_17)

set(TARGET llama-tts)
add_executable(${TARGET} tts.cpp)
target_link_libraries(${TARGET} PRIVATE tts_lib llama common ${CMAKE_THREAD_LIBS_INIT})
target_compile_features(${TARGET} PRIVATE cxx_std_17)

if(LLAMA_TOOLS_INSTALL)
    install(TARGETS ${TARGET} RUNTIME)
endif()
