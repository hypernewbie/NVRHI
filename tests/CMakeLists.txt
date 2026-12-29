add_executable(nvrhi_memory_queries memory-queries.cpp)
target_compile_definitions(nvrhi_memory_queries PRIVATE TEST_SHARED=$<BOOL:${NVRHI_BUILD_SHARED}>)
if(NVRHI_WITH_DX12)
    target_link_libraries(nvrhi_memory_queries PRIVATE ${nvrhi_d3d12_target})
    target_compile_definitions(nvrhi_memory_queries PRIVATE TEST_D3D12=1)
    add_test(NAME memory_queries_d3d12 COMMAND nvrhi_memory_queries d3d12)
endif()
if(NVRHI_WITH_VULKAN)
    target_link_libraries(nvrhi_memory_queries PRIVATE ${nvrhi_vulkan_target}
        ${nvrhi_vulkan_headers_target} ${CMAKE_DL_LIBS})
    target_compile_definitions(nvrhi_memory_queries PRIVATE TEST_VULKAN=1)
    add_test(NAME memory_queries_vulkan COMMAND nvrhi_memory_queries vulkan)
endif()
if(NVRHI_WITH_VALIDATION)
    target_compile_definitions(nvrhi_memory_queries PRIVATE TEST_VALIDATION=1)
endif()
target_link_libraries(nvrhi_memory_queries PRIVATE nvrhi)
if(WIN32 AND NVRHI_BUILD_SHARED)
    # Keep the executable beside nvrhi.dll for CTest and direct launches.
    set_target_properties(nvrhi_memory_queries PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "$<TARGET_FILE_DIR:nvrhi>")
endif()
get_property(memory_tests DIRECTORY PROPERTY TESTS)
set_tests_properties(${memory_tests} PROPERTIES TIMEOUT 30)

# [UAA] - START
if(CMAKE_SYSTEM_NAME STREQUAL "Darwin")
    add_executable(nvrhi_metal_framebuffer metal-framebuffer.cpp)
    target_link_libraries(nvrhi_metal_framebuffer PRIVATE nvrhi)
    add_test(NAME metal_framebuffer COMMAND nvrhi_metal_framebuffer)

    add_executable(nvrhi_metal_staging_copy metal-staging-copy.cpp)
    target_link_libraries(nvrhi_metal_staging_copy PRIVATE nvrhi)
    add_test(NAME metal_staging_copy COMMAND nvrhi_metal_staging_copy)
endif()

if(NVRHI_WITH_VULKAN)
    add_executable(nvrhi_vulkan_readback vulkan-readback.cpp)
    target_link_libraries(nvrhi_vulkan_readback PRIVATE
        ${nvrhi_vulkan_target} ${nvrhi_vulkan_headers_target} ${CMAKE_DL_LIBS})
    target_link_libraries(nvrhi_vulkan_readback PRIVATE nvrhi)
    target_compile_definitions(nvrhi_vulkan_readback PRIVATE TEST_SHARED=$<BOOL:${NVRHI_BUILD_SHARED}>)
    add_test(NAME vulkan_readback COMMAND nvrhi_vulkan_readback)
endif()
# [UAA] - END

add_subdirectory(uaa) # [UAA]
