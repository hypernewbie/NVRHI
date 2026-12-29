// Host-cached read maps must invalidate the atom-aligned range, including an unaligned tail. // [UAA]
#include <nvrhi/nvrhi.h>
#define VK_NO_PROTOTYPES
#include <nvrhi/vulkan.h>
#define VULKAN_HPP_DISPATCH_LOADER_DYNAMIC 1
#include <vulkan/vulkan.hpp>
VULKAN_HPP_DEFAULT_DISPATCH_LOADER_DYNAMIC_STORAGE

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#ifdef _WIN32
#include <windows.h>
#else
#include <dlfcn.h>
#endif

static int fail(const char* message)
{
    std::printf("FAIL: %s\n", message);
    return 1;
}

struct Messages : nvrhi::IMessageCallback
{
    unsigned errors = 0;
    void message(nvrhi::MessageSeverity severity, const char* text) override
    {
        if (severity >= nvrhi::MessageSeverity::Error) ++errors;
        std::printf("NVRHI: %s\n", text);
    }
};

int main()
{
#ifdef _WIN32
    HMODULE loader = LoadLibraryA("vulkan-1.dll");
    if (!loader) return fail("vulkan-1.dll");
#define LOAD_VK(name) auto name = reinterpret_cast<PFN_##name>(GetProcAddress(loader, #name)); if (!name) return fail(#name)
#else
    void* loader = dlopen("libvulkan.so.1", RTLD_NOW | RTLD_LOCAL);
    if (!loader) loader = dlopen("libvulkan.dylib", RTLD_NOW | RTLD_LOCAL);
    if (!loader) return fail("libvulkan");
#define LOAD_VK(name) auto name = reinterpret_cast<PFN_##name>(dlsym(loader, #name)); if (!name) return fail(#name)
#endif
    LOAD_VK(vkGetInstanceProcAddr);
    LOAD_VK(vkCreateInstance);
    LOAD_VK(vkEnumeratePhysicalDevices);
    LOAD_VK(vkGetPhysicalDeviceQueueFamilyProperties);
    LOAD_VK(vkGetPhysicalDeviceMemoryProperties);
    LOAD_VK(vkGetPhysicalDeviceProperties);
    LOAD_VK(vkGetBufferMemoryRequirements);
    LOAD_VK(vkCreateDevice);
    LOAD_VK(vkGetDeviceQueue);
    LOAD_VK(vkDestroyDevice);
    LOAD_VK(vkDestroyInstance);
#undef LOAD_VK

    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    app.apiVersion = VK_API_VERSION_1_2;
    VkInstanceCreateInfo instanceInfo{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    instanceInfo.pApplicationInfo = &app;
    VkInstance instance = VK_NULL_HANDLE;
    if (vkCreateInstance(&instanceInfo, nullptr, &instance) != VK_SUCCESS) return fail("vkCreateInstance");

    int result = 1;
    VkDevice native = VK_NULL_HANDLE;
    {
        uint32_t count = 0;
        if (vkEnumeratePhysicalDevices(instance, &count, nullptr) != VK_SUCCESS || !count) { vkDestroyInstance(instance, nullptr); return fail("vkEnumeratePhysicalDevices"); }
        std::vector<VkPhysicalDevice> physical(count);
        vkEnumeratePhysicalDevices(instance, &count, physical.data());
        const VkPhysicalDevice gpu = physical[0];

        vkGetPhysicalDeviceQueueFamilyProperties(gpu, &count, nullptr);
        std::vector<VkQueueFamilyProperties> families(count);
        vkGetPhysicalDeviceQueueFamilyProperties(gpu, &count, families.data());
        uint32_t family = 0;
        while (family < count && !(families[family].queueFlags & VK_QUEUE_GRAPHICS_BIT)) ++family;
        if (family >= count) { vkDestroyInstance(instance, nullptr); return fail("graphics queue family"); }

        float priority = 1.f;
        VkDeviceQueueCreateInfo queueInfo{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
        queueInfo.queueFamilyIndex = family;
        queueInfo.queueCount = 1;
        queueInfo.pQueuePriorities = &priority;
        VkPhysicalDeviceVulkan12Features features{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
        features.timelineSemaphore = VK_TRUE;
        VkDeviceCreateInfo deviceInfo{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
        deviceInfo.pNext = &features;
        deviceInfo.queueCreateInfoCount = 1;
        deviceInfo.pQueueCreateInfos = &queueInfo;
        if (vkCreateDevice(gpu, &deviceInfo, nullptr, &native) != VK_SUCCESS) { vkDestroyInstance(instance, nullptr); return fail("vkCreateDevice"); }

        Messages messages;
        nvrhi::vulkan::DeviceDesc desc{};
        desc.instance = instance;
        desc.physicalDevice = gpu;
        desc.device = native;
        desc.graphicsQueueIndex = int(family);
        vkGetDeviceQueue(native, family, 0, &desc.graphicsQueue);
        desc.errorCB = &messages;
        VULKAN_HPP_DEFAULT_DISPATCHER.init(instance, vkGetInstanceProcAddr, native);

        auto device = nvrhi::vulkan::createDevice(desc);
        if (!device) { vkDestroyDevice(native, nullptr); vkDestroyInstance(instance, nullptr); return fail("nvrhi::vulkan::createDevice"); }

        // A read buffer maps host-visible host-cached memory. That memory only needs invalidation
        // when the device has a noncoherent type available for it.
        VkPhysicalDeviceMemoryProperties memoryProperties{};
        vkGetPhysicalDeviceMemoryProperties(gpu, &memoryProperties);
        VkPhysicalDeviceProperties properties{};
        vkGetPhysicalDeviceProperties(gpu, &properties);
        const uint64_t atomSize = properties.limits.nonCoherentAtomSize;

        const auto probe = device->createBuffer(nvrhi::BufferDesc().setByteSize(256).setCpuAccess(nvrhi::CpuAccessMode::Read));
        if (!probe) { vkDestroyDevice(native, nullptr); vkDestroyInstance(instance, nullptr); return fail("createBuffer"); }

        VkMemoryRequirements requirements{};
        vkGetBufferMemoryRequirements(native,
            static_cast<VkBuffer>(probe->getNativeObject(nvrhi::ObjectTypes::VK_Buffer).pointer), &requirements);

        bool nonCoherentAvailable = false;
        for (uint32_t type = 0; type < memoryProperties.memoryTypeCount; ++type)
        {
            if (!(requirements.memoryTypeBits & (1u << type))) continue;
            const VkMemoryPropertyFlags flags = memoryProperties.memoryTypes[type].propertyFlags;
            const bool usable = (flags & (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT))
                == (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT);
            if (usable && !(flags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)) nonCoherentAvailable = true;
        }

        if (!nonCoherentAvailable)
        {
            // Coherent-only hardware does not qualify the noncoherent read case.
            std::printf("SKIP: no noncoherent host-cached memory type; hardware does not qualify\n");
            result = 0;
        }
        else
        {
            // An unaligned final atom: the mapping stops part way through the last one.
            const uint64_t size = atomSize > 1 ? atomSize * 2 + 1 : 3;
            const auto deviceBuffer = device->createBuffer(nvrhi::BufferDesc().setByteSize(size));
            const auto readBuffer = device->createBuffer(nvrhi::BufferDesc().setByteSize(size).setCpuAccess(nvrhi::CpuAccessMode::Read));
            if (!deviceBuffer || !readBuffer) { vkDestroyDevice(native, nullptr); vkDestroyInstance(instance, nullptr); return fail("createBuffer"); }

            std::vector<uint8_t> expected(size);
            for (uint64_t i = 0; i < size; ++i) expected[i] = uint8_t((i * 37 + 11) & 0xFF);

            auto commands = device->createCommandList(nvrhi::CommandListParameters().setQueueType(nvrhi::CommandQueue::Graphics));
            commands->open();
            commands->writeBuffer(deviceBuffer, expected.data(), size, 0);
            commands->copyBuffer(readBuffer, 0, deviceBuffer, 0, size);
            commands->close();
            if (device->executeCommandList(commands, nvrhi::CommandQueue::Graphics) == 0) { vkDestroyDevice(native, nullptr); vkDestroyInstance(instance, nullptr); return fail("executeCommandList"); }
            device->waitForIdle();

            const auto* mapped = static_cast<const uint8_t*>(device->mapBuffer(readBuffer, nvrhi::CpuAccessMode::Read));
            if (!mapped) { vkDestroyDevice(native, nullptr); vkDestroyInstance(instance, nullptr); return fail("mapBuffer"); }

            result = 0;
            for (uint64_t i = 0; i < size && !result; ++i)
            {
                if (mapped[i] != expected[i])
                {
                    std::printf("FAIL: byte %llu = 0x%02X, expected 0x%02X\n",
                        (unsigned long long)i, mapped[i], expected[i]);
                    result = 1;
                }
            }
            device->unmapBuffer(readBuffer);

            if (result == 0) std::printf("PASS: noncoherent read map covers the unaligned final atom\n");
        }
    }

    vkDestroyDevice(native, nullptr);
    vkDestroyInstance(instance, nullptr);
    return result;
}
