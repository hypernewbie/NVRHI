// A staging copy must honour the requested source slice and the destination mip. // [UAA]
#include <nvrhi/metal.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <vector>

static int fail(const char* message)
{
    std::printf("FAIL: %s\n", message);
    return 1;
}

// Fills every mip of `src` with a byte that identifies the mip, so a copy from the wrong mip
// cannot match.
static void fillMips(nvrhi::ICommandList* commands, nvrhi::ITexture* src, uint32_t baseSize, uint32_t mipLevels)
{
    for (uint32_t mip = 0; mip < mipLevels; ++mip)
    {
        const uint32_t size = std::max(baseSize >> mip, 1u);
        std::vector<uint8_t> data(size * size, uint8_t(0x10 + mip));
        commands->writeTexture(src, 0, mip, data.data(), size);
    }
}

// Copies `extent` at `offset` of `srcMip` into a single-mip staging texture and compares it.
static int compareStagingCopy(nvrhi::IDevice* device, nvrhi::ITexture* src, uint32_t srcMip,
    uint32_t offset, uint32_t extent, uint8_t expected)
{
    nvrhi::TextureDesc stagingDesc = src->getDesc();
    stagingDesc.width = extent;
    stagingDesc.height = extent;
    stagingDesc.depth = 1;
    stagingDesc.mipLevels = 1;
    stagingDesc.arraySize = 1;
    stagingDesc.sampleCount = 1;
    stagingDesc.isVirtual = false;
    stagingDesc.isRenderTarget = false;
    stagingDesc.isUAV = false;
    stagingDesc.isShadingRateSurface = false;

    auto staging = device->createStagingTexture(stagingDesc, nvrhi::CpuAccessMode::Read);
    if (!staging) return fail("createStagingTexture");

    nvrhi::TextureSlice srcSlice;
    srcSlice.mipLevel = srcMip;
    srcSlice.arraySlice = 0;
    srcSlice.x = offset;
    srcSlice.y = offset;
    srcSlice.z = 0;
    srcSlice.width = extent;
    srcSlice.height = extent;
    srcSlice.depth = 1;

    // The copy always lands at the origin of staging mip zero.
    nvrhi::TextureSlice dstSlice;
    dstSlice.mipLevel = 0;
    dstSlice.arraySlice = 0;
    dstSlice.width = extent;
    dstSlice.height = extent;
    dstSlice.depth = 1;

    auto commands = device->createCommandList(nvrhi::CommandListParameters().setQueueType(nvrhi::CommandQueue::Graphics));
    commands->open();
    commands->copyTexture(staging, dstSlice, src, srcSlice);
    commands->close();
    if (device->executeCommandList(commands, nvrhi::CommandQueue::Graphics) == 0) return fail("executeCommandList");
    device->waitForIdle();

    size_t rowPitch = 0;
    const auto* data = static_cast<const uint8_t*>(
        device->mapStagingTexture(staging, dstSlice, nvrhi::CpuAccessMode::Read, &rowPitch));
    if (!data) return fail("mapStagingTexture");

    int result = 0;
    for (uint32_t y = 0; y < extent && !result; ++y)
    {
        for (uint32_t x = 0; x < extent; ++x)
        {
            if (data[y * rowPitch + x] != expected)
            {
                std::printf("FAIL: source mip %u (%u,%u) = 0x%02X, expected 0x%02X\n",
                    srcMip, offset + x, offset + y, data[y * rowPitch + x], expected);
                result = 1;
                break;
            }
        }
    }

    device->unmapStagingTexture(staging);
    return result;
}

int main()
{
    auto device = nvrhi::metal::createDevice({});
    if (!device) return fail("createDevice");

    // 8x8 with four mips: 8, 4, 2, 1.
    nvrhi::TextureDesc srcDesc;
    srcDesc.width = srcDesc.height = 8;
    srcDesc.depth = 1;
    srcDesc.mipLevels = 4;
    srcDesc.arraySize = 1;
    srcDesc.format = nvrhi::Format::R8_UNORM;
    auto src = device->createTexture(srcDesc);
    if (!src) return fail("createTexture");

    {
        auto commands = device->createCommandList(nvrhi::CommandListParameters().setQueueType(nvrhi::CommandQueue::Graphics));
        commands->open();
        fillMips(commands, src, 8, 4);
        commands->close();
        if (device->executeCommandList(commands, nvrhi::CommandQueue::Graphics) == 0) return fail("executeCommandList");
        device->waitForIdle();
    }

    // Source mip two against staging mip zero. Indexing the staging buffer with the source mip
    // leaves the staging texture untouched, and using the full source mip extent overruns a
    // smaller request.
    if (int result = compareStagingCopy(device, src, 2, 0, 2, 0x12)) return result;
    if (int result = compareStagingCopy(device, src, 1, 1, 1, 0x11)) return result;

    std::printf("PASS: staging copy honours the source slice and the destination mip\n");
    return 0;
}
