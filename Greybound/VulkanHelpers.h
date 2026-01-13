#pragma once
#include "Common.h"

struct QueueFamilyIndices {
    std::optional<uint32_t> graphics;
    std::optional<uint32_t> present;
    std::optional<uint32_t> compute;
    bool complete() const { return graphics && present && compute; }
};

QueueFamilyIndices findQueueFamilies(VkPhysicalDevice dev, VkSurfaceKHR surface);

VkShaderModule createShader(VkDevice device, const std::vector<char>& code);

uint32_t findMemoryType(VkPhysicalDevice phys, uint32_t typeBits, VkMemoryPropertyFlags props);

struct Buffer {
    VkBuffer buf{};
    VkDeviceMemory mem{};
    VkDeviceSize size{};
};

Buffer createBuffer(VkDevice dev, VkPhysicalDevice phys, VkDeviceSize size,
                    VkBufferUsageFlags usage, VkMemoryPropertyFlags memProps);

// Variant that supports VK_SHARING_MODE_CONCURRENT when a buffer is used across queue families.
// If sharingMode is VK_SHARING_MODE_CONCURRENT, queueFamilyIndexCount must be > 1 and
// pQueueFamilyIndices must point to an array of those family indices.
Buffer createBuffer(VkDevice dev, VkPhysicalDevice phys, VkDeviceSize size,
                    VkBufferUsageFlags usage, VkMemoryPropertyFlags memProps,
                    VkSharingMode sharingMode,
                    uint32_t queueFamilyIndexCount,
                    const uint32_t* pQueueFamilyIndices);

void destroyBuffer(VkDevice dev, Buffer& b);

struct Image {
    VkImage img{};
    VkDeviceMemory mem{};
    VkImageView view{};
};

Image createImage2D(VkDevice dev, VkPhysicalDevice phys, uint32_t w, uint32_t h, VkFormat fmt,
                    VkImageUsageFlags usage, VkImageAspectFlags aspect);

Image createImage3D(VkDevice dev, VkPhysicalDevice phys, uint32_t w, uint32_t h, uint32_t d, VkFormat fmt,
                    VkImageUsageFlags usage, VkImageAspectFlags aspect);

void destroyImage(VkDevice dev, Image& i);

void cmdTransitionImage(VkCommandBuffer cb, VkImage img, VkImageLayout oldL, VkImageLayout newL,
                        VkPipelineStageFlags srcStage, VkPipelineStageFlags dstStage,
                        VkAccessFlags srcAccess, VkAccessFlags dstAccess,
                        VkImageAspectFlags aspect = VK_IMAGE_ASPECT_COLOR_BIT);
