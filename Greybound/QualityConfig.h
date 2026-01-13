#pragma once
#include "Common.h"
enum class QualityLevel {
    Low = 0,      // integrated graphics setting
    Medium = 1,   // Balanced
    High = 2,     // Full quality
    Auto = 3      // adjust based on frame time
};

struct QualityConfig {
    float renderScale;

    float maxTraceDistance;

    float shadowDistance;
    
    // Chunk streaming settings
    int chunkRadius;
    int chunkRadiusY;
    int uploadsPerFrame;
    int unloadsPerFrame;
    int maxChunkDdaSteps;
    
    int hashMaxProbes;
    
    float ssaoStrength;
    float ssaoRadius;
    bool ssaoEnabled;
    
    int stagingBufferMB;
    
    // Thread pool size
    int workerThreads;
    
    int maxBrickPtrMB;
    int maxBrickDataMB;
    int maxChunks;
};

// Preset configurations
inline QualityConfig getQualityPreset(QualityLevel level, bool isIntegratedGPU) {
    QualityConfig cfg{};
    
    switch (level) {
        case QualityLevel::Low:
            cfg.renderScale = isIntegratedGPU ? 0.3f : 0.4f;
            cfg.maxTraceDistance = 500.0f;
            cfg.shadowDistance = 200.0f;
            cfg.chunkRadius = isIntegratedGPU ? 6 : 8;
            cfg.chunkRadiusY = 2;
            cfg.uploadsPerFrame = isIntegratedGPU ? 8 : 16;
            cfg.unloadsPerFrame = 32;
            cfg.maxChunkDdaSteps = 48;
            cfg.hashMaxProbes = 8;
            cfg.ssaoStrength = 0.0f;
            cfg.ssaoRadius = 0.0f;
            cfg.ssaoEnabled = false;
            cfg.stagingBufferMB = isIntegratedGPU ? 64 : 128;
            cfg.workerThreads = std::max(1, (int)std::thread::hardware_concurrency() - 2);
            cfg.maxBrickPtrMB = isIntegratedGPU ? 32 : 48;
            cfg.maxBrickDataMB = isIntegratedGPU ? 128 : 256;
            cfg.maxChunks = isIntegratedGPU ? 512 : 1024;
            break;
            
        case QualityLevel::Medium:
            cfg.renderScale = isIntegratedGPU ? 0.4f : 0.5f;
            cfg.maxTraceDistance = 700.0f;
            cfg.shadowDistance = 300.0f;
            cfg.chunkRadius = isIntegratedGPU ? 8 : 10;
            cfg.chunkRadiusY = 2;
            cfg.uploadsPerFrame = isIntegratedGPU ? 16 : 24;
            cfg.unloadsPerFrame = 48;
            cfg.maxChunkDdaSteps = 64;
            cfg.hashMaxProbes = 16;
            cfg.ssaoStrength = 0.0f;
            cfg.ssaoRadius = 0.0f;
            cfg.ssaoEnabled = false;
            cfg.stagingBufferMB = isIntegratedGPU ? 128 : 192;
            cfg.workerThreads = std::max(1, (int)std::thread::hardware_concurrency() - 3);
            cfg.maxBrickPtrMB = isIntegratedGPU ? 48 : 64;
            cfg.maxBrickDataMB = isIntegratedGPU ? 256 : 384;
            cfg.maxChunks = isIntegratedGPU ? 1024 : 1536;
            break;
            
        case QualityLevel::High:
        case QualityLevel::Auto:
        default:
            cfg.renderScale = 0.5f;
            cfg.maxTraceDistance = 1000.0f;
            cfg.shadowDistance = 500.0f;
            cfg.chunkRadius = 10;
            cfg.chunkRadiusY = 2;
            cfg.uploadsPerFrame = 32;
            cfg.unloadsPerFrame = 64;
            cfg.maxChunkDdaSteps = 128;
            cfg.hashMaxProbes = 32;
            cfg.ssaoStrength = 0.0f;
            cfg.ssaoRadius = 0.0f;
            cfg.ssaoEnabled = false;
            cfg.stagingBufferMB = 256;
            cfg.workerThreads = std::max(1, (int)std::thread::hardware_concurrency() - 5);
            cfg.maxBrickPtrMB = 64;
            cfg.maxBrickDataMB = 512;
            cfg.maxChunks = 2048;
            break;
    }
    
    return cfg;
}

// adjusts quality based on frame time
class AdaptiveQualityManager {
public:
    void setTargetFPS(float fps) { targetFrameTime = 1.0f / fps; }
    void setEnabled(bool e) { enabled = e; }
    bool isEnabled() { return enabled; }
    
    // Call once per frame with the frame time
    // Returns true if quality level changed
    bool update(float frameTimeSeconds, QualityLevel& currentLevel, float& currentRenderScale) {
        if (!enabled) return false;
        
        frameTimeHistory[historyIndex] = frameTimeSeconds;
        historyIndex = (historyIndex + 1) % HISTORY_SIZE;
        
        // Only adjust after we have enough samples
        if (++sampleCount < HISTORY_SIZE) return false;
        
        // Check every N frames
        if (++framesSinceCheck < CHECK_INTERVAL) return false;
        framesSinceCheck = 0;
        
        // Calculate average frame time
        float avgFrameTime = 0.0f;
        for (int i = 0; i < HISTORY_SIZE; ++i) {
            avgFrameTime += frameTimeHistory[i];
        }
        avgFrameTime /= HISTORY_SIZE;
        
        bool changed = false;
        
        // If significantly over target, reduce quality
        if (avgFrameTime > targetFrameTime * 1.3f) {
            if (currentLevel != QualityLevel::Low) {
                currentLevel = static_cast<QualityLevel>(static_cast<int>(currentLevel) - 1);
                changed = true;
            } else {
                // Already at lowest, try reducing render scale further
                if (currentRenderScale > 0.25f) {
                    currentRenderScale = std::max(0.25f, currentRenderScale - 0.05f);
                    changed = true;
                }
            }
        }
        // If under target, can increase quality
        else if (avgFrameTime < targetFrameTime * 0.7f) {
            if (currentLevel != QualityLevel::High) {
                currentLevel = static_cast<QualityLevel>(static_cast<int>(currentLevel) + 1);
                changed = true;
            } else if (currentRenderScale < 0.75f) {
                currentRenderScale = std::min(0.75f, currentRenderScale + 0.05f);
                changed = true;
            }
        }
        
        if (changed) {
            sampleCount = 0;  // Reset to give new settings time to stabilize
        }
        
        return changed;
    }
    
private:
    static constexpr int HISTORY_SIZE = 30;
    static constexpr int CHECK_INTERVAL = 60;  // Check every 60 frames
    
    float targetFrameTime = 1.0f / 60.0f;
    float frameTimeHistory[HISTORY_SIZE] = {};
    int historyIndex = 0;
    int sampleCount = 0;
    int framesSinceCheck = 0;
    bool enabled = true;
};

// GPU type detection helpers
inline bool isIntegratedGPU(VkPhysicalDevice phys) {
    VkPhysicalDeviceProperties props{};
    vkGetPhysicalDeviceProperties(phys, &props);
    return props.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU;
}

inline bool isLowEndGPU(VkPhysicalDevice phys) {
    VkPhysicalDeviceProperties props{};
    vkGetPhysicalDeviceProperties(phys, &props);
    
    // Check for integrated GPU
    if (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU) {
        return true;
    }
    
    // Check for low VRAM (estimate based on heap sizes)
    VkPhysicalDeviceMemoryProperties memProps{};
    vkGetPhysicalDeviceMemoryProperties(phys, &memProps);
    
    VkDeviceSize totalDeviceLocal = 0;
    for (uint32_t i = 0; i < memProps.memoryHeapCount; ++i) {
        if (memProps.memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) {
            totalDeviceLocal += memProps.memoryHeaps[i].size;
        }
    }
    
    // Less than 2GB VRAM = low end
    return totalDeviceLocal < (2ull * 1024ull * 1024ull * 1024ull);
}

inline QualityLevel detectInitialQuality(VkPhysicalDevice phys) {
    if (isIntegratedGPU(phys)) {
        return QualityLevel::Low;
    }
    if (isLowEndGPU(phys)) {
        return QualityLevel::Medium;
    }
    return QualityLevel::High;
}

inline std::string getGPUInfo(VkPhysicalDevice phys) {
    VkPhysicalDeviceProperties props{};
    vkGetPhysicalDeviceProperties(phys, &props);
    
    std::string typeStr;
    switch (props.deviceType) {
        case VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU: typeStr = "Integrated"; break;
        case VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU: typeStr = "Discrete"; break;
        case VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU: typeStr = "Virtual"; break;
        case VK_PHYSICAL_DEVICE_TYPE_CPU: typeStr = "CPU"; break;
        default: typeStr = "Unknown"; break;
    }
    
    return std::string(props.deviceName) + " (" + typeStr + ")";
}
