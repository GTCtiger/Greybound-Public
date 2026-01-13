#include "App.h"
#include "Common.h"
#include "Utils.h"
#include "Noise.h"
#include "Brickmap.h"
#include "ThreadPool.h"
#include "ChunkManager.h"
#include "VulkanHelpers.h"
#include "VoxelModel.h"
#include "QualityConfig.h"
#include <random>

// UBO / push constants
struct alignas(16) UBOData {
    glm::mat4 viewProj;
    glm::mat4 invViewProj;
    glm::vec3 camPos; float _pad0;
    glm::ivec4 chunkParams;  // x=chunkCount, y=chunkSize, z=maxCellSteps, w=brickSize
    glm::vec4  traceParams;  // x=maxDistance, y=time, z=ssaoStrength, w=ssaoRadius
    glm::ivec4 hashParams;   // x=hashSizePow2, y=maxProbes
    glm::vec3 lightDir; float _pad1;
    glm::vec3 lightInvDir; float _pad2;
    glm::ivec3 lightStep; int _pad3;
    glm::vec3 lightTDelta; float _pad4;
};
static_assert(sizeof(UBOData) % 16 == 0);

struct BlitPush { glm::vec2 srcSize; glm::vec2 dstSize; };

static const int FRAMES_IN_FLIGHT = 3;

struct App::Impl {
public:
    void run() {
        initWindow();
        initVulkan();
        mainLoop();
        cleanup();
    }

private:
    GLFWwindow* window{};
    int winW = 2560, winH = 1080;

    VkInstance instance{};
    VkSurfaceKHR surface{};
    VkPhysicalDevice phys{};
    VkDevice device{};

    // Separate queues for async operations
    VkQueue graphicsQ{}, presentQ{}, computeQ{}, transferQ{};
    uint32_t graphicsFamily{}, presentFamily{}, computeFamily{}, transferFamily{};
    bool hasAsyncTransfer = false;

    VkSwapchainKHR swapchain{};
    VkFormat swapFormat{};
    VkExtent2D swapExtent{};
    std::vector<VkImage> swapImages;
    std::vector<VkImageView> swapViews;

    VkRenderPass renderPass{};
    std::vector<VkFramebuffer> framebuffers;

    // Command pools and buffers for graphics
    VkCommandPool cmdPool{};
    std::array<VkCommandBuffer, FRAMES_IN_FLIGHT> cmdBuf{};
    
    // Async transfer command pool and buffers
    VkCommandPool transferCmdPool{};
    std::array<VkCommandBuffer, FRAMES_IN_FLIGHT> transferCmdBuf{};

    // Synchronization
    std::array<VkSemaphore, FRAMES_IN_FLIGHT> imageAvail{};
    std::array<VkSemaphore, FRAMES_IN_FLIGHT> renderFinish{};
    std::array<VkSemaphore, FRAMES_IN_FLIGHT> transferComplete{};  // signals when transfer done
    std::array<VkFence, FRAMES_IN_FLIGHT> inFlight{};
    std::array<VkFence, FRAMES_IN_FLIGHT> transferFence{};  // fence for transfer completion

    VkDescriptorSetLayout computeSetLayout{};
    VkDescriptorSetLayout gfxSetLayout{};
    VkDescriptorSetLayout postSetLayout{};
    VkDescriptorPool descPool{};
    VkDescriptorSet computeSet{};
    VkDescriptorSet gfxSet{};
    VkDescriptorSet postSet{};

    VkPipelineLayout computePipeLayout{};
    VkPipeline rtPipe{};

    VkPipelineLayout gfxPipeLayout{};
    VkPipeline gfxPipe{};

    VkPipelineLayout postPipeLayout{};
    VkPipeline ssaoGenPipe{};
    VkPipeline ssaoBlurPipe{};
    VkPipeline ssaoCombinePipe{};

    Image rtColor{}, rtFinal{}, gbuf{}, aoA{}, aoB{};
    VkSampler rtSampler{};

    // Tileable 3D Perlin noise texture for fast procedural color variation
    Image perlinTex{};
    VkSampler perlinSampler{};
    VkImageLayout rtColorLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    VkImageLayout rtFinalLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    VkImageLayout gbufLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    VkImageLayout aoALayout = VK_IMAGE_LAYOUT_UNDEFINED;
    VkImageLayout aoBLayout = VK_IMAGE_LAYOUT_UNDEFINED;

    // Brickmap GPU buffers
    Buffer brickPtrBuf{};
    Buffer brickDataBuf{};
    Buffer brickOccBuf{};      // Brick occupancy masks (64-bit per brick)
    Buffer superCellBuf{};
    Buffer chunkBuf{};
    Buffer chunkHashBuf{};
    Buffer uboBuf{};
    void* uboMapped{};

    VkDeviceSize uboStride = 0;

    // Upload staging (double-buffered for async)
    Buffer uploadStaging{};
    void* uploadStagingMapped = nullptr;
    VkDeviceSize uploadStagingCapacity = 256ull * 1024ull * 1024ull;
    VkDeviceSize uploadSlotSize = 0;
    VkDeviceSize uploadBase = 0;
    VkDeviceSize uploadOffset = 0;
    VkDeviceSize uploadAlign = 4;

    // Copy commands for current frame
    std::vector<VkBufferCopy> copyToBrickPtr;
    std::vector<VkBufferCopy> copyToBrickData;
    std::vector<VkBufferCopy> copyToBrickOcc;
    std::vector<VkBufferCopy> copyToSuperCell;
    std::vector<VkBufferCopy> copyToChunk;
    std::vector<VkBufferCopy> copyToHash;

    // Pending transfers from previous frame (for async)
    bool hasPendingTransfer[FRAMES_IN_FLIGHT] = {false, false, false};
    bool frameHadTransfers[FRAMES_IN_FLIGHT] = { false, false, false };

    std::vector<ChunkGPU> chunkTable;
    std::vector<glm::ivec4> chunkHash;

    uint32_t hashSizePow2 = 16384;
    int hashMaxProbes = 32;

    int chunkSize = 64;
    int chunkRadius = 10;
    int chunkRadiusY = 2;
    int maxChunkDdaSteps = 64;
    float maxTraceDist = 1000.0f;

    VkDeviceSize maxBrickPtrSize = 64 * 1024 * 1024;
    VkDeviceSize maxBrickDataSize = 512 * 1024 * 1024;
    VkDeviceSize maxBrickOccSize = 32 * 1024 * 1024;   // 64-bit per brick
    VkDeviceSize maxSuperCellSize = 1 * 1024 * 1024;   // 64 bytes per chunk
    VkDeviceSize maxChunkCount = 2048;

    uint32_t currentBrickPtrOffset = 0;
    uint32_t currentBrickDataOffset = 0;
    uint32_t currentBrickOccOffset = 0;
    uint32_t currentSuperCellOffset = 0;

    glm::vec3 camPos{ 32.0f, 200.0f, 100.0f };
    glm::vec3 prevCamPos = camPos;
    glm::vec3 camVel{ 0.0f };
    float camSpeed = 0.0f;
    float yaw = -90.f, pitch = -15.f, fov = 70.f;
    bool firstMouse = true;
    double lastX = 0, lastY = 0;

    int frameIndex = 0;
    std::chrono::steady_clock::time_point t0 = std::chrono::steady_clock::now();
    double fpsLast = 0.0;
    int fpsFrames = 0;

    float renderScale = 0.5f;
    float ssaoStrength = 0.0f;
    float ssaoRadius = 0.0f;
    uint32_t rtW = 0, rtH = 0;

    glm::vec3 lightDir{ 0.0, 0.5, 1.0 };

    ChunkManager chunkMgr;

    struct GrassBrickInfo {
        uint32_t brickIdx = 0;   // index within chunk brick arrays
        uint32_t brickPtr = 0;   // byte offset within chunk's brickData region
        std::array<uint8_t, BRICK_VOXELS> base{};
        std::array<uint8_t, BRICK_VOXELS> lastUploaded{};
        std::array<int8_t, 64> baseY{};
    };

    struct GrassChunkInfo {
        glm::ivec3 coord{0};
        int chunkIdx = -1;
        uint32_t dataBase = 0;
        uint32_t occBase = 0;
        int bricksPerAxis = 0;
        std::vector<GrassBrickInfo> grassBricks;
    };

    std::unordered_map<glm::ivec3, GrassChunkInfo, IVec3Hash> grassChunks;
    float grassWindRadiusVox = 96.0f;     // only update grass within this distance from the camera
    int maxGrassBricksPerFrame = 64;      // hard cap on dynamic brick updates per frame
    int grassWindUpdateStride = 2;        // update every N frames
    int grassWindFrameCounter = 0;

    int uploadsPerFrameLimit = 32;
    int unloadsPerFrameLimit = 64;
    std::vector<uint32_t> dirtyHashSlots;

    struct FreeBlock { uint32_t base = 0, count = 0; };
    std::vector<int> freeChunkIndices;
    std::vector<FreeBlock> freeBrickPtrBlocks;
    std::vector<FreeBlock> freeBrickDataBlocks;
    std::vector<FreeBlock> freeBrickOccBlocks;
    std::vector<FreeBlock> freeSuperCellBlocks;

    // Quality management
    QualityLevel qualityLevel = QualityLevel::Auto;
    QualityConfig qualityCfg{};
    AdaptiveQualityManager adaptiveQuality;
    bool isIntegrated = false;

    // Frame timing for adaptive quality
    double lastFrameTime = 0.0;
    double frameTimeAccum = 0.0;
    int frameTimeCount = 0;

    void cleanupSwapchain() {
		for (auto fb : framebuffers) vkDestroyFramebuffer(device, fb, nullptr);
		for (auto v : swapViews) vkDestroyImageView(device, v, nullptr);
		if (swapchain) vkDestroySwapchainKHR(device, swapchain, nullptr);

		destroyImage(device, rtColor);
		destroyImage(device, rtFinal);
		destroyImage(device, gbuf);
		destroyImage(device, aoA);
		destroyImage(device, aoB);
    }

    void recreateSwapchain() {
		int width = 0, height = 0;
		glfwGetFramebufferSize(window, &width, &height);

        while (width == 0 || height == 0) {
            glfwGetFramebufferSize(window, &width, &height);
            glfwWaitEvents();
		}

		vkDeviceWaitIdle(device);

		cleanupSwapchain();

		createSwapchain();
		createRtResources();
		createFramebuffers();
		createDescriptors();
    }

    void initWindow() {
        if (!glfwInit()) throw std::runtime_error("glfwInit failed");
        glfwWindowHint(GLFW_CLIENT_API, GLFW_NO_API);
        window = glfwCreateWindow(winW, winH, "Vulkan Brickmap Raytracer", nullptr, nullptr);
        if (!window) throw std::runtime_error("glfwCreateWindow failed");
        glfwSetWindowUserPointer(window, this);
        glfwSetInputMode(window, GLFW_CURSOR, GLFW_CURSOR_DISABLED);
        fpsLast = glfwGetTime();
    }

    void initVulkan() {
        createInstance();
        createSurface();
        pickPhysicalDevice();
        createDevice();
        createCommandPoolAndBuffers();
        createUploadStaging();
        createBrickmapBuffers();
        createUBO();
        createSwapchain();
        createRenderPass();
        createRtResources();
        createPerlinTexture3D();
        initProceduralStructures();
        createDescriptors();
        createPipelines();
        createFramebuffers();
        createSyncObjects();
    }

    // CLI call: greybound --voxelize input.obj output.vxm --res 128 --mat 3 --solid
    void initProceduralStructures() {

        const int rock = chunkMgr.spawner.tryLoadModel("rock", "assets/rock.vxm");
        if (rock >= 0) {
            VoxelSpawnRule r;
            r.cellSize = 96;
            r.probability = 0.08f;
            r.followTerrain = true;
            r.yOffset = 0;
            r.overwrite = true;
            chunkMgr.spawner.addRule("rock", r);
        }
    }

    void mainLoop() {
        while (!glfwWindowShouldClose(window)) {
            glfwPollEvents();
            updateCamera();
            drawFrame();
        }
        vkDeviceWaitIdle(device);
    }

    void cleanup() {
        vkDeviceWaitIdle(device);

		cleanupSwapchain();

        destroyBuffer(device, uploadStaging);
        destroyBuffer(device, uboBuf);
        destroyBuffer(device, brickPtrBuf);
        destroyBuffer(device, brickDataBuf);
        destroyBuffer(device, brickOccBuf);
        destroyBuffer(device, superCellBuf);
        destroyBuffer(device, chunkBuf);
        destroyBuffer(device, chunkHashBuf);

        if (rtSampler) vkDestroySampler(device, rtSampler, nullptr);
        if (perlinSampler) vkDestroySampler(device, perlinSampler, nullptr);
        destroyImage(device, perlinTex);
        destroyImage(device, rtColor);
        destroyImage(device, rtFinal);
        destroyImage(device, gbuf);
        destroyImage(device, aoA);
        destroyImage(device, aoB);

        if (ssaoGenPipe) vkDestroyPipeline(device, ssaoGenPipe, nullptr);
        if (ssaoBlurPipe) vkDestroyPipeline(device, ssaoBlurPipe, nullptr);
        if (ssaoCombinePipe) vkDestroyPipeline(device, ssaoCombinePipe, nullptr);
        if (postPipeLayout) vkDestroyPipelineLayout(device, postPipeLayout, nullptr);
        if (postSetLayout) vkDestroyDescriptorSetLayout(device, postSetLayout, nullptr);

        for (auto fb : framebuffers) vkDestroyFramebuffer(device, fb, nullptr);
        if (gfxPipe) vkDestroyPipeline(device, gfxPipe, nullptr);
        if (gfxPipeLayout) vkDestroyPipelineLayout(device, gfxPipeLayout, nullptr);
        if (rtPipe) vkDestroyPipeline(device, rtPipe, nullptr);
        if (computePipeLayout) vkDestroyPipelineLayout(device, computePipeLayout, nullptr);

        if (descPool) vkDestroyDescriptorPool(device, descPool, nullptr);
        if (computeSetLayout) vkDestroyDescriptorSetLayout(device, computeSetLayout, nullptr);
        if (gfxSetLayout) vkDestroyDescriptorSetLayout(device, gfxSetLayout, nullptr);

        if (renderPass) vkDestroyRenderPass(device, renderPass, nullptr);

        for (auto v : swapViews) vkDestroyImageView(device, v, nullptr);
        if (swapchain) vkDestroySwapchainKHR(device, swapchain, nullptr);

        for (int i = 0; i < FRAMES_IN_FLIGHT; i++) {
            if (imageAvail[i]) vkDestroySemaphore(device, imageAvail[i], nullptr);
            if (renderFinish[i]) vkDestroySemaphore(device, renderFinish[i], nullptr);
            if (transferComplete[i]) vkDestroySemaphore(device, transferComplete[i], nullptr);
            if (inFlight[i]) vkDestroyFence(device, inFlight[i], nullptr);
            if (transferFence[i]) vkDestroyFence(device, transferFence[i], nullptr);
        }

        if (transferCmdPool) vkDestroyCommandPool(device, transferCmdPool, nullptr);
        if (cmdPool) vkDestroyCommandPool(device, cmdPool, nullptr);
        if (device) vkDestroyDevice(device, nullptr);
        if (surface) vkDestroySurfaceKHR(instance, surface, nullptr);
        if (instance) vkDestroyInstance(instance, nullptr);

        glfwDestroyWindow(window);
        glfwTerminate();
    }

    void createInstance() {
        VkApplicationInfo ai{ VK_STRUCTURE_TYPE_APPLICATION_INFO };
        ai.pApplicationName = "Brickmap Raytracer";
        ai.apiVersion = VK_API_VERSION_1_2;

        uint32_t extCount = 0;
        const char** exts = glfwGetRequiredInstanceExtensions(&extCount);

        VkInstanceCreateInfo ci{ VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO };
        ci.pApplicationInfo = &ai;
        ci.enabledExtensionCount = extCount;
        ci.ppEnabledExtensionNames = exts;
        VK_CHECK(vkCreateInstance(&ci, nullptr, &instance));
    }

    void createSurface() {
        VK_CHECK(glfwCreateWindowSurface(instance, window, nullptr, &surface));
    }

    void pickPhysicalDevice() {
        uint32_t count = 0;
        vkEnumeratePhysicalDevices(instance, &count, nullptr);
        std::vector<VkPhysicalDevice> devs(count);
        vkEnumeratePhysicalDevices(instance, &count, devs.data());

        // Prefer discrete GPUs, but accept integrated
        VkPhysicalDevice discreteChoice = VK_NULL_HANDLE;
        VkPhysicalDevice integratedChoice = VK_NULL_HANDLE;

        for (auto d : devs) {
            auto q = findQueueFamilies(d, surface);
            if (!q.complete()) continue;

            uint32_t fmtCount = 0, pmCount = 0;
            vkGetPhysicalDeviceSurfaceFormatsKHR(d, surface, &fmtCount, nullptr);
            vkGetPhysicalDeviceSurfacePresentModesKHR(d, surface, &pmCount, nullptr);
            if (fmtCount == 0 || pmCount == 0) continue;

            VkPhysicalDeviceProperties props{};
            vkGetPhysicalDeviceProperties(d, &props);

            if (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU && !discreteChoice) {
                discreteChoice = d;
            }
            else if (!integratedChoice) {
                integratedChoice = d;
            }
        }

        // Use discrete if available, otherwise integrated
        phys = discreteChoice ? discreteChoice : integratedChoice;
        if (!phys) throw std::runtime_error("No suitable GPU found");

        // Detect GPU type and set initial quality
        isIntegrated = isIntegratedGPU(phys);
        qualityLevel = detectInitialQuality(phys);
        qualityCfg = getQualityPreset(qualityLevel, isIntegrated);

        std::cout << "GPU: " << getGPUInfo(phys) << "\n";
        std::cout << "Initial quality: " << (qualityLevel == QualityLevel::Low ? "Low" :
            qualityLevel == QualityLevel::Medium ? "Medium" : "High") << "\n";

        // Apply quality config
        applyQualityConfig();

        auto q = findQueueFamilies(phys, surface);
        graphicsFamily = *q.graphics;
        presentFamily = *q.present;
        computeFamily = *q.compute;

        for (auto d : devs) {
            auto q = findQueueFamilies(d, surface);
            if (!q.complete()) continue;

            uint32_t fmtCount = 0, pmCount = 0;
            vkGetPhysicalDeviceSurfaceFormatsKHR(d, surface, &fmtCount, nullptr);
            vkGetPhysicalDeviceSurfacePresentModesKHR(d, surface, &pmCount, nullptr);
            if (fmtCount == 0 || pmCount == 0) continue;

            graphicsFamily = *q.graphics;
            presentFamily = *q.present;
            computeFamily = *q.compute;

            uint32_t qCount = 0;
            vkGetPhysicalDeviceQueueFamilyProperties(d, &qCount, nullptr);
            std::vector<VkQueueFamilyProperties> props(qCount);
            vkGetPhysicalDeviceQueueFamilyProperties(d, &qCount, props.data());

            transferFamily = graphicsFamily;  // fallback
            for (uint32_t i = 0; i < qCount; i++) {
                if ((props[i].queueFlags & VK_QUEUE_TRANSFER_BIT) &&
                    !(props[i].queueFlags & VK_QUEUE_GRAPHICS_BIT) &&
                    i != graphicsFamily) {
                    transferFamily = i;
                    hasAsyncTransfer = true;
                    break;
                }
            }

            if (props[graphicsFamily].queueFlags & VK_QUEUE_COMPUTE_BIT) {
                computeFamily = graphicsFamily;
            }

            return;
        }
        throw std::runtime_error("No suitable GPU found");
    }

    void applyQualityConfig() {
        renderScale = qualityCfg.renderScale;
        maxTraceDist = qualityCfg.maxTraceDistance;
        chunkRadius = qualityCfg.chunkRadius;
        chunkRadiusY = qualityCfg.chunkRadiusY;
        uploadsPerFrameLimit = qualityCfg.uploadsPerFrame;
        unloadsPerFrameLimit = qualityCfg.unloadsPerFrame;
        maxChunkDdaSteps = qualityCfg.maxChunkDdaSteps;
        hashMaxProbes = qualityCfg.hashMaxProbes;
        ssaoStrength = qualityCfg.ssaoEnabled ? qualityCfg.ssaoStrength : 0.0f;
        ssaoRadius = qualityCfg.ssaoRadius;

        // Update buffer sizes for low-memory situations
        if (isIntegrated) {
            uploadStagingCapacity = (VkDeviceSize)qualityCfg.stagingBufferMB * 1024 * 1024;
            maxBrickPtrSize = (VkDeviceSize)qualityCfg.maxBrickPtrMB * 1024 * 1024;
            maxBrickDataSize = (VkDeviceSize)qualityCfg.maxBrickDataMB * 1024 * 1024;
            maxChunkCount = qualityCfg.maxChunks;
        }
    }

    void createDevice() {
        float prio = 1.f;
        std::vector<uint32_t> unique = { graphicsFamily, presentFamily, computeFamily, transferFamily };
        std::sort(unique.begin(), unique.end());
        unique.erase(std::unique(unique.begin(), unique.end()), unique.end());

        std::vector<VkDeviceQueueCreateInfo> qci;
        for (auto fam : unique) {
            VkDeviceQueueCreateInfo qi{ VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO };
            qi.queueFamilyIndex = fam;
            qi.queueCount = 1;
            qi.pQueuePriorities = &prio;
            qci.push_back(qi);
        }

        const char* exts[] = { VK_KHR_SWAPCHAIN_EXTENSION_NAME };
        VkPhysicalDeviceFeatures feats{};
        VkDeviceCreateInfo di{ VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO };
        di.queueCreateInfoCount = (uint32_t)qci.size();
        di.pQueueCreateInfos = qci.data();
        di.enabledExtensionCount = 1;
        di.ppEnabledExtensionNames = exts;
        di.pEnabledFeatures = &feats;

        VK_CHECK(vkCreateDevice(phys, &di, nullptr, &device));
        vkGetDeviceQueue(device, graphicsFamily, 0, &graphicsQ);
        vkGetDeviceQueue(device, presentFamily, 0, &presentQ);
        vkGetDeviceQueue(device, computeFamily, 0, &computeQ);
        vkGetDeviceQueue(device, transferFamily, 0, &transferQ);
    }

    void createCommandPoolAndBuffers() {
        // Graphics command pool
        VkCommandPoolCreateInfo pi{ VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO };
        pi.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        pi.queueFamilyIndex = graphicsFamily;
        VK_CHECK(vkCreateCommandPool(device, &pi, nullptr, &cmdPool));

        VkCommandBufferAllocateInfo ai{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO };
        ai.commandPool = cmdPool;
        ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        ai.commandBufferCount = FRAMES_IN_FLIGHT;
        VK_CHECK(vkAllocateCommandBuffers(device, &ai, cmdBuf.data()));

        // Transfer command pool (use separate pool if async transfer available)
        VkCommandPoolCreateInfo tpi{ VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO };
        tpi.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        tpi.queueFamilyIndex = transferFamily;
        VK_CHECK(vkCreateCommandPool(device, &tpi, nullptr, &transferCmdPool));

        VkCommandBufferAllocateInfo tai{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO };
        tai.commandPool = transferCmdPool;
        tai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        tai.commandBufferCount = FRAMES_IN_FLIGHT;
        VK_CHECK(vkAllocateCommandBuffers(device, &tai, transferCmdBuf.data()));
    }

    void createUploadStaging() {
        VkPhysicalDeviceProperties props{};
        vkGetPhysicalDeviceProperties(phys, &props);
        uploadAlign = std::max<VkDeviceSize>(4, props.limits.optimalBufferCopyOffsetAlignment);
        uploadSlotSize = uploadStagingCapacity / FRAMES_IN_FLIGHT;
        uploadSlotSize = (uploadSlotSize + (uploadAlign - 1)) & ~(uploadAlign - 1);

        uploadStaging = createBuffer(device, phys,
            uploadSlotSize * FRAMES_IN_FLIGHT,
            VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        VK_CHECK(vkMapMemory(device, uploadStaging.mem, 0, VK_WHOLE_SIZE, 0, &uploadStagingMapped));
    }

    void createBrickmapBuffers() {
        uint32_t fams[2] = { graphicsFamily, transferFamily };
        VkSharingMode sm = (hasAsyncTransfer && transferFamily != graphicsFamily)
            ? VK_SHARING_MODE_CONCURRENT
            : VK_SHARING_MODE_EXCLUSIVE;
        uint32_t famCount = (sm == VK_SHARING_MODE_CONCURRENT) ? 2u : 0u;
        const uint32_t* famPtr = (sm == VK_SHARING_MODE_CONCURRENT) ? fams : nullptr;

        brickPtrBuf = createBuffer(device, phys, maxBrickPtrSize,
            VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
            sm, famCount, famPtr);

        brickDataBuf = createBuffer(device, phys, maxBrickDataSize,
            VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
            sm, famCount, famPtr);

        brickOccBuf = createBuffer(device, phys, maxBrickOccSize,
            VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
            sm, famCount, famPtr);

        superCellBuf = createBuffer(device, phys, maxSuperCellSize,
            VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
            sm, famCount, famPtr);

        chunkBuf = createBuffer(device, phys, maxChunkCount * sizeof(ChunkGPU),
            VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
            sm, famCount, famPtr);

        hashSizePow2 = nextPow2_u32((uint32_t)maxChunkCount * 4u);
        chunkHash.assign(hashSizePow2, glm::ivec4(0, 0, 0, -1));
        VkDeviceSize hashBytes = hashSizePow2 * sizeof(glm::ivec4);

        chunkHashBuf = createBuffer(device, phys, hashBytes,
            VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
            sm, famCount, famPtr);

        // Upload initial empty hash table
        Buffer staging = createBuffer(device, phys, hashBytes,
            VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        void* map;
        vkMapMemory(device, staging.mem, 0, hashBytes, 0, &map);
        memcpy(map, chunkHash.data(), hashBytes);
        vkUnmapMemory(device, staging.mem);

        VkCommandBuffer cb = beginSingleTimeCommands();
        VkBufferCopy cp{}; cp.size = hashBytes;
        vkCmdCopyBuffer(cb, staging.buf, chunkHashBuf.buf, 1, &cp);
        endSingleTimeCommands(cb);
        destroyBuffer(device, staging);

        chunkMgr.chunkSize = chunkSize;
        chunkMgr.renderRadius = chunkRadius;
        chunkMgr.verticalRadius = chunkRadiusY;
        chunkMgr.maxActiveChunks = (int)maxChunkCount;
    }

    VkCommandBuffer beginSingleTimeCommands() {
        VkCommandBufferAllocateInfo ai{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO };
        ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        ai.commandPool = cmdPool;
        ai.commandBufferCount = 1;
        VkCommandBuffer cb;
        vkAllocateCommandBuffers(device, &ai, &cb);
        VkCommandBufferBeginInfo bi{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        vkBeginCommandBuffer(cb, &bi);
        return cb;
    }

    void endSingleTimeCommands(VkCommandBuffer cb) {
        vkEndCommandBuffer(cb);
        VkSubmitInfo si{ VK_STRUCTURE_TYPE_SUBMIT_INFO };
        si.commandBufferCount = 1;
        si.pCommandBuffers = &cb;
        vkQueueSubmit(graphicsQ, 1, &si, VK_NULL_HANDLE);
        vkQueueWaitIdle(graphicsQ);
        vkFreeCommandBuffers(device, cmdPool, 1, &cb);
    }

    void createUBO() {
        VkPhysicalDeviceProperties props{};
        vkGetPhysicalDeviceProperties(phys, &props);

        VkDeviceSize align = std::max<VkDeviceSize>(props.limits.minUniformBufferOffsetAlignment, 16);
        uboStride = (sizeof(UBOData) + (align - 1)) & ~(align - 1);

        uboBuf = createBuffer(device, phys, uboStride * FRAMES_IN_FLIGHT,
            VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);

        VK_CHECK(vkMapMemory(device, uboBuf.mem, 0, VK_WHOLE_SIZE, 0, &uboMapped));
    }


    void createSwapchain() {
        VkSurfaceCapabilitiesKHR caps{};
        vkGetPhysicalDeviceSurfaceCapabilitiesKHR(phys, surface, &caps);

        uint32_t fmtCount = 0;
        vkGetPhysicalDeviceSurfaceFormatsKHR(phys, surface, &fmtCount, nullptr);
        std::vector<VkSurfaceFormatKHR> fmts(fmtCount);
        vkGetPhysicalDeviceSurfaceFormatsKHR(phys, surface, &fmtCount, fmts.data());

        VkSurfaceFormatKHR chosen = fmts[0];
        for (auto f : fmts) {
            if (f.format == VK_FORMAT_B8G8R8A8_SRGB && f.colorSpace == VK_COLOR_SPACE_SRGB_NONLINEAR_KHR) {
                chosen = f;
                break;
            }
        }
        swapFormat = chosen.format;

        VkExtent2D extent = caps.currentExtent;
        if (extent.width == 0xFFFFFFFF) {
            extent.width = (uint32_t)winW;
            extent.height = (uint32_t)winH;
        }
        swapExtent = extent;

        uint32_t pmCount = 0;
        vkGetPhysicalDeviceSurfacePresentModesKHR(phys, surface, &pmCount, nullptr);
        std::vector<VkPresentModeKHR> pms(pmCount);
        vkGetPhysicalDeviceSurfacePresentModesKHR(phys, surface, &pmCount, pms.data());

        VkPresentModeKHR pm = VK_PRESENT_MODE_FIFO_KHR;
        for (auto m : pms) if (m == VK_PRESENT_MODE_MAILBOX_KHR) pm = m;

        uint32_t imageCount = std::min(caps.minImageCount + 1, caps.maxImageCount ? caps.maxImageCount : caps.minImageCount + 1);

        VkSwapchainCreateInfoKHR ci{ VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR };
        ci.surface = surface;
        ci.minImageCount = imageCount;
        ci.imageFormat = swapFormat;
        ci.imageColorSpace = chosen.colorSpace;
        ci.imageExtent = swapExtent;
        ci.imageArrayLayers = 1;
        ci.imageUsage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
        if (graphicsFamily != presentFamily) {
            uint32_t indices[] = { graphicsFamily, presentFamily };
            ci.imageSharingMode = VK_SHARING_MODE_CONCURRENT;
            ci.queueFamilyIndexCount = 2;
            ci.pQueueFamilyIndices = indices;
        }
        else {
            ci.imageSharingMode = VK_SHARING_MODE_EXCLUSIVE;
            ci.queueFamilyIndexCount = 0;
            ci.pQueueFamilyIndices = nullptr;
        }
        ci.preTransform = caps.currentTransform;
        ci.compositeAlpha = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR;
        ci.presentMode = pm;
        ci.clipped = VK_TRUE;

        VK_CHECK(vkCreateSwapchainKHR(device, &ci, nullptr, &swapchain));

        uint32_t scCount = 0;
        vkGetSwapchainImagesKHR(device, swapchain, &scCount, nullptr);
        swapImages.resize(scCount);
        vkGetSwapchainImagesKHR(device, swapchain, &scCount, swapImages.data());

        swapViews.resize(scCount);
        for (size_t i = 0; i < swapImages.size(); i++) {
            VkImageViewCreateInfo vi{ VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO };
            vi.image = swapImages[i];
            vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
            vi.format = swapFormat;
            vi.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
            vi.subresourceRange.levelCount = 1;
            vi.subresourceRange.layerCount = 1;
            VK_CHECK(vkCreateImageView(device, &vi, nullptr, &swapViews[i]));
        }
    }

    void createRenderPass() {
        VkAttachmentDescription color{};
        color.format = swapFormat;
        color.samples = VK_SAMPLE_COUNT_1_BIT;
        color.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        color.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        color.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        color.finalLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;

        VkAttachmentReference colorRef{ 0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL };

        VkSubpassDescription sub{};
        sub.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
        sub.colorAttachmentCount = 1;
        sub.pColorAttachments = &colorRef;

        VkSubpassDependency dep{};
        dep.srcSubpass = VK_SUBPASS_EXTERNAL;
        dep.dstSubpass = 0;
        dep.srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
        dep.dstStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
        dep.dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;

        VkRenderPassCreateInfo rp{ VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO };
        rp.attachmentCount = 1;
        rp.pAttachments = &color;
        rp.subpassCount = 1;
        rp.pSubpasses = &sub;
        rp.dependencyCount = 1;
        rp.pDependencies = &dep;
        VK_CHECK(vkCreateRenderPass(device, &rp, nullptr, &renderPass));
    }

    void createRtResources() {
        rtW = ((uint32_t)std::lround((double)swapExtent.width * (double)renderScale) + 7u) & ~7u;
        rtH = ((uint32_t)std::lround((double)swapExtent.height * (double)renderScale) + 7u) & ~7u;
        rtW = std::max(8u, rtW);
        rtH = std::max(8u, rtH);

        rtColor = createImage2D(device, phys, rtW, rtH, VK_FORMAT_R8G8B8A8_UNORM,
            VK_IMAGE_USAGE_STORAGE_BIT, VK_IMAGE_ASPECT_COLOR_BIT);
        rtFinal = createImage2D(device, phys, rtW, rtH, VK_FORMAT_R8G8B8A8_UNORM,
            VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, VK_IMAGE_ASPECT_COLOR_BIT);
        gbuf = createImage2D(device, phys, rtW, rtH, VK_FORMAT_R16G16B16A16_SFLOAT,
            VK_IMAGE_USAGE_STORAGE_BIT, VK_IMAGE_ASPECT_COLOR_BIT);
        aoA = createImage2D(device, phys, rtW, rtH, VK_FORMAT_R16_SFLOAT,
            VK_IMAGE_USAGE_STORAGE_BIT, VK_IMAGE_ASPECT_COLOR_BIT);
        aoB = createImage2D(device, phys, rtW, rtH, VK_FORMAT_R16_SFLOAT,
            VK_IMAGE_USAGE_STORAGE_BIT, VK_IMAGE_ASPECT_COLOR_BIT);

        VkSamplerCreateInfo si{ VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO };
        si.magFilter = VK_FILTER_NEAREST;
        si.minFilter = VK_FILTER_NEAREST;
        si.addressModeU = si.addressModeV = si.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        VK_CHECK(vkCreateSampler(device, &si, nullptr, &rtSampler));
    }


    void createPerlinTexture3D() {
        // A small (32^3) tileable 3D Perlin noise texture.
        const uint32_t TEX = 32;
        const int PERIOD = 8;
        const int MASK = PERIOD - 1;

        auto makePerm = [&](uint32_t seed) {
            std::vector<int> perm(PERIOD);
            for (int i = 0; i < PERIOD; ++i) perm[i] = i;
            std::mt19937 rng(seed);
            std::shuffle(perm.begin(), perm.end(), rng);

            std::vector<int> p(PERIOD * 2);
            for (int i = 0; i < PERIOD * 2; ++i) p[i] = perm[i & MASK];
            return p;
        };

        static const glm::vec3 grads[12] = {
            { 1, 1, 0 }, { -1, 1, 0 }, { 1, -1, 0 }, { -1, -1, 0 },
            { 1, 0, 1 }, { -1, 0, 1 }, { 1, 0, -1 }, { -1, 0, -1 },
            { 0, 1, 1 }, { 0, -1, 1 }, { 0, 1, -1 }, { 0, -1, -1 }
        };

        auto fade = [](float t) {
            return t * t * t * (t * (t * 6.f - 15.f) + 10.f);
        };
        auto lerp = [](float a, float b, float t) { return a + (b - a) * t; };

        auto gradDot = [&](int h, float x, float y, float z) {
            const glm::vec3& g = grads[h % 12];
            return g.x * x + g.y * y + g.z * z;
        };

        auto perlin = [&](float x, float y, float z, const std::vector<int>& p) {
            int X0 = (int)std::floor(x) & MASK;
            int Y0 = (int)std::floor(y) & MASK;
            int Z0 = (int)std::floor(z) & MASK;
            int X1 = (X0 + 1) & MASK;
            int Y1 = (Y0 + 1) & MASK;
            int Z1 = (Z0 + 1) & MASK;

            float fx = x - std::floor(x);
            float fy = y - std::floor(y);
            float fz = z - std::floor(z);

            float u = fade(fx);
            float v = fade(fy);
            float w = fade(fz);

            int A  = p[X0] + Y0;
            int AA = p[A]  + Z0;
            int AB = p[A]  + Z1;
            int B  = p[X1] + Y0;
            int BA = p[B]  + Z0;
            int BB = p[B]  + Z1;

            int A2  = p[X0] + Y1;
            int AA2 = p[A2] + Z0;
            int AB2 = p[A2] + Z1;
            int B2  = p[X1] + Y1;
            int BA2 = p[B2] + Z0;
            int BB2 = p[B2] + Z1;

            float x1 = lerp(gradDot(p[AA],  fx,  fy,  fz),  gradDot(p[BA],  fx - 1, fy,  fz),  u);
            float x2 = lerp(gradDot(p[AA2], fx,  fy - 1, fz), gradDot(p[BA2], fx - 1, fy - 1, fz), u);
            float y1 = lerp(x1, x2, v);

            float x3 = lerp(gradDot(p[AB],  fx,  fy,  fz - 1),  gradDot(p[BB],  fx - 1, fy,  fz - 1),  u);
            float x4 = lerp(gradDot(p[AB2], fx,  fy - 1, fz - 1), gradDot(p[BB2], fx - 1, fy - 1, fz - 1), u);
            float y2 = lerp(x3, x4, v);

            return lerp(y1, y2, w); // ~[-1,1]
        };

        const auto p0 = makePerm(1337u);
        const auto p1 = makePerm(7331u);
        const auto p2 = makePerm(9001u);

        std::vector<uint8_t> vox(TEX * TEX * TEX * 4);

        auto toU8 = [](float v) -> uint8_t {
            v = v * 0.5f + 0.5f;
            v = std::min(1.0f, std::max(0.0f, v));
            return (uint8_t)std::lround(v * 255.0f);
        };

        for (uint32_t z = 0; z < TEX; ++z) {
            for (uint32_t y = 0; y < TEX; ++y) {
                for (uint32_t x = 0; x < TEX; ++x) {
                    float fx = (float)x / (float)TEX * (float)PERIOD;
                    float fy = (float)y / (float)TEX * (float)PERIOD;
                    float fz = (float)z / (float)TEX * (float)PERIOD;

                    float n0 = perlin(fx, fy, fz, p0);
                    float n1 = perlin(fx + 3.7f, fy + 9.1f, fz + 1.3f, p1);
                    float n2 = perlin(fx + 7.9f, fy + 2.2f, fz + 6.4f, p2);

                    size_t idx = ((size_t)z * TEX * TEX + (size_t)y * TEX + x) * 4;
                    vox[idx + 0] = toU8(n0);
                    vox[idx + 1] = toU8(n1);
                    vox[idx + 2] = toU8(n2);
                    vox[idx + 3] = 255u;
                }
            }
        }

        // Create GPU image + sampler and upload via staging buffer
        perlinTex = createImage3D(device, phys, TEX, TEX, TEX, VK_FORMAT_R8G8B8A8_UNORM,
            VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
            VK_IMAGE_ASPECT_COLOR_BIT);

        Buffer staging = createBuffer(device, phys, vox.size(),
            VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);

        void* map = nullptr;
        VK_CHECK(vkMapMemory(device, staging.mem, 0, vox.size(), 0, &map));
        memcpy(map, vox.data(), vox.size());
        vkUnmapMemory(device, staging.mem);

        VkCommandBuffer cb = beginSingleTimeCommands();

        cmdTransitionImage(cb, perlinTex.img,
            VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
            0, VK_ACCESS_TRANSFER_WRITE_BIT);

        VkBufferImageCopy region{};
        region.imageSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        region.imageSubresource.mipLevel = 0;
        region.imageSubresource.baseArrayLayer = 0;
        region.imageSubresource.layerCount = 1;
        region.imageExtent = { TEX, TEX, TEX };

        vkCmdCopyBufferToImage(cb, staging.buf, perlinTex.img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);

        cmdTransitionImage(cb, perlinTex.img,
            VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT);

        endSingleTimeCommands(cb);
        destroyBuffer(device, staging);

        VkSamplerCreateInfo si{ VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO };
        si.magFilter = VK_FILTER_LINEAR;
        si.minFilter = VK_FILTER_LINEAR;
        si.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
        si.addressModeU = si.addressModeV = si.addressModeW = VK_SAMPLER_ADDRESS_MODE_REPEAT;
        si.maxLod = 0.0f;
        VK_CHECK(vkCreateSampler(device, &si, nullptr, &perlinSampler));
    }

    void createDescriptors() {
        // Compute set layout with hierarchical buffers
        {
            std::array<VkDescriptorSetLayoutBinding, 10> bs{};
            bs[0] = { 0, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT };
            bs[1] = { 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT };
            bs[2] = { 2, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, 1, VK_SHADER_STAGE_COMPUTE_BIT };
            bs[3] = { 3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT };
            bs[4] = { 4, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT };
            bs[5] = { 5, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT };
            bs[6] = { 6, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT };
            bs[7] = { 7, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT };
            bs[8] = { 8, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT };
            bs[9] = { 9, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT };

            VkDescriptorSetLayoutCreateInfo ci{ VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO };
            ci.bindingCount = 10;
            ci.pBindings = bs.data();
            VK_CHECK(vkCreateDescriptorSetLayout(device, &ci, nullptr, &computeSetLayout));
        }

        // Graphics set layout
        {
            VkDescriptorSetLayoutBinding b0{ 0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT };
            VkDescriptorSetLayoutCreateInfo ci{ VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO };
            ci.bindingCount = 1;
            ci.pBindings = &b0;
            VK_CHECK(vkCreateDescriptorSetLayout(device, &ci, nullptr, &gfxSetLayout));
        }

        // Post set layout
        {
            std::array<VkDescriptorSetLayoutBinding, 6> bs{};
            bs[0] = { 0, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT };
            bs[1] = { 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT };
            bs[2] = { 2, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT };
            bs[3] = { 3, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT };
            bs[4] = { 4, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT };
            bs[5] = { 5, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, 1, VK_SHADER_STAGE_COMPUTE_BIT };

            VkDescriptorSetLayoutCreateInfo ci{ VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO };
            ci.bindingCount = (uint32_t)bs.size();
            ci.pBindings = bs.data();
            VK_CHECK(vkCreateDescriptorSetLayout(device, &ci, nullptr, &postSetLayout));
        }

        // Pool
        std::array<VkDescriptorPoolSize, 4> ps = {{
            { VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 12 },
            { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 12 },
            { VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, 2 },
            { VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 2 }
        }};

        VkDescriptorPoolCreateInfo pi{ VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO };
        pi.maxSets = 3;
        pi.poolSizeCount = (uint32_t)ps.size();
        pi.pPoolSizes = ps.data();
        VK_CHECK(vkCreateDescriptorPool(device, &pi, nullptr, &descPool));

        // Allocate sets
        VkDescriptorSetAllocateInfo ai{ VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO };
        ai.descriptorPool = descPool;
        ai.descriptorSetCount = 1;

        ai.pSetLayouts = &computeSetLayout;
        VK_CHECK(vkAllocateDescriptorSets(device, &ai, &computeSet));

        ai.pSetLayouts = &gfxSetLayout;
        VK_CHECK(vkAllocateDescriptorSets(device, &ai, &gfxSet));

        ai.pSetLayouts = &postSetLayout;
        VK_CHECK(vkAllocateDescriptorSets(device, &ai, &postSet));

        // Update compute set
        VkDescriptorImageInfo outImg{ {}, rtColor.view, VK_IMAGE_LAYOUT_GENERAL };
        VkDescriptorImageInfo gbufImg{ {}, gbuf.view, VK_IMAGE_LAYOUT_GENERAL };
        VkDescriptorImageInfo perlinImg{ perlinSampler, perlinTex.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
        VkDescriptorBufferInfo brickPtrBI{ brickPtrBuf.buf, 0, brickPtrBuf.size };
        VkDescriptorBufferInfo brickDataBI{ brickDataBuf.buf, 0, brickDataBuf.size };
        VkDescriptorBufferInfo brickOccBI{ brickOccBuf.buf, 0, brickOccBuf.size };
        VkDescriptorBufferInfo superCellBI{ superCellBuf.buf, 0, superCellBuf.size };
        VkDescriptorBufferInfo uboBI{ uboBuf.buf, 0, sizeof(UBOData) };
        VkDescriptorBufferInfo chunksBI{ chunkBuf.buf, 0, chunkBuf.size };
        VkDescriptorBufferInfo hashBI{ chunkHashBuf.buf, 0, chunkHashBuf.size };

        std::array<VkWriteDescriptorSet, 10> ws{};
        ws[0] = { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, computeSet, 0, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &outImg };
        ws[1] = { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, computeSet, 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &brickPtrBI };
        ws[2] = { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, computeSet, 2, 0, 1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, nullptr, &uboBI };
        ws[3] = { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, computeSet, 3, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &chunksBI };
        ws[4] = { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, computeSet, 4, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &hashBI };
        ws[5] = { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, computeSet, 5, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &gbufImg };
        ws[6] = { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, computeSet, 6, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &brickDataBI };
        ws[7] = { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, computeSet, 7, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &brickOccBI };
        ws[8] = { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, computeSet, 8, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &superCellBI };
        ws[9] = { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, computeSet, 9, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &perlinImg };
        vkUpdateDescriptorSets(device, (uint32_t)ws.size(), ws.data(), 0, nullptr);

        // Update gfx set
        VkDescriptorImageInfo src{ rtSampler, rtFinal.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
        VkWriteDescriptorSet wg{ VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, gfxSet, 0, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &src };
        vkUpdateDescriptorSets(device, 1, &wg, 0, nullptr);

        // Update post set
        VkDescriptorImageInfo ppColor{ {}, rtColor.view, VK_IMAGE_LAYOUT_GENERAL };
        VkDescriptorImageInfo ppGbuf{ {}, gbuf.view, VK_IMAGE_LAYOUT_GENERAL };
        VkDescriptorImageInfo ppAoA{ {}, aoA.view, VK_IMAGE_LAYOUT_GENERAL };
        VkDescriptorImageInfo ppAoB{ {}, aoB.view, VK_IMAGE_LAYOUT_GENERAL };
        VkDescriptorImageInfo ppFinal{ {}, rtFinal.view, VK_IMAGE_LAYOUT_GENERAL };
        VkDescriptorBufferInfo ppUbo{ uboBuf.buf, 0, sizeof(UBOData) };

        std::array<VkWriteDescriptorSet, 6> pws{};
        pws[0] = { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, postSet, 0, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &ppColor };
        pws[1] = { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, postSet, 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &ppGbuf };
        pws[2] = { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, postSet, 2, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &ppAoA };
        pws[3] = { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, postSet, 3, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &ppAoB };
        pws[4] = { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, postSet, 4, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &ppFinal };
        pws[5] = { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, postSet, 5, 0, 1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, nullptr, &ppUbo };
        vkUpdateDescriptorSets(device, (uint32_t)pws.size(), pws.data(), 0, nullptr);
    }

    void createPipelines() {
        // Compute pipeline layout
        VkPipelineLayoutCreateInfo pli{ VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO };
        pli.setLayoutCount = 1;
        pli.pSetLayouts = &computeSetLayout;
        VK_CHECK(vkCreatePipelineLayout(device, &pli, nullptr, &computePipeLayout));

        // Raytrace pipeline
        {
            auto csCode = readFile("shaders/rt.comp.spv");
            VkShaderModule cs = createShader(device, csCode);

            VkPipelineShaderStageCreateInfo ss{ VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO };
            ss.stage = VK_SHADER_STAGE_COMPUTE_BIT;
            ss.module = cs;
            ss.pName = "main";

            VkComputePipelineCreateInfo ci{ VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO };
            ci.stage = ss;
            ci.layout = computePipeLayout;
            VK_CHECK(vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &ci, nullptr, &rtPipe));
            vkDestroyShaderModule(device, cs, nullptr);
        }

        // Post pipeline layout
        {
            struct BlurPC { glm::ivec4 dirRadius; glm::vec4 params; };
            VkPushConstantRange pcr{ VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(BlurPC) };

            VkPipelineLayoutCreateInfo pli{ VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO };
            pli.setLayoutCount = 1;
            pli.pSetLayouts = &postSetLayout;
            pli.pushConstantRangeCount = 1;
            pli.pPushConstantRanges = &pcr;
            VK_CHECK(vkCreatePipelineLayout(device, &pli, nullptr, &postPipeLayout));

            auto make = [&](const char* path, VkPipeline* out) {
                auto code = readFile(path);
                VkShaderModule cs = createShader(device, code);
                VkPipelineShaderStageCreateInfo ss{ VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO };
                ss.stage = VK_SHADER_STAGE_COMPUTE_BIT;
                ss.module = cs;
                ss.pName = "main";
                VkComputePipelineCreateInfo ci{ VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO };
                ci.stage = ss;
                ci.layout = postPipeLayout;
                VK_CHECK(vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &ci, nullptr, out));
                vkDestroyShaderModule(device, cs, nullptr);
            };

            make("shaders/ssao_gen.comp.spv", &ssaoGenPipe);
            make("shaders/ssao_blur.comp.spv", &ssaoBlurPipe);
            make("shaders/ssao_combine.comp.spv", &ssaoCombinePipe);
        }

        // Graphics pipeline
        {
            auto vsCode = readFile("shaders/blit.vert.spv");
            auto fsCode = readFile("shaders/blit.frag.spv");
            VkShaderModule vs = createShader(device, vsCode);
            VkShaderModule fs = createShader(device, fsCode);

            VkPipelineShaderStageCreateInfo stages[] = {
                { VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_VERTEX_BIT, vs, "main" },
                { VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_FRAGMENT_BIT, fs, "main" }
            };

            VkPushConstantRange pcr{ VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(BlitPush) };
            VkPipelineLayoutCreateInfo pli{ VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO };
            pli.setLayoutCount = 1;
            pli.pSetLayouts = &gfxSetLayout;
            pli.pushConstantRangeCount = 1;
            pli.pPushConstantRanges = &pcr;
            VK_CHECK(vkCreatePipelineLayout(device, &pli, nullptr, &gfxPipeLayout));

            VkPipelineVertexInputStateCreateInfo vi{ VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO };
            VkPipelineInputAssemblyStateCreateInfo ia{ VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO };
            ia.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;

            VkViewport vp{ 0, (float)swapExtent.height, (float)swapExtent.width, -(float)swapExtent.height, 0, 1 };
            VkRect2D sc{ {0,0}, swapExtent };
            VkPipelineViewportStateCreateInfo vsci{ VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO };
            vsci.viewportCount = 1;
            vsci.pViewports = &vp;
            vsci.scissorCount = 1;
            vsci.pScissors = &sc;

            VkPipelineRasterizationStateCreateInfo rs{ VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO };
            rs.polygonMode = VK_POLYGON_MODE_FILL;
            rs.cullMode = VK_CULL_MODE_NONE;
            rs.lineWidth = 1.f;

            VkPipelineMultisampleStateCreateInfo ms{ VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO };
            ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;

            VkPipelineColorBlendAttachmentState cbA{};
            cbA.colorWriteMask = 0xF;
            VkPipelineColorBlendStateCreateInfo cb{ VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO };
            cb.attachmentCount = 1;
            cb.pAttachments = &cbA;

            VkPipelineDepthStencilStateCreateInfo ds{ VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO };

            VkGraphicsPipelineCreateInfo ci{ VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO };
            ci.stageCount = 2;
            ci.pStages = stages;
            ci.pVertexInputState = &vi;
            ci.pInputAssemblyState = &ia;
            ci.pViewportState = &vsci;
            ci.pRasterizationState = &rs;
            ci.pMultisampleState = &ms;
            ci.pDepthStencilState = &ds;
            ci.pColorBlendState = &cb;
            ci.layout = gfxPipeLayout;
            ci.renderPass = renderPass;
            VK_CHECK(vkCreateGraphicsPipelines(device, VK_NULL_HANDLE, 1, &ci, nullptr, &gfxPipe));

            vkDestroyShaderModule(device, vs, nullptr);
            vkDestroyShaderModule(device, fs, nullptr);
        }
    }

    void createFramebuffers() {
        framebuffers.resize(swapViews.size());
        for (size_t i = 0; i < swapViews.size(); i++) {
            VkFramebufferCreateInfo fi{ VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO };
            fi.renderPass = renderPass;
            fi.attachmentCount = 1;
            fi.pAttachments = &swapViews[i];
            fi.width = swapExtent.width;
            fi.height = swapExtent.height;
            fi.layers = 1;
            VK_CHECK(vkCreateFramebuffer(device, &fi, nullptr, &framebuffers[i]));
        }
    }

    void createSyncObjects() {
        VkSemaphoreCreateInfo si{ VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO };
        VkFenceCreateInfo fi{ VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
        fi.flags = VK_FENCE_CREATE_SIGNALED_BIT;

        for (int i = 0; i < FRAMES_IN_FLIGHT; i++) {
            VK_CHECK(vkCreateSemaphore(device, &si, nullptr, &imageAvail[i]));
            VK_CHECK(vkCreateSemaphore(device, &si, nullptr, &renderFinish[i]));
            VK_CHECK(vkCreateSemaphore(device, &si, nullptr, &transferComplete[i]));
            VK_CHECK(vkCreateFence(device, &fi, nullptr, &inFlight[i]));
            VK_CHECK(vkCreateFence(device, &fi, nullptr, &transferFence[i]));
        }
    }

    void updateCamera() {
        static double lastTime = glfwGetTime();
        double now = glfwGetTime();
        float dt = float(now - lastTime);
        lastTime = now;

        double mx, my;
        glfwGetCursorPos(window, &mx, &my);
        if (firstMouse) { lastX = mx; lastY = my; firstMouse = false; }
        float dx = float(mx - lastX);
        float dy = float(my - lastY);
        lastX = mx; lastY = my;

        float sens = 0.10f;
        yaw += dx * sens;
        pitch -= dy * sens;
        pitch = std::clamp(pitch, -89.f, 89.f);

        glm::vec3 front;
        front.x = std::cos(glm::radians(yaw)) * std::cos(glm::radians(pitch));
        front.y = std::sin(glm::radians(pitch));
        front.z = std::sin(glm::radians(yaw)) * std::cos(glm::radians(pitch));
        front = glm::normalize(front);
        glm::vec3 right = glm::normalize(glm::cross(front, glm::vec3(0, 1, 0)));
        glm::vec3 up = glm::normalize(glm::cross(right, front));

        float speed = (glfwGetKey(window, GLFW_KEY_LEFT_SHIFT) == GLFW_PRESS) ? 25.f : 12.5f;
        if (glfwGetKey(window, GLFW_KEY_W) == GLFW_PRESS) camPos += front * (speed * dt);
        if (glfwGetKey(window, GLFW_KEY_S) == GLFW_PRESS) camPos -= front * (speed * dt);
        if (glfwGetKey(window, GLFW_KEY_A) == GLFW_PRESS) camPos -= right * (speed * dt);
        if (glfwGetKey(window, GLFW_KEY_D) == GLFW_PRESS) camPos += right * (speed * dt);
        if (glfwGetKey(window, GLFW_KEY_Q) == GLFW_PRESS) camPos -= up * (speed * dt);
        if (glfwGetKey(window, GLFW_KEY_E) == GLFW_PRESS) camPos += up * (speed * dt);

        if (dt > 0.0f) {
            camVel = (camPos - prevCamPos) / dt;
            camSpeed = glm::length(camVel);
        }
        prevCamPos = camPos;

        static bool f1Pressed = false;
        if (glfwGetKey(window, GLFW_KEY_F1) == GLFW_PRESS && !f1Pressed) {
            f1Pressed = true;
            qualityLevel = static_cast<QualityLevel>((static_cast<int>(qualityLevel) + 1) % 3);
            qualityCfg = getQualityPreset(qualityLevel, isIntegrated);
            applyQualityConfig();
            std::cout << "Quality: " << (qualityLevel == QualityLevel::Low ? "Low" :
                qualityLevel == QualityLevel::Medium ? "Medium" : "High") << "\n";
        }
        if (glfwGetKey(window, GLFW_KEY_F1) == GLFW_RELEASE) f1Pressed = false;

        static bool f2Pressed = false;
        if (glfwGetKey(window, GLFW_KEY_F2) == GLFW_PRESS && !f2Pressed) {
            f2Pressed = true;
            adaptiveQuality.setEnabled(!adaptiveQuality.isEnabled());
            std::cout << "Adaptive quality: " << (adaptiveQuality.isEnabled() ? "ON" : "OFF") << "\n";
        }
        if (glfwGetKey(window, GLFW_KEY_F2) == GLFW_RELEASE) f2Pressed = false;
    }

    void writeUBO() {
        float aspect = float(swapExtent.width) / float(swapExtent.height);

        glm::vec3 front;
        front.x = std::cos(glm::radians(yaw)) * std::cos(glm::radians(pitch));
        front.y = std::sin(glm::radians(pitch));
        front.z = std::sin(glm::radians(yaw)) * std::cos(glm::radians(pitch));
        front = glm::normalize(front);

        glm::mat4 view = glm::lookAt(camPos, camPos + front, glm::vec3(0, 1, 0));
        glm::mat4 proj = glm::perspective(glm::radians(fov), aspect, 0.1f, 500.0f);
        glm::mat4 invVP = glm::inverse(proj * view);

        auto now = std::chrono::steady_clock::now();
        float t = std::chrono::duration<float>(now - t0).count();

        glm::vec3 normalizedLightDir = glm::normalize(lightDir);
        const float EPS = 1e-8f;
        glm::vec3 s = glm::sign(normalizedLightDir);
        s = glm::mix(glm::vec3(1.0f), s, glm::notEqual(s, glm::vec3(0.0f)));
        glm::vec3 ad = glm::abs(normalizedLightDir);
        glm::vec3 safeD = glm::mix(normalizedLightDir, EPS * s, glm::lessThan(ad, glm::vec3(EPS)));
        glm::vec3 lightInvDir = 1.0f / safeD;
        glm::ivec3 lightStep = glm::ivec3(s);
        glm::vec3 lightTDelta = float(chunkSize) * glm::abs(lightInvDir);

        UBOData u{};
        u.viewProj = proj * view;
        u.invViewProj = invVP;
        u.camPos = camPos;
        u.chunkParams = glm::ivec4((int)chunkTable.size(), chunkSize, maxChunkDdaSteps, BRICK_SIZE);
        float shadowDist = (qualityLevel == QualityLevel::Low) ? 150.0f :
            (qualityLevel == QualityLevel::Medium) ? 300.0f : 500.0f;
        u.traceParams = glm::vec4(maxTraceDist, t, ssaoStrength, shadowDist);
        u.hashParams = glm::ivec4((int)hashSizePow2, hashMaxProbes, (int)qualityLevel, 0);
        u.lightDir = normalizedLightDir;
        u.lightInvDir = lightInvDir;
        u.lightStep = lightStep;
        u.lightTDelta = lightTDelta;

        std::memcpy(static_cast<char*>(uboMapped) + (VkDeviceSize)frameIndex * uboStride, &u, sizeof(u));

    }

    void beginUploadFrame() {
        copyToBrickPtr.clear();
        copyToBrickData.clear();
        copyToBrickOcc.clear();
        copyToSuperCell.clear();
        copyToChunk.clear();
        copyToHash.clear();

        uploadBase = (VkDeviceSize)frameIndex * uploadSlotSize;
        uploadOffset = 0;

        copyToBrickPtr.reserve(64);
        copyToBrickData.reserve(64);
        copyToBrickOcc.reserve(64);
        copyToSuperCell.reserve(64);
        copyToChunk.reserve(64);
        copyToHash.reserve(32);
    }

    static inline uint8_t brickAt(const uint8_t* b, int x, int y, int z) {
        return b[(z << 6) | (y << 3) | x];
    }
    static inline void brickSet(uint8_t* b, int x, int y, int z, uint8_t m) {
        b[(z << 6) | (y << 3) | x] = m;
    }

    void buildGrassInfoForChunk(const glm::ivec3& coord, int chunkIdx, const BrickmapChunk& bm) {
        // Scan brick data for tall grass material and cache per-brick baselines for wind updates.
        GrassChunkInfo gci;
        gci.coord = coord;
        gci.chunkIdx = chunkIdx;
        gci.bricksPerAxis = bm.bricksPerAxis;
        gci.dataBase = chunkTable[chunkIdx].ptrBase_dataBase_ptrCount_dataSize.y;
        gci.occBase = chunkTable[chunkIdx].occBase_superCellBase_chunkOccLo_chunkOccHi.x;

        const uint32_t bpa = (uint32_t)bm.bricksPerAxis;
        const uint32_t ptrCount = (uint32_t)bm.brickPointers.size();
        if (ptrCount == 0 || bm.brickData.empty()) {
            grassChunks.erase(coord);
            return;
        }

        gci.grassBricks.reserve(32);

        for (uint32_t brickIdx = 0; brickIdx < ptrCount; ++brickIdx) {
            uint32_t ptr = bm.brickPointers[brickIdx];
            if (ptr == BRICK_EMPTY) continue;
            if ((ptr & BRICK_SOLID_FLAG) != 0u) continue; // no per-voxel data to deform
            if ((size_t)ptr + BRICK_VOXELS > bm.brickData.size()) continue;

            const uint8_t* src = bm.brickData.data() + ptr;
            bool hasTallGrass = false;
            for (int i = 0; i < BRICK_VOXELS; ++i) {
                if (src[i] == MAT_TALL_GRASS) { hasTallGrass = true; break; }
            }
            if (!hasTallGrass) continue;

            GrassBrickInfo bi;
            bi.brickIdx = brickIdx;
            bi.brickPtr = ptr;
            std::memcpy(bi.base.data(), src, BRICK_VOXELS);
            bi.lastUploaded = bi.base;
            bi.baseY.fill(-1);

            // Per-column baseY in this brick (lowest tall-grass voxel for a given xz column)
            for (int z = 0; z < 8; ++z) {
                for (int x = 0; x < 8; ++x) {
                    for (int y = 0; y < 8; ++y) {
                        if (brickAt(bi.base.data(), x, y, z) == MAT_TALL_GRASS) {
                            bi.baseY[z * 8 + x] = (int8_t)y;
                            break;
                        }
                    }
                }
            }

            gci.grassBricks.push_back(std::move(bi));
        }

        if (gci.grassBricks.empty()) grassChunks.erase(coord);
        else grassChunks[coord] = std::move(gci);
    }

    void updateGrassWindNearCamera() {
        // only update every N frames.
        grassWindFrameCounter++;
        if (grassWindUpdateStride > 1 && (grassWindFrameCounter % grassWindUpdateStride) != 0) return;

        // Time in seconds (match UBO time)
        auto now = std::chrono::steady_clock::now();
        float t = std::chrono::duration<float>(now - t0).count();

        const float r2 = grassWindRadiusVox * grassWindRadiusVox;
        const float cs = (float)chunkMgr.chunkSize;

        int updates = 0;

        for (auto& kv : grassChunks) {
            GrassChunkInfo& gci = kv.second;
            if (gci.chunkIdx < 0 || gci.chunkIdx >= (int)chunkTable.size()) continue;

            // Skip if chunk is far from camera.
            glm::vec3 chunkOrigin = glm::vec3(gci.coord) * cs;
            glm::vec3 chunkCenter = chunkOrigin + glm::vec3(cs * 0.5f);
            glm::vec3 d = chunkCenter - camPos;
            if (glm::dot(d, d) > r2) continue;

            gci.dataBase = chunkTable[gci.chunkIdx].ptrBase_dataBase_ptrCount_dataSize.y;
            gci.occBase = chunkTable[gci.chunkIdx].occBase_superCellBase_chunkOccLo_chunkOccHi.x;

            const int bpa = gci.bricksPerAxis;
            const glm::ivec3 chunkWorldOrigin = gci.coord * chunkMgr.chunkSize;

            for (GrassBrickInfo& bi : gci.grassBricks) {
                if (updates >= maxGrassBricksPerFrame) return;

                // Compute brick coord in chunk (bx/by/bz)
                int bx = (int)(bi.brickIdx % (uint32_t)bpa);
                int by = (int)((bi.brickIdx / (uint32_t)bpa) % (uint32_t)bpa);
                int bz = (int)(bi.brickIdx / ((uint32_t)bpa * (uint32_t)bpa));
                glm::ivec3 brickWorldOrigin = chunkWorldOrigin + glm::ivec3(bx * BRICK_SIZE, by * BRICK_SIZE, bz * BRICK_SIZE);

                std::array<uint8_t, BRICK_VOXELS> out = bi.base;

                // Clear existing tall-grass voxels, then re-place with sway.
                for (int i = 0; i < BRICK_VOXELS; ++i) {
                    if (out[i] == MAT_TALL_GRASS) out[i] = MAT_AIR;
                }

                for (int z = 0; z < 8; ++z) {
                    for (int x = 0; x < 8; ++x) {
                        int8_t baseY = bi.baseY[z * 8 + x];
                        if (baseY < 0) continue;

                        for (int y = 0; y < 8; ++y) {
                            if (brickAt(bi.base.data(), x, y, z) != MAT_TALL_GRASS) continue;

                            int rel = y - (int)baseY;
                            float relN = (rel <= 0) ? 0.0f : std::min(1.0f, rel / 5.0f);

                            // Deterministic phase from world position
                            int wx = brickWorldOrigin.x + x;
                            int wz = brickWorldOrigin.z + z;
                            uint32_t ph = hashCoord(wx, 0, wz);
                            float phase = (float(ph) * (1.0f / 4294967295.0f)) * 6.2831853f;
                            float sx = sin(t * 1.7f + phase);
                            float sz = cos(t * 1.3f + phase * 1.31f);
                            int dx = (int)round(sx * relN);
                            int dz = (int)round(sz * relN);

                            int nx = x + dx;
                            int nz = z + dz;
                            if ((unsigned)nx >= 8u || (unsigned)nz >= 8u) {
                                // Avoid cross-brick writes.
                                nx = x;
                                nz = z;
                            }

                            // Don't overwrite terrain/solids; only place into air (or another grass voxel).
                            uint8_t baseTarget = brickAt(bi.base.data(), nx, y, nz);
                            if (baseTarget != MAT_AIR && baseTarget != MAT_TALL_GRASS) continue;

                            brickSet(out.data(), nx, y, nz, MAT_TALL_GRASS);
                        }
                    }
                }

                // If unchanged, skip upload.
                if (out == bi.lastUploaded) continue;

                // Don't overflow the per-frame staging slot. If we're out of space, stop updating grass this frame.
                auto canStage = [&](VkDeviceSize bytes) {
                    VkDeviceSize aligned = (uploadOffset + (uploadAlign - 1)) & ~(uploadAlign - 1);
                    return (aligned + bytes) <= uploadSlotSize;
                };
                if (!canStage(BRICK_VOXELS + sizeof(uint64_t))) return;

                // Upload brick voxel bytes
                VkDeviceSize dstData = (VkDeviceSize)gci.dataBase + (VkDeviceSize)bi.brickPtr;
                VkDeviceSize srcData = stageBytes(out.data(), BRICK_VOXELS);
                copyToBrickData.push_back({ srcData, dstData, BRICK_VOXELS });

                // Upload brick occupancy (subcell mask) for correct skipping
                uint64_t occ = computeBrickOccupancy(out.data());
                VkDeviceSize dstOcc = (VkDeviceSize)(gci.occBase + bi.brickIdx) * sizeof(uint64_t);
                VkDeviceSize srcOcc = stageBytes(&occ, sizeof(uint64_t));
                copyToBrickOcc.push_back({ srcOcc, dstOcc, sizeof(uint64_t) });

                bi.lastUploaded = out;
                updates++;
            }
        }
    }

    void flushDirtyHash() {
        if (dirtyHashSlots.empty()) return;

        std::sort(dirtyHashSlots.begin(), dirtyHashSlots.end());
        auto last = std::unique(dirtyHashSlots.begin(), dirtyHashSlots.end());
        dirtyHashSlots.erase(last, dirtyHashSlots.end());

        if (dirtyHashSlots.size() < hashSizePow2 / 8) {
            uint32_t rangeStart = dirtyHashSlots[0];
            uint32_t rangeEnd = rangeStart;

            auto flushRange = [&]() {
                uint32_t count = rangeEnd - rangeStart + 1;
                VkDeviceSize bytes = count * sizeof(glm::ivec4);
                VkDeviceSize srcOff = stageBytes(&chunkHash[rangeStart], bytes);
                copyToHash.push_back({ srcOff, rangeStart * sizeof(glm::ivec4), bytes });
            };

            for (size_t i = 1; i < dirtyHashSlots.size(); ++i) {
                if (dirtyHashSlots[i] <= rangeEnd + 4) {
                    rangeEnd = dirtyHashSlots[i];
                } else {
                    flushRange();
                    rangeStart = dirtyHashSlots[i];
                    rangeEnd = rangeStart;
                }
            }
            flushRange();
        } else {
            VkDeviceSize hashBytes = hashSizePow2 * sizeof(glm::ivec4);
            VkDeviceSize srcOff = stageBytes(chunkHash.data(), hashBytes);
            copyToHash.push_back({ srcOff, 0, hashBytes });
        }
        dirtyHashSlots.clear();
    }

    VkDeviceSize stageBytes(const void* data, VkDeviceSize size) {
        VkDeviceSize aligned = (uploadOffset + (uploadAlign - 1)) & ~(uploadAlign - 1);

        if (aligned + size > uploadSlotSize) {
            throw std::runtime_error("Upload staging overflow");
        }

        char* dst = static_cast<char*>(uploadStagingMapped) + uploadBase + aligned;
        std::memcpy(dst, data, size);

        uploadOffset = aligned + size;
        return uploadBase + aligned;
    }

    void processChunkQueue() {
        const float speed = camSpeed;
        const int baseRadius = chunkRadius;
        const int extraRadius = (speed > 60.0f) ? 4 : (speed > 30.0f) ? 2 : 0;
        chunkMgr.renderRadius = std::max(1, baseRadius + extraRadius);
        chunkMgr.lodBias = (speed > 80.0f) ? 2 : (speed > 40.0f) ? 1 : 0;

        int queueLimit = (speed > 80.0f) ? 96 : (speed > 40.0f) ? 64 : (speed > 20.0f) ? 32 : 16;

        glm::vec3 streamPos = camPos;
        if (speed > 15.0f) {
            streamPos = camPos + camVel * std::clamp(speed / 80.0f, 0.25f, 1.0f);
        }

        chunkMgr.update(streamPos, queueLimit);

        auto centerChunk = [&]() -> glm::ivec3 {
            float cs = float(chunkMgr.chunkSize);
            return glm::ivec3((int)std::floor(streamPos.x / cs), (int)std::floor(streamPos.y / cs), (int)std::floor(streamPos.z / cs));
        };

        auto inRange = [&](const glm::ivec3& c) -> bool {
            glm::ivec3 cc = centerChunk();
            int dx = c.x - cc.x, dy = c.y - cc.y, dz = c.z - cc.z;
            if (std::abs(dy) > chunkMgr.verticalRadius) return false;
            return (dx * dx + dz * dz) <= (chunkMgr.renderRadius * chunkMgr.renderRadius);
        };

        auto mergeFreeBlocks = [](std::vector<FreeBlock>& blocks) {
            std::sort(blocks.begin(), blocks.end(), [](auto& a, auto& b) { return a.base < b.base; });
            std::vector<FreeBlock> merged;
            for (auto& b : blocks) {
                if (b.count == 0) continue;
                if (!merged.empty() && merged.back().base + merged.back().count == b.base) {
                    merged.back().count += b.count;
                } else {
                    merged.push_back(b);
                }
            }
            blocks.swap(merged);
        };

        auto allocFromFree = [](std::vector<FreeBlock>& blocks, uint32_t& currentOffset, uint32_t maxSize, uint32_t need, uint32_t& outBase) -> bool {
            for (size_t i = 0; i < blocks.size(); ++i) {
                if (blocks[i].count >= need) {
                    outBase = blocks[i].base;
                    blocks[i].base += need;
                    blocks[i].count -= need;
                    if (blocks[i].count == 0) {
                        blocks[i] = blocks.back();
                        blocks.pop_back();
                    }
                    return true;
                }
            }
            if (currentOffset + need > maxSize) return false;
            outBase = currentOffset;
            currentOffset += need;
            return true;
        };

        auto allocChunkIndex = [&]() -> int {
            if (!freeChunkIndices.empty()) {
                int idx = freeChunkIndices.back();
                freeChunkIndices.pop_back();
                return idx;
            }
            return (int)chunkTable.size();
        };

        constexpr int HASH_EMPTY = -1;
        constexpr int HASH_TOMBSTONE = -2;

        auto insertHash = [&](const glm::ivec4& entry) -> bool {
            uint32_t mask = hashSizePow2 - 1u;
            uint32_t idx = hashCoord(entry.x, entry.y, entry.z) & mask;
            uint32_t firstTomb = 0xFFFFFFFFu;

            for (int p = 0; p < hashMaxProbes; ++p) {
                int w = chunkHash[idx].w;
                if (w == HASH_EMPTY) {
                    uint32_t dst = (firstTomb != 0xFFFFFFFFu) ? firstTomb : idx;
                    chunkHash[dst] = entry;
                    dirtyHashSlots.push_back(dst);
                    return true;
                }
                if (w == HASH_TOMBSTONE && firstTomb == 0xFFFFFFFFu) {
                    firstTomb = idx;
                }
                idx = (idx + 1u) & mask;
            }

            if (firstTomb != 0xFFFFFFFFu) {
                chunkHash[firstTomb] = entry;
                dirtyHashSlots.push_back(firstTomb);
                return true;
            }
            return false;
        };

        auto findHashSlot = [&](const glm::ivec3& cc, uint32_t& outSlot) -> bool {
            uint32_t mask = hashSizePow2 - 1u;
            uint32_t idx = hashCoord(cc.x, cc.y, cc.z) & mask;
            for (int p = 0; p < hashMaxProbes; ++p) {
                glm::ivec4 e = chunkHash[idx];
                if (e.w == HASH_EMPTY) return false;
                if (e.w != HASH_TOMBSTONE &&
                    e.x == cc.x && e.y == cc.y && e.z == cc.z) { outSlot = idx; return true; }
                idx = (idx + 1u) & mask;
            }
            return false;
        };

        auto eraseHashAndRehash = [&](const glm::ivec3& cc, int& outChunkIdx) -> bool {
            uint32_t slot = 0;
            if (!findHashSlot(cc, slot)) return false;
            outChunkIdx = chunkHash[slot].w;
            chunkHash[slot] = glm::ivec4(0, 0, 0, HASH_TOMBSTONE);
            dirtyHashSlots.push_back(slot);
            return true;
        };

        bool needsMerge = false;

        // Unload chunks
        glm::ivec3 dead;
        int unloadsDone = 0;
        while (unloadsDone < unloadsPerFrameLimit && chunkMgr.popUnload(dead)) {
            // Forget any dynamic grass data for this chunk.
            grassChunks.erase(dead);
            int chunkIdx = -1;
            if (!eraseHashAndRehash(dead, chunkIdx)) continue;

            if (chunkIdx >= 0 && chunkIdx < (int)chunkTable.size()) {
                uint32_t ptrBase = chunkTable[chunkIdx].ptrBase_dataBase_ptrCount_dataSize.x;
                uint32_t ptrCount = chunkTable[chunkIdx].ptrBase_dataBase_ptrCount_dataSize.z;
                uint32_t dataBase = chunkTable[chunkIdx].ptrBase_dataBase_ptrCount_dataSize.y;
                uint32_t dataSize = chunkTable[chunkIdx].ptrBase_dataBase_ptrCount_dataSize.w;
                uint32_t occBase = chunkTable[chunkIdx].occBase_superCellBase_chunkOccLo_chunkOccHi.x;
                uint32_t superCellBase = chunkTable[chunkIdx].occBase_superCellBase_chunkOccLo_chunkOccHi.y;

                if (ptrCount > 0) freeBrickPtrBlocks.push_back({ ptrBase, ptrCount });
                if (dataSize > 0) freeBrickDataBlocks.push_back({ dataBase, dataSize });
                if (ptrCount > 0) freeBrickOccBlocks.push_back({ occBase, ptrCount });  // Same count as bricks
                freeSuperCellBlocks.push_back({ superCellBase, 64 });  // 64 super-cells per chunk
                needsMerge = true;

                chunkTable[chunkIdx].coord_bricksPerAxis.w = 0;
                chunkTable[chunkIdx].ptrBase_dataBase_ptrCount_dataSize = glm::uvec4(0);
                chunkTable[chunkIdx].occBase_superCellBase_chunkOccLo_chunkOccHi = glm::uvec4(0);
                freeChunkIndices.push_back(chunkIdx);
            }
            unloadsDone++;
        }

        if (needsMerge) {
            mergeFreeBlocks(freeBrickPtrBlocks);
            mergeFreeBlocks(freeBrickDataBlocks);
            mergeFreeBlocks(freeBrickOccBlocks);
            mergeFreeBlocks(freeSuperCellBlocks);
        }

        // Upload new chunks
        GeneratedChunkData data;
        int uploadsDone = 0;

        while (uploadsDone < uploadsPerFrameLimit && chunkMgr.popUpload(data)) {
            if (!inRange(data.coord)) {
                chunkMgr.pendingChunks.erase(data.coord);
                continue;
            }

            const auto& bm = data.brickmap;
            if (bm.brickPointers.empty()) {
                chunkMgr.pendingChunks.erase(data.coord);
                chunkMgr.loadedChunks.insert(data.coord);
                chunkMgr.loadedChunkLOD[data.coord] = data.lodLevel;
                continue;
            }

            uint32_t ptrBase = 0, dataBase = 0, occBase = 0, superCellBase = 0;
            uint32_t ptrCount = (uint32_t)bm.brickPointers.size();
            uint32_t dataSize = (uint32_t)bm.brickData.size();
            uint32_t occCount = ptrCount;  // One 64-bit occupancy per brick

            if (!allocFromFree(freeBrickPtrBlocks, currentBrickPtrOffset, (uint32_t)(maxBrickPtrSize / sizeof(uint32_t)), ptrCount, ptrBase)) {
                chunkMgr.pendingChunks.erase(data.coord);
                break;
            }

            if (dataSize > 0 && !allocFromFree(freeBrickDataBlocks, currentBrickDataOffset, (uint32_t)maxBrickDataSize, dataSize, dataBase)) {
                freeBrickPtrBlocks.push_back({ ptrBase, ptrCount });
                chunkMgr.pendingChunks.erase(data.coord);
                break;
            }

            if (!allocFromFree(freeBrickOccBlocks, currentBrickOccOffset, (uint32_t)(maxBrickOccSize / sizeof(uint64_t)), occCount, occBase)) {
                freeBrickPtrBlocks.push_back({ ptrBase, ptrCount });
                if (dataSize > 0) freeBrickDataBlocks.push_back({ dataBase, dataSize });
                chunkMgr.pendingChunks.erase(data.coord);
                break;
            }

            if (!allocFromFree(freeSuperCellBlocks, currentSuperCellOffset, (uint32_t)(maxSuperCellSize / 64), 1, superCellBase)) {
                freeBrickPtrBlocks.push_back({ ptrBase, ptrCount });
                if (dataSize > 0) freeBrickDataBlocks.push_back({ dataBase, dataSize });
                freeBrickOccBlocks.push_back({ occBase, occCount });
                chunkMgr.pendingChunks.erase(data.coord);
                break;
            }

            int newChunkIdx = allocChunkIndex();

            // Upload brick pointers
            VkDeviceSize ptrBytes = ptrCount * sizeof(uint32_t);
            VkDeviceSize srcPtrOff = stageBytes(bm.brickPointers.data(), ptrBytes);
            copyToBrickPtr.push_back({ srcPtrOff, ptrBase * sizeof(uint32_t), ptrBytes });

            // Upload brick data
            if (dataSize > 0) {
                VkDeviceSize srcDataOff = stageBytes(bm.brickData.data(), dataSize);
                copyToBrickData.push_back({ srcDataOff, dataBase, dataSize });
            }

            // Upload brick occupancy
            VkDeviceSize occBytes = occCount * sizeof(uint64_t);
            VkDeviceSize srcOccOff = stageBytes(bm.brickOccupancy.data(), occBytes);
            copyToBrickOcc.push_back({ srcOccOff, occBase * sizeof(uint64_t), occBytes });

            // Upload super-cell masks
            VkDeviceSize scBytes = 64;  // 64 bytes per chunk
            VkDeviceSize srcScOff = stageBytes(bm.superCellMasks.data(), scBytes);
            copyToSuperCell.push_back({ srcScOff, superCellBase * 64, scBytes });

            // Update chunk table
            ChunkGPU cg{};
            cg.coord_bricksPerAxis = glm::ivec4(data.coord.x, data.coord.y, data.coord.z, bm.bricksPerAxis);
            cg.ptrBase_dataBase_ptrCount_dataSize = glm::uvec4(ptrBase, dataBase, ptrCount, dataSize);
            cg.occBase_superCellBase_chunkOccLo_chunkOccHi = glm::uvec4(
                occBase, 
                superCellBase, 
                (uint32_t)(bm.chunkOccupancy & 0xFFFFFFFF),
                (uint32_t)(bm.chunkOccupancy >> 32)
            );

            if (newChunkIdx == (int)chunkTable.size()) chunkTable.push_back(cg);
            else chunkTable[newChunkIdx] = cg;

            VkDeviceSize srcChunkOff = stageBytes(&cg, sizeof(ChunkGPU));
            copyToChunk.push_back({ srcChunkOff, (VkDeviceSize)newChunkIdx * sizeof(ChunkGPU), sizeof(ChunkGPU) });

            if (!insertHash(glm::ivec4(data.coord.x, data.coord.y, data.coord.z, newChunkIdx))) {
                std::cout << "Hash insert failed\n";
            }

            // Cache baseline brick voxels for tall grass so we can do cheap near-camera wind updates.
            buildGrassInfoForChunk(data.coord, newChunkIdx, bm);

            chunkMgr.loadedChunks.insert(data.coord);
            chunkMgr.loadedChunkLOD[data.coord] = data.lodLevel;
            chunkMgr.pendingChunks.erase(data.coord);
            uploadsDone++;
        }

        // Dynamic wind deformation for grass
        updateGrassWindNearCamera();

        flushDirtyHash();
    }

    // Record async transfer commands (runs on transfer queue)
    void recordTransferCommands(VkCommandBuffer cb) {
        VkCommandBufferBeginInfo bi{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
        VK_CHECK(vkBeginCommandBuffer(cb, &bi));

        auto coalesceCopies = [](std::vector<VkBufferCopy>& v) {
            if (v.size() <= 1) return;
            std::sort(v.begin(), v.end(), [](const VkBufferCopy& a, const VkBufferCopy& b) {
                return a.dstOffset < b.dstOffset;
            });
            size_t writeIdx = 0;
            for (size_t i = 1; i < v.size(); ++i) {
                VkBufferCopy& cur = v[writeIdx];
                const VkBufferCopy& next = v[i];
                if ((cur.srcOffset + cur.size == next.srcOffset) &&
                    (cur.dstOffset + cur.size == next.dstOffset)) {
                    cur.size += next.size;
                } else {
                    ++writeIdx;
                    if (writeIdx != i) v[writeIdx] = next;
                }
            }
            v.resize(writeIdx + 1);
        };

        coalesceCopies(copyToBrickPtr);
        coalesceCopies(copyToBrickData);
        coalesceCopies(copyToBrickOcc);
        coalesceCopies(copyToSuperCell);
        coalesceCopies(copyToChunk);
        coalesceCopies(copyToHash);

        if (!copyToBrickPtr.empty())
            vkCmdCopyBuffer(cb, uploadStaging.buf, brickPtrBuf.buf,
                (uint32_t)copyToBrickPtr.size(), copyToBrickPtr.data());
        if (!copyToBrickData.empty())
            vkCmdCopyBuffer(cb, uploadStaging.buf, brickDataBuf.buf,
                (uint32_t)copyToBrickData.size(), copyToBrickData.data());
        if (!copyToBrickOcc.empty())
            vkCmdCopyBuffer(cb, uploadStaging.buf, brickOccBuf.buf,
                (uint32_t)copyToBrickOcc.size(), copyToBrickOcc.data());
        if (!copyToSuperCell.empty())
            vkCmdCopyBuffer(cb, uploadStaging.buf, superCellBuf.buf,
                (uint32_t)copyToSuperCell.size(), copyToSuperCell.data());
        if (!copyToChunk.empty())
            vkCmdCopyBuffer(cb, uploadStaging.buf, chunkBuf.buf,
                (uint32_t)copyToChunk.size(), copyToChunk.data());
        if (!copyToHash.empty())
            vkCmdCopyBuffer(cb, uploadStaging.buf, chunkHashBuf.buf,
                (uint32_t)copyToHash.size(), copyToHash.data());

        // Make transfer writes visible to the compute shader that uses these buffers.
        std::vector<VkBufferMemoryBarrier> bufBarriers;
        bufBarriers.reserve(6);

        auto addBarrier = [&](const Buffer& dst) {
            VkBufferMemoryBarrier b{ VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER };
            b.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            b.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
            b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            b.buffer = dst.buf;
            b.offset = 0;
            b.size = VK_WHOLE_SIZE;
            bufBarriers.push_back(b);
        };

        if (!copyToBrickPtr.empty()) addBarrier(brickPtrBuf);
        if (!copyToBrickData.empty()) addBarrier(brickDataBuf);
        if (!copyToBrickOcc.empty()) addBarrier(brickOccBuf);
        if (!copyToSuperCell.empty()) addBarrier(superCellBuf);
        if (!copyToChunk.empty()) addBarrier(chunkBuf);
        if (!copyToHash.empty()) addBarrier(chunkHashBuf);

        if (!bufBarriers.empty()) {
            vkCmdPipelineBarrier(cb,
                VK_PIPELINE_STAGE_TRANSFER_BIT,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                0,
                0, nullptr,
                (uint32_t)bufBarriers.size(), bufBarriers.data(),
                0, nullptr);
        }

        VK_CHECK(vkEndCommandBuffer(cb));
    }

    void recordCommandBuffer(VkCommandBuffer cb, uint32_t imageIndex) {
        auto ensure = [&](Image& img, VkImageLayout& cur, VkImageLayout target,
            VkPipelineStageFlags srcStage, VkPipelineStageFlags dstStage,
            VkAccessFlags srcAccess, VkAccessFlags dstAccess) {
            if (cur != target) {
                cmdTransitionImage(cb, img.img, cur, target, srcStage, dstStage, srcAccess, dstAccess);
                cur = target;
            }
        };

        VkCommandBufferBeginInfo bi{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
        VK_CHECK(vkBeginCommandBuffer(cb, &bi));

        if (frameHadTransfers[frameIndex]) {
            VkMemoryBarrier mb{ VK_STRUCTURE_TYPE_MEMORY_BARRIER };
            mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
            vkCmdPipelineBarrier(cb,
                VK_PIPELINE_STAGE_TRANSFER_BIT,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                0,
                1, &mb,
                0, nullptr,
                0, nullptr);
        }

        uint32_t gx = (rtW + 7) / 8;
        uint32_t gy = (rtH + 7) / 8;

        ensure(rtColor, rtColorLayout, VK_IMAGE_LAYOUT_GENERAL,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_WRITE_BIT);
        ensure(rtFinal, rtFinalLayout, VK_IMAGE_LAYOUT_GENERAL,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_WRITE_BIT);
        ensure(gbuf, gbufLayout, VK_IMAGE_LAYOUT_GENERAL,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_WRITE_BIT);

        uint32_t uboDynOff = (uint32_t)((VkDeviceSize)frameIndex * uboStride);
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE,
            computePipeLayout, 0, 1, &computeSet, 1, &uboDynOff);

        // Raytrace
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, rtPipe);
        vkCmdDispatch(cb, gx, gy, 1);

        cmdTransitionImage(cb, rtColor.img, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT);
        cmdTransitionImage(cb, gbuf.img, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT);

        // SSAO passes
        ensure(aoA, aoALayout, VK_IMAGE_LAYOUT_GENERAL,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_WRITE_BIT);
        ensure(aoB, aoBLayout, VK_IMAGE_LAYOUT_GENERAL,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_WRITE_BIT);

        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, postPipeLayout, 0, 1, &postSet, 1, &uboDynOff);

        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, ssaoGenPipe);
        vkCmdDispatch(cb, gx, gy, 1);

        cmdTransitionImage(cb, aoA.img, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT);

        struct BlurPC { glm::ivec4 dirRadius; glm::vec4 params; } pcBlur{};
        pcBlur.dirRadius = glm::ivec4(1, 0, 4, 0);
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, ssaoBlurPipe);
        vkCmdPushConstants(cb, postPipeLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(BlurPC), &pcBlur);
        vkCmdDispatch(cb, gx, gy, 1);

        cmdTransitionImage(cb, aoB.img, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT);

        pcBlur.dirRadius = glm::ivec4(0, 1, 4, 1);
        vkCmdPushConstants(cb, postPipeLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(BlurPC), &pcBlur);
        vkCmdDispatch(cb, gx, gy, 1);

        cmdTransitionImage(cb, aoA.img, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT);

        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, ssaoCombinePipe);
        vkCmdDispatch(cb, gx, gy, 1);

        // Blit
        ensure(rtFinal, rtFinalLayout, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
            VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT);

        VkClearValue cv{};
        VkRenderPassBeginInfo rp{ VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO };
        rp.renderPass = renderPass;
        rp.framebuffer = framebuffers[imageIndex];
        rp.renderArea.extent = swapExtent;
        rp.clearValueCount = 1;
        rp.pClearValues = &cv;

        vkCmdBeginRenderPass(cb, &rp, VK_SUBPASS_CONTENTS_INLINE);
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, gfxPipe);
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, gfxPipeLayout, 0, 1, &gfxSet, 0, nullptr);

        BlitPush pc{ { (float)rtW, (float)rtH }, { (float)swapExtent.width, (float)swapExtent.height } };
        vkCmdPushConstants(cb, gfxPipeLayout, VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(pc), &pc);
        vkCmdDraw(cb, 3, 1, 0, 0);
        vkCmdEndRenderPass(cb);

        if (!copyToHash.empty())
            vkCmdCopyBuffer(cb, uploadStaging.buf, chunkHashBuf.buf,
                (uint32_t)copyToHash.size(), copyToHash.data());

        VK_CHECK(vkEndCommandBuffer(cb));
    }

    void drawFrame() {
        // Wait for previous frame to complete
        VK_CHECK(vkWaitForFences(device, 1, &inFlight[frameIndex], VK_TRUE, UINT64_MAX));

        uint32_t imageIndex = 0;
        VkResult result = vkAcquireNextImageKHR(device, swapchain, UINT64_MAX, imageAvail[frameIndex], VK_NULL_HANDLE, &imageIndex);

        if (result == VK_ERROR_OUT_OF_DATE_KHR) {
            recreateSwapchain();
            return;
        } else if (result != VK_SUCCESS && result != VK_SUBOPTIMAL_KHR) {
            throw std::runtime_error("Failed to acquire swapchain image");
		}

        
        // Wait for previous transfer to complete (if any)
        if (hasPendingTransfer[frameIndex]) {
            VK_CHECK(vkWaitForFences(device, 1, &transferFence[frameIndex], VK_TRUE, UINT64_MAX));
            hasPendingTransfer[frameIndex] = false;
        }
        
        VK_CHECK(vkResetFences(device, 1, &inFlight[frameIndex]));

        // Prepare uploads for current frame
        beginUploadFrame();
        processChunkQueue();

        writeUBO();

        // Check if we have any transfers to do
        bool hasTransfers = !copyToBrickPtr.empty() || !copyToBrickData.empty() ||
                           !copyToBrickOcc.empty() || !copyToSuperCell.empty() ||
                           !copyToChunk.empty() || !copyToHash.empty();
        frameHadTransfers[frameIndex] = hasTransfers;

        if (hasTransfers) {
            VK_CHECK(vkResetFences(device, 1, &transferFence[frameIndex]));
            VK_CHECK(vkResetCommandBuffer(transferCmdBuf[frameIndex], 0));
            recordTransferCommands(transferCmdBuf[frameIndex]);

            VkSubmitInfo tsi{ VK_STRUCTURE_TYPE_SUBMIT_INFO };
            tsi.commandBufferCount = 1;
            tsi.pCommandBuffers = &transferCmdBuf[frameIndex];
            tsi.signalSemaphoreCount = 1;
            tsi.pSignalSemaphores = &transferComplete[frameIndex];
            VK_CHECK(vkQueueSubmit(transferQ, 1, &tsi, transferFence[frameIndex]));

            hasPendingTransfer[frameIndex] = true;
        }

        VK_CHECK(vkResetCommandBuffer(cmdBuf[frameIndex], 0));
        recordCommandBuffer(cmdBuf[frameIndex], imageIndex);

        VkSemaphore waitSems[2] = { imageAvail[frameIndex], transferComplete[frameIndex] };
        VkPipelineStageFlags waitStages[2] = {
            VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
        };

        VkSubmitInfo si{ VK_STRUCTURE_TYPE_SUBMIT_INFO };
        si.waitSemaphoreCount = hasTransfers ? 2 : 1;
        si.pWaitSemaphores = waitSems;
        si.pWaitDstStageMask = waitStages;
        si.commandBufferCount = 1;
        si.pCommandBuffers = &cmdBuf[frameIndex];
        si.signalSemaphoreCount = 1;
        si.pSignalSemaphores = &renderFinish[frameIndex];

        VK_CHECK(vkQueueSubmit(graphicsQ, 1, &si, inFlight[frameIndex]));

        VkPresentInfoKHR pi{ VK_STRUCTURE_TYPE_PRESENT_INFO_KHR };
        pi.waitSemaphoreCount = 1;
        pi.pWaitSemaphores = &renderFinish[frameIndex];
        pi.swapchainCount = 1;
        pi.pSwapchains = &swapchain;
        pi.pImageIndices = &imageIndex;
        vkQueuePresentKHR(presentQ, &pi);

        double now = glfwGetTime();
        float frameTime = (float)(now - lastFrameTime);
        lastFrameTime = now;

        if (adaptiveQuality.update(frameTime, qualityLevel, renderScale)) {
            qualityCfg = getQualityPreset(qualityLevel, isIntegrated);
            applyQualityConfig();
        }

        frameIndex = (frameIndex + 1) % FRAMES_IN_FLIGHT;
        fpsFrames++;
        if (now - fpsLast >= 1.0) {
            char title[256];
            const char* qualStr = (qualityLevel == QualityLevel::Low) ? "LOW" :
                (qualityLevel == QualityLevel::Medium) ? "MED" : "HIGH";
            std::snprintf(title, sizeof(title),
                "Vulkan Brickmap | %.1f FPS | %s | Scale: %.0f%% | Chunks: %zu | %s",
                fpsFrames / (now - fpsLast),
                qualStr,
                renderScale * 100.0f,
                chunkTable.size(),
                isIntegrated ? "iGPU" : "dGPU");
            glfwSetWindowTitle(window, title);
            fpsFrames = 0;
            fpsLast = now;
        }
    }
};

App::App() : impl(new Impl()) {}
App::~App() { delete impl; impl = nullptr; }
void App::run() { impl->run(); }
