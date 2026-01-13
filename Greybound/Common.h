#pragma once

#include <vulkan/vulkan.h>
#include <GLFW/glfw3.h>

#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/type_ptr.hpp>

#include <array>
#include <vector>
#include <string>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <optional>
#include <chrono>
#include <cstdint>
#include <limits>
#include <cstring>
#include <cmath>
#include <algorithm>
#include <cstdio>
#include <thread>
#include <mutex>
#include <condition_variable>
#include <queue>
#include <future>
#include <functional>
#include <atomic>
#include <memory>
#include <unordered_set>
#include <unordered_map>

// Material ids (NEED TO BE SAME AS RT.COMP)
static constexpr uint8_t MAT_AIR        = 0;
static constexpr uint8_t MAT_GRASS      = 1;
static constexpr uint8_t MAT_DIRT       = 2;
static constexpr uint8_t MAT_STONE      = 3;
static constexpr uint8_t MAT_SNOW       = 4;
static constexpr uint8_t MAT_TALL_GRASS = 5; // 6-voxel-tall

#define VK_CHECK(x) do { VkResult err = (x); if (err) throw std::runtime_error(std::string("Vulkan error: ") + std::to_string(err)); } while(0)
