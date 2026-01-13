#pragma once
#include "Common.h"

std::vector<char> readFile(const std::string& path);

uint32_t mix32(uint32_t h);
uint32_t hashCoord(int x, int y, int z);
uint32_t nextPow2_u32(uint32_t v);
