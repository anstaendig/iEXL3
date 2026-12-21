#pragma once
#include "Metal.hpp"
#include <atomic>
#include <string>

namespace iexl3 {
void encodeImage(GPU &gpu, const std::string &folder,
                 const float *rgb, u32 width, u32 height,
                 uint16_t *output, size_t outputElements,
                 IEXL3Progress progress, void *context,
                 const std::atomic<bool> *cancelled = nullptr);
}
