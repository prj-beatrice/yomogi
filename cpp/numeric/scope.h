#pragma once
#include <cstdint>

namespace YOMOGI_BACKEND {
// Indices in the model's scope bias. With no enclosing rule, matching uses
// the Text bit in the rule mask, while scoring still uses column zero.
enum class Scope : uint32_t { None = 0, Text = 1, Expression = 2, Number = 3, Reader = 4, Count };
} // namespace YOMOGI_BACKEND
