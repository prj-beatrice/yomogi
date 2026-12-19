#pragma once
#include <cstddef>

namespace YOMOGI_BACKEND {
inline constexpr size_t lstm_layers = 4, lstm_embedding = 64, lstm_hidden = 256;
inline constexpr size_t lstm_width = 2 * lstm_hidden, lstm_gates = 4 * lstm_hidden;
} // namespace YOMOGI_BACKEND
