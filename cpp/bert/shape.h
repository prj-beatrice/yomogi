#pragma once
#include <cstddef>

namespace YOMOGI_BACKEND {
inline constexpr size_t bert_layers = 13, bert_heads = 6, head_dim = 64;
inline constexpr size_t bert_width = bert_heads * head_dim, bert_inner = 768;
inline constexpr size_t qkv_width = 3 * bert_width, rotary_pairs = head_dim / 2;
} // namespace YOMOGI_BACKEND
