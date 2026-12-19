"""Generate AVX-VNNI and AVX-512 VNNI kernels for the packed INT4 runtime.

p = (a + 8) + 16*(b + 8), interpreted as unsigned; q is signed INT8.
C = -8*sum(q); L = dot(p & 15, q) + C; P = dot(p, q) + 17*C.
Then L and (P-L)/16 are the two signed dot products. No weight-row
corrections are needed. The factor 1/16 is folded into the stored scale.
Only one AND per weight pair is needed inside the loop. Independent
accumulators cover VNNI latency, including single-position tails.
"""

import sys
from pathlib import Path


def assembly(instructions, operands):
    body = "".join('   "' + line + '\\n\\t"\n' for line in instructions)
    return "asm volatile(\n" + body + operands


assert sys.argv[2] in ("vex", "evex")
wide = sys.argv[2] == "evex"
width = 64 if wide else 32
reg = "zmm" if wide else "ymm"
mov = "vmovdqa32" if wide else "vmovdqa"
load = "vmovdqu32" if wide else "vmovdqu"
xor = "vpxord" if wide else "vpxor"
mask = "vpandd" if wide else "vpand"
dot = "vpdpbusd" if wide else "%{vex%} vpdpbusd"

max_batch = 14 if wide else 3
parts = [
    f"inline constexpr size_t input_batch = {max_batch};\n",
    "static_assert(sizeof(Int4GroupInput) == 16 && offsetof(Int4GroupInput, correction) == 0 && offsetof(Int4GroupInput, output) == 8);\n",
    "template<size_t Batch, size_t Rows, bool Add>\ninline void int4_dot(const int8_t *w, const uint8_t *q, size_t cols, const float *ws, const Int4GroupInput *sx, const float *bias, size_t column_offset = 0) {\n size_t offset;\n",
]
# 32 outputs use two ZMM accumulators per position, leaving four for scratch.
tiles = [(b, 32, False) for b in range(1, max_batch + 1)]
tiles += [(1, 256, True)] if wide else [(1, 96, True), (1, 64, True)]


def kernel(batch, rows, add, *, unroll_count, prefetch):
    v = rows * 4 // width
    chains = max(1, 8 // v) if batch == 1 else 1
    # Reuse the seven input pointers for the second half of the tile.
    split = batch > 7
    second = "size_t offset2 = 7 * cols; " if split else ""
    acc = batch * v * chains
    assert acc + 4 <= width // 2 and v % 2 == 0
    lines = []
    for b in range(batch):
        lines.append(f"vpbroadcastd {b * 16}(%[sx]), %%{reg}{acc + 2}")
        lines.append(f"vpslld $4, %%{reg}{acc + 2}, %%{reg}{acc}")
        lines.append(f"vpaddd %%{reg}{acc + 2}, %%{reg}{acc}, %%{reg}{acc}")
        for r in range(v):
            lines.append(
                f"{mov} %%{reg}{acc if r % 2 else acc + 2}, %%{reg}{b * v + r}"
            )
    for r in range(batch * v, acc):
        lines.append(f"{xor} %%{reg}{r}, %%{reg}{r}, %%{reg}{r}")
    lines.extend(
        [
            "mov $0x0f0f0f0f, %k[j]",
            *(
                [f"vpbroadcastd %k[j], %%{reg}{acc + 3}"]
                if wide
                else [
                    f"vmovd %k[j], %%xmm{acc + 3}",
                    f"vpbroadcastd %%xmm{acc + 3}, %%{reg}{acc + 3}",
                ]
            ),
            "xor %[j], %[j]",
            ".p2align 5",
            "1:",
        ]
    )
    for unroll in range(unroll_count):
        if batch == 1:
            lines.append(f"vpbroadcastd {unroll * 4}(%[q0],%[j]), %%{reg}{acc + 2}")
        for r in range(0, v, 2):
            offset = unroll * rows * 2 + r // 2 * width
            if prefetch and offset % 64 == 0:
                lines.append(f"prefetcht0 {offset + 1024}(%[w])")
            lines.extend(
                [
                    f"{load} {offset}(%[w]), %%{reg}{acc}",
                    f"{mask} %%{reg}{acc + 3}, %%{reg}{acc}, %%{reg}{acc + 1}",
                ]
            )
            # Traverse the second pair backwards to reuse the last broadcast.
            for b in range(batch) if r == 0 else reversed(range(batch)):
                if batch != 1 and (r == 0 or b != batch - 1):
                    lines.append(
                        f"vpbroadcastd {unroll * 4}(%[q{b % 7}],%[j{'2' if b >= 7 else ''}]), %%{reg}{acc + 2}"
                    )
                lines.append(
                    f"{dot} "
                    + f"%%{reg}{acc + 2}, %%{reg}{acc + 1}, %%{reg}{(unroll % chains) * v + b * v + r}"
                )
                lines.append(
                    f"{dot} "
                    + f"%%{reg}{acc + 2}, %%{reg}{acc}, %%{reg}{(unroll % chains) * v + b * v + r + 1}"
                )
    lines.extend(
        [
            f"add ${rows * 2 * unroll_count}, %[w]",
            f"add ${4 * unroll_count}, %[j]",
            *([f"add ${4 * unroll_count}, %[j2]"] if split else []),
            "cmp %[n], %[j]",
            "jb 1b",
        ]
    )
    for c in range(1, chains):
        for r in range(v):
            lines.append(f"vpaddd %%{reg}{c * v + r}, %%{reg}{r}, %%{reg}{r}")
    for b in range(batch):
        for r in range(0, v, 2):
            lines.append(
                f"vpsubd %%{reg}{b * v + r}, %%{reg}{b * v + r + 1}, %%{reg}{b * v + r + 1}"
            )
    for b in range(batch):
        lines.extend(
            [
                f"mov {b * 16 + 8}(%[sx]), %[w]",
                "add %[col], %[w]",
            ]
        )
        for r in range(v):
            lines.extend(
                [
                    f"vmovups {r * width}(%[ws]), %%{reg}{acc + 1}",
                    f"vcvtdq2ps %%{reg}{b * v + r}, %%{reg}{b * v + r}",
                    (
                        f"vfmadd213ps {r * width}(%[w]), %%{reg}{acc + 1}, %%{reg}{b * v + r}"
                        if add
                        else f"vfmadd213ps {r * width}(%[bias]), %%{reg}{acc + 1}, %%{reg}{b * v + r}"
                    ),
                    f"vmovups %%{reg}{b * v + r}, {r * width}(%[w])",
                ]
            )
    extra = ', [j2] "+&r"(offset2)' if split else ""
    loc = "g" if split else "r"
    inputs = ",\n".join(
        f'     [q{b}] "r"(q + {b} * cols)' for b in range(min(batch, 7))
    )
    clobbers = ", ".join(f'"{reg}{i}"' for i in range(acc + 4))
    operands = (
        f'   : [w] "+&r"(w), [j] "=&r"(offset){extra}\n'
        f'   : [n] "{loc}"(cols), [ws] "r"(ws), [sx] "r"(sx), [bias] "r"(bias), [col] "{loc}"(column_offset),\n'
        f'{inputs}\n   : "cc", "memory", {clobbers});\n'
    )

    return second + assembly(lines, operands)


for n, (batch, rows, add) in enumerate(tiles):
    parts.append(
        (" if" if n == 0 else " else if")
        + f" constexpr (Batch == {batch} && Rows == {rows} && Add == {str(add).lower()}) {{\n"
    )
    if wide and add:
        # Zen 5 runs best with a shorter loop when prefetching the recurrent matrix.
        parts.append("if (prefetch_recurrent) {\n")
        parts.append(kernel(batch, rows, add, unroll_count=2, prefetch=True))
        parts.append("  return;\n  }\n")
    parts.append(
        kernel(
            batch, rows, add, unroll_count=4 if wide else 8, prefetch=add and not wide
        )
    )
    parts.append(" }\n")
parts.append(' else { static_assert(Batch == 0, "unsupported assembly tile"); }\n}\n')
Path(sys.argv[1]).write_text("".join(parts))
