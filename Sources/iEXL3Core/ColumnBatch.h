#pragma once

inline constexpr unsigned iexl3ColumnBatch(unsigned bits, unsigned rows) {
    if (bits == 16 || rows > 4) return 1;
    if (rows == 1) return bits == 4 ? 2 : 1;
    return bits == 8 && rows == 2 ? 2 : 4;
}
inline constexpr unsigned iexl3ProjectionBatch(unsigned bits, unsigned rows, unsigned height) {
    return height >= 2048 && height % 16 == 0 ? iexl3ColumnBatch(bits,rows) : 1;
}
