#include "../Sources/iEXL3Core/NGram.hpp"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <vector>

int main(int argc, char **argv) {
    using namespace iexl3::ng4;
    if (argc != 3) return 2;
    using File = std::unique_ptr<FILE, decltype(&fclose)>;
    File input(fopen(argv[1], "rb"), fclose), output(fopen(argv[2], "wbx"), fclose);
    if (!input || !output) return 3;
    constexpr size_t block = 32768;
    std::vector<uint8_t> in(block * Input), out(block * Output);
    if (fread(in.data(), 1, SourceHeader, input.get()) != SourceHeader ||
        fwrite(Magic, 1, 8, output.get()) != 8 ||
        fwrite(in.data() + SourceMeta, 1, Meta, output.get()) != Meta) return 4;
    const auto *flag = std::getenv("IEXL3_INSTALLER_PROGRESS");
    const bool report = flag && flag[0] == '1' && flag[1] == 0;
    unsigned reported = 0;
    for (size_t base = 0; base < Rows; base += block) {
        size_t rows = std::min(block, Rows - base);
        if (fread(in.data(), Input, rows, input.get()) != rows) return 5;
        pack(in.data(), out.data(), rows);
        if (fwrite(out.data(), Output, rows, output.get()) != rows) return 6;
        const unsigned percent = 95 * (base + rows) / Rows;
        if (report && percent > reported) {
            std::printf("IEXL3_STAGE packed %u\n", percent);
            std::fflush(stdout);
            reported = percent;
        }
    }
    if (fgetc(input.get()) != EOF || ferror(input.get()) || fclose(output.release())) return 7;
    return 0;
}
