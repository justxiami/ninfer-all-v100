#include "models/dexter/jpeg.h"

#include <algorithm>
#include <cstring>
#include <string>

namespace ninfer::models::dexter {
namespace {

constexpr std::array<std::uint8_t, 64> kNaturalOrder = {
    0,  1,  8,  16, 9,  2,  3,  10, 17, 24, 32, 25, 18, 11, 4,  5,  12, 19, 26, 33, 40, 48,
    41, 34, 27, 20, 13, 6,  7,  14, 21, 28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23,
    30, 37, 44, 51, 58, 59, 52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63};

constexpr int kLookBits = 10;

struct HuffmanTable {
    bool present = false;
    std::array<std::int32_t, 18> max_code{}; // left-aligned to 16 bits; 17 ends the search
    std::array<std::int32_t, 17> offset{};
    std::array<std::uint8_t, 256> symbols{};
    // By the next kLookBits bits: symbol << 8 | code length, 0 when the code is longer.
    std::array<std::uint16_t, 1 << kLookBits> look{};
    // AC codes whose extra bits also lie in those bits: value << 16 | run << 8 | total length.
    std::array<std::int32_t, 1 << kLookBits> whole{};
};

int extend(int bits, int size) { return bits < (1 << (size - 1)) ? bits - (1 << size) + 1 : bits; }

void build(HuffmanTable& table, std::span<const std::uint8_t, 16> counts,
           std::span<const std::uint8_t> symbols, bool ac) {
    table = {};
    std::copy(symbols.begin(), symbols.end(), table.symbols.begin());
    int code = 0, index = 0;
    for (int length = 1; length <= 16; ++length) {
        table.offset[length] = index - code;
        for (int i = 0; i < counts[length - 1]; ++i, ++code, ++index) {
            if (code >= (1 << length)) { throw JpegError("a JPEG Huffman table is not a prefix code"); }
            if (length > kLookBits) { continue; }
            const int first = code << (kLookBits - length), span = 1 << (kLookBits - length);
            for (int k = first; k < first + span; ++k) {
                table.look[k] = static_cast<std::uint16_t>(symbols[index] << 8 | length);
            }
        }
        table.max_code[length] = code << (16 - length);
        code <<= 1;
    }
    table.max_code[17] = 1 << 30;
    table.present      = true;
    if (!ac) { return; }
    for (int bits = 0; bits < (1 << kLookBits); ++bits) {
        const int length = table.look[bits] & 255, symbol = table.look[bits] >> 8;
        const int run = symbol >> 4, size = symbol & 15;
        if (!length || !size || length + size > kLookBits) { continue; }
        const int extra = (bits >> (kLookBits - length - size)) & ((1 << size) - 1);
        table.whole[bits] = extend(extra, size) * 65536 + (run << 8 | (length + size));
    }
}

class BitReader {
public:
    BitReader(const std::uint8_t* at, const std::uint8_t* end) : at_(at), end_(end) {}

    // At least 48 bits afterwards; zeros once the data ends at a marker.
    void fill() {
        if (count_ > 48) { return; }
        if (end_ - at_ >= 8) {
            std::uint64_t next;
            std::memcpy(&next, at_, 8);
            const std::uint64_t inverted = ~next;
            if (!((inverted - 0x0101010101010101ULL) & next & 0x8080808080808080ULL)) { // no 0xFF
                const int bytes = (64 - count_) >> 3;
                std::uint64_t big = 0;
                for (int i = 0; i < 8; ++i) { big = big << 8 | at_[i]; }
                bits_ |= big >> count_;
                at_ += bytes;
                count_ += bytes * 8;
                // The bits of a byte only partly taken belong to the next fill.
                if (count_ < 64) { bits_ &= ~std::uint64_t{0} << (64 - count_); }
                return;
            }
        }
        while (count_ <= 56) {
            std::uint64_t byte = 0;
            if (at_ < end_) {
                if (*at_ != 0xFF) {
                    byte = *at_++;
                } else if (at_ + 1 < end_ && at_[1] == 0) {
                    byte = 0xFF;
                    at_ += 2;
                } else {
                    ++missing_;
                }
            } else {
                ++missing_;
            }
            bits_ |= byte << (56 - count_);
            count_ += 8;
        }
    }

    [[nodiscard]] int peek(int n) const { return static_cast<int>(bits_ >> (64 - n)); }
    void skip(int n) {
        bits_ <<= n;
        count_ -= n;
    }
    int take(int n) {
        const int value = peek(n);
        skip(n);
        return value;
    }
    // Whether the decoded codes used bits past the data.
    [[nodiscard]] bool overrun() const { return missing_ * 8 > count_; }

    // Moves past an RSTn marker.
    void restart() {
        while (at_ + 1 < end_ && !(at_[0] == 0xFF && at_[1] >= 0xD0 && at_[1] <= 0xD7)) {
            if (at_[0] == 0xFF && at_[1] != 0 && at_[1] != 0xFF) {
                throw JpegError("a JPEG restart marker is missing");
            }
            ++at_;
        }
        if (at_ + 1 >= end_) { throw JpegError("a JPEG restart marker is missing"); }
        at_ += 2;
        bits_    = 0;
        count_   = 0;
        missing_ = 0;
    }

    // The next marker after the scan's data.
    [[nodiscard]] const std::uint8_t* marker() const {
        const std::uint8_t* p = at_ >= end_ ? end_ : at_;
        while (p + 1 < end_ && !(p[0] == 0xFF && p[1] != 0 && p[1] != 0xFF &&
                                 !(p[1] >= 0xD0 && p[1] <= 0xD7))) {
            ++p;
        }
        return p + 1 < end_ ? p : end_;
    }

private:
    const std::uint8_t* at_;
    const std::uint8_t* end_;
    std::uint64_t bits_ = 0;
    int count_ = 0, missing_ = 0;
};

int symbol(BitReader& bits, const HuffmanTable& table) {
    const int look = table.look[bits.peek(kLookBits)];
    if (look) {
        bits.skip(look & 255);
        return look >> 8;
    }
    const int next = bits.peek(16);
    int length     = kLookBits + 1;
    while (next >= table.max_code[length]) { ++length; }
    if (length > 16) { throw JpegError("a JPEG Huffman code is invalid"); }
    const int index = (next >> (16 - length)) + table.offset[length];
    bits.skip(length);
    return table.symbols[index & 255];
}

// Walks the marker segments from `at`: `visit(marker, payload)` returns false to stop.
template <class Visit>
std::size_t walk(std::span<const std::uint8_t> bytes, std::size_t at, Visit&& visit) {
    for (;;) {
        while (at < bytes.size() && bytes[at] != 0xFF) { ++at; }
        while (at + 1 < bytes.size() && bytes[at + 1] == 0xFF) { ++at; }
        if (at + 1 >= bytes.size()) { throw JpegError("a JPEG ends inside its headers"); }
        const int marker        = bytes[at + 1];
        const std::size_t start = at;
        if (marker == 0xD8 || marker == 0x01 || (marker >= 0xD0 && marker <= 0xD7) || marker == 0) {
            at += 2;
            continue;
        }
        if (marker == 0xD9) {
            visit(marker, std::span<const std::uint8_t>{});
            return start;
        }
        if (at + 4 > bytes.size()) { throw JpegError("a JPEG ends inside its headers"); }
        const std::size_t length = std::size_t(bytes[at + 2]) << 8 | bytes[at + 3];
        if (length < 2 || at + 2 + length > bytes.size()) {
            throw JpegError("a JPEG marker segment is truncated");
        }
        if (!visit(marker, bytes.subspan(at + 4, length - 2))) { return start; }
        at += 2 + length;
    }
}

struct Tables {
    std::array<HuffmanTable, 4> dc, ac;
    int restart_interval = 0;
};

void read_huffman(Tables& tables, std::span<const std::uint8_t> data) {
    while (!data.empty()) {
        if (data.size() < 17) { throw JpegError("a JPEG Huffman table is truncated"); }
        const int kind = data[0] >> 4, id = data[0] & 15;
        int total = 0;
        for (int i = 1; i <= 16; ++i) { total += data[i]; }
        if (kind > 1 || id > 3 || total > 256 || data.size() < std::size_t(17 + total)) {
            throw JpegError("a JPEG Huffman table is invalid");
        }
        build(kind ? tables.ac[id] : tables.dc[id], data.subspan(1).first<16>(),
              data.subspan(17, total), kind == 1);
        data = data.subspan(17 + total);
    }
}

int div_up(int value, int by) { return (value + by - 1) / by; }

} // namespace

JpegHeader read_jpeg_header(std::span<const std::uint8_t> bytes) {
    if (bytes.size() < 4 || bytes[0] != 0xFF || bytes[1] != 0xD8) {
        throw JpegError("a frame is no JPEG");
    }
    JpegHeader out;
    std::array<std::array<std::uint16_t, 64>, 4> quant{};
    std::array<bool, 4> has_quant{};
    std::array<int, 3> quant_id{}, ids{};
    bool jfif = false, frame = false;
    int adobe = -1;
    out.scan_begin = walk(bytes, 2, [&](int marker, std::span<const std::uint8_t> data) {
        if (marker == 0xDA) { return false; }
        if (marker == 0xD9) { throw JpegError("a JPEG has no scan"); }
        if (marker == 0xE0 && data.size() >= 5 && std::memcmp(data.data(), "JFIF", 5) == 0) {
            jfif = true;
        } else if (marker == 0xEE && data.size() >= 12 && std::memcmp(data.data(), "Adobe", 5) == 0) {
            adobe = data[11];
        } else if (marker == 0xDB) {
            while (!data.empty()) {
                const int wide = data[0] >> 4, id = data[0] & 15;
                const std::size_t size = wide ? 128 : 64;
                if (wide > 1 || id > 3 || data.size() < 1 + size) {
                    throw JpegError("a JPEG quantization table is invalid");
                }
                for (int i = 0; i < 64; ++i) {
                    quant[id][kNaturalOrder[i]] = static_cast<std::uint16_t>(
                        wide ? data[1 + 2 * i] << 8 | data[2 + 2 * i] : data[1 + i]);
                }
                has_quant[id] = true;
                data          = data.subspan(1 + size);
            }
        } else if (marker >= 0xC0 && marker <= 0xCF && marker != 0xC4 && marker != 0xC8 &&
                   marker != 0xCC) {
            if (marker > 0xC1) {
                throw JpegError("a frame is not a baseline JPEG (progressive, lossless and "
                                "arithmetic-coded JPEGs are not supported)");
            }
            if (frame || data.size() < 6 || data[0] != 8) {
                throw JpegError("a JPEG frame header is invalid");
            }
            out.height     = data[1] << 8 | data[2];
            out.width      = data[3] << 8 | data[4];
            out.components = data[5];
            if (!out.width || !out.height) { throw JpegError("a JPEG has no size"); }
            if ((out.components != 1 && out.components != 3) ||
                data.size() < std::size_t(6 + 3 * out.components)) {
                throw JpegError("a JPEG must have one or three components");
            }
            for (int i = 0; i < out.components; ++i) {
                auto& component = out.component[i];
                ids[i]          = data[6 + 3 * i];
                component.h     = data[7 + 3 * i] >> 4;
                component.v     = data[7 + 3 * i] & 15;
                quant_id[i]     = data[8 + 3 * i];
                if (component.h < 1 || component.h > 4 || component.v < 1 || component.v > 4 ||
                    quant_id[i] > 3) {
                    throw JpegError("a JPEG component is invalid");
                }
                out.h_max = std::max(out.h_max, component.h);
                out.v_max = std::max(out.v_max, component.v);
            }
            frame = true;
        }
        return true;
    });
    if (!frame) { throw JpegError("a JPEG has no frame header"); }
    // libjpeg's reading of the colour space.
    if (out.components == 3 && !jfif) {
        out.rgb = adobe >= 0 ? adobe == 0 : (ids[0] == 'R' && ids[1] == 'G' && ids[2] == 'B');
    }
    if (out.components == 1) {
        // A single component's sampling factors mean nothing: its scan is block by block.
        out.component[0].h = out.component[0].v = out.h_max = out.v_max = 1;
    }
    const int mcus_w = div_up(out.width, 8 * out.h_max), mcus_h = div_up(out.height, 8 * out.v_max);
    std::uint64_t blocks = 0;
    for (int i = 0; i < out.components; ++i) {
        auto& component = out.component[i];
        if (!has_quant[quant_id[i]]) { throw JpegError("a JPEG quantization table is missing"); }
        component.quant       = quant[quant_id[i]];
        component.width       = div_up(out.width * component.h, out.h_max);
        component.height      = div_up(out.height * component.v, out.v_max);
        component.blocks_w    = mcus_w * component.h;
        component.blocks_h    = mcus_h * component.v;
        component.first_block = static_cast<std::uint32_t>(blocks);
        blocks += std::uint64_t(component.blocks_w) * component.blocks_h;
    }
    if (blocks * 64 > (std::uint64_t{1} << (32 - kJpegCountBits))) {
        throw JpegError("a frame of " + std::to_string(out.width) + "x" +
                        std::to_string(out.height) + " pixels is too large");
    }
    out.blocks = static_cast<std::uint32_t>(blocks);
    return out;
}

std::uint32_t decode_jpeg_coefficients(std::span<const std::uint8_t> bytes,
                                       const JpegHeader& header, std::span<std::uint32_t> blocks,
                                       std::span<JpegCoefficient> coefficients) {
    if (blocks.size() < header.blocks || coefficients.size() < std::size_t(header.blocks) * 64) {
        throw std::invalid_argument("JPEG coefficient buffers are too small");
    }
    std::fill_n(blocks.begin(), header.blocks, 0u);
    Tables tables;
    std::array<int, 3> ids{};
    std::array<bool, 3> seen{};
    JpegCoefficient* out = coefficients.data();

    const auto decode_block = [&](BitReader& bits, const HuffmanTable& dc, const HuffmanTable& ac,
                                  int& previous, std::uint32_t& block) {
        JpegCoefficient* const first = out;
        bits.fill();
        const int size = symbol(bits, dc);
        if (size > 11) { throw JpegError("a JPEG coefficient is invalid"); }
        if (size) { previous += extend(bits.take(size), size); }
        // Coefficients keep 16 bits, as libjpeg's.
        if (static_cast<std::int16_t>(previous)) { *out++ = std::uint32_t(previous) << 16; }
        for (int k = 1; k < 64;) {
            bits.fill();
            if (const std::int32_t whole = ac.whole[bits.peek(kLookBits)]) {
                k += (whole >> 8) & 255;
                bits.skip(whole & 255);
                if (k > 63) { throw JpegError("a JPEG block has too many coefficients"); }
                *out++ = (std::uint32_t(whole) & 0xFFFF0000u) | kNaturalOrder[k++];
                continue;
            }
            const int code = symbol(bits, ac), run = code >> 4, bits_size = code & 15;
            if (!bits_size) {
                if (run != 15) { break; } // end of block
                k += 16;
                continue;
            }
            k += run;
            if (k > 63) { throw JpegError("a JPEG block has too many coefficients"); }
            const int value = extend(bits.take(bits_size), bits_size);
            *out++          = std::uint32_t(value) << 16 | kNaturalOrder[k++];
        }
        block = std::uint32_t(first - coefficients.data()) << kJpegCountBits |
                std::uint32_t(out - first);
    };

    const auto decode_scan = [&](std::span<const std::uint8_t> data,
                                 const std::uint8_t* begin) -> const std::uint8_t* {
        const int count = data.empty() ? 0 : data[0];
        if (count < 1 || count > header.components || data.size() < std::size_t(4 + 2 * count)) {
            throw JpegError("a JPEG scan header is invalid");
        }
        struct Part {
            int component;
            const HuffmanTable *dc, *ac;
            int previous = 0;
        };
        std::array<Part, 3> parts{};
        for (int i = 0; i < count; ++i) {
            int index = 0;
            while (index < header.components && ids[index] != data[1 + 2 * i]) { ++index; }
            const int dc = data[2 + 2 * i] >> 4, ac = data[2 + 2 * i] & 15;
            if (index == header.components || seen[index] || dc > 3 || ac > 3 ||
                !tables.dc[dc].present || !tables.ac[ac].present) {
                throw JpegError("a JPEG scan header is invalid");
            }
            seen[index] = true;
            parts[i]    = {index, &tables.dc[dc], &tables.ac[ac]};
        }
        BitReader bits(begin, bytes.data() + bytes.size());
        const bool single = count == 1;
        const auto& only  = header.component[parts[0].component];
        const int mcus_w  = single ? div_up(only.width, 8) : div_up(header.width, 8 * header.h_max);
        const int mcus_h  = single ? div_up(only.height, 8) : div_up(header.height, 8 * header.v_max);
        int until_restart = tables.restart_interval;
        for (int my = 0; my < mcus_h; ++my) {
            for (int mx = 0; mx < mcus_w; ++mx) {
                if (tables.restart_interval && until_restart-- == 0) {
                    bits.restart();
                    for (auto& part : parts) { part.previous = 0; }
                    until_restart = tables.restart_interval - 1;
                }
                for (int i = 0; i < count; ++i) {
                    auto& part       = parts[i];
                    const auto& c    = header.component[part.component];
                    const int h      = single ? 1 : c.h, v = single ? 1 : c.v;
                    std::uint32_t at = c.first_block + std::uint32_t(my * v * c.blocks_w + mx * h);
                    for (int y = 0; y < v; ++y, at += c.blocks_w) {
                        for (int x = 0; x < h; ++x) {
                            decode_block(bits, *part.dc, *part.ac, part.previous, blocks[at + x]);
                        }
                    }
                }
            }
            if (bits.overrun()) { throw JpegError("a JPEG ends inside its scan"); }
        }
        return bits.marker();
    };

    std::size_t at = 2;
    for (bool done = false; !done;) {
        std::span<const std::uint8_t> scan;
        walk(bytes, at, [&](int marker, std::span<const std::uint8_t> data) {
            if (marker == 0xC4) {
                read_huffman(tables, data);
            } else if (marker == 0xDD && data.size() >= 2) {
                tables.restart_interval = data[0] << 8 | data[1];
            } else if (marker == 0xC0 || marker == 0xC1) {
                for (int i = 0; i < header.components; ++i) { ids[i] = data[6 + 3 * i]; }
            } else if (marker == 0xDA) {
                scan = data;
                return false;
            } else if (marker == 0xD9) {
                return false;
            }
            return true;
        });
        if (scan.data() == nullptr) { break; }
        const std::uint8_t* next = decode_scan(scan, scan.data() + scan.size());
        done = std::all_of(seen.begin(), seen.begin() + header.components, [](bool b) { return b; });
        at   = std::size_t(next - bytes.data());
    }
    if (!std::all_of(seen.begin(), seen.begin() + header.components, [](bool b) { return b; })) {
        throw JpegError("a JPEG misses a component's scan");
    }
    return std::uint32_t(out - coefficients.data());
}

} // namespace ninfer::models::dexter
