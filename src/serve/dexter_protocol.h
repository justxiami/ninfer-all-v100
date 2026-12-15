#pragma once

// The messages of Dexter's client protocol, version 106: msgpack maps over a WebSocket. The
// release's client and its server define them (Steelman-Labs/dexter, interfaces/vla_protocol).

#include "ninfer/action.h"

#include <array>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

namespace ninfer::serve::dexter {

inline constexpr int kProtocolVersion = 106;

struct Hello {
    std::string package_version, platform;
};
struct View {
    ActionRect display, wanted;
};
struct Warmup {
    std::vector<std::uint8_t> frame;
};
struct SessionBegin {
    std::string session_id;
};
struct SessionEnd {
    std::string session_id;
};
struct Instruction {
    std::string session_id, text;
    std::int64_t frame_id = 0;
};
struct Observation {
    std::string session_id;
    std::vector<std::uint8_t> frame; // empty without an image
    CursorRow state{};
    std::int64_t frame_id = 0;
    double time           = 0;
    bool request          = false; // asks for a step
};
struct KeepAlive {};

using ClientMessage = std::variant<Hello, View, Warmup, SessionBegin, SessionEnd, Instruction,
                                   Observation, KeepAlive>;

// Throws std::invalid_argument for anything that is not a client's message.
[[nodiscard]] ClientMessage decode(std::string_view bytes);

[[nodiscard]] std::string server_config(const ActionModelInfo& model);
[[nodiscard]] std::string view_set(const ActionRect& capture);
[[nodiscard]] std::string view_refused(std::string_view reason);
[[nodiscard]] std::string warmup_done();
[[nodiscard]] std::string session_ready(std::string_view session_id);
[[nodiscard]] std::string session_ended(std::string_view session_id);
[[nodiscard]] std::string observation_ack(std::string_view session_id, std::int64_t frame_id);
[[nodiscard]] std::string actions(std::string_view session_id, const ActionStep& step,
                                  const ActionModelInfo& model, double inference_ms);

} // namespace ninfer::serve::dexter
