#pragma once

#include "artifact/materializer.h"
#include "core/device.h"
#include "models/dexter/config.h"
#include "models/qwen3_5/frontend/tokenizer.h"
#include "ninfer/startup.h"

#include <cuda_bf16.h>

#include <array>
#include <memory>
#include <string>
#include <vector>

namespace ninfer::artifact {
class Reader;
}

namespace ninfer::models::dexter {

using Matrix = const __nv_bfloat16*; // device, [outputs][inputs]
using Values = const float*;         // device

struct LayerWeights {
    Values input_norm = nullptr, mlp_norm = nullptr;
    // Gated DeltaNet: [qkv | z | gates], the gates [a | b | zeros] up to a tile of rows.
    Matrix gdn_input = nullptr, convolution = nullptr, gdn_output = nullptr;
    Values a_log = nullptr, dt_bias = nullptr, gdn_norm = nullptr;
    // Full attention: [query | gate | key | value].
    Matrix attention_input = nullptr, attention_output = nullptr;
    Values query_norm = nullptr, key_norm = nullptr;
    Matrix gate_up = nullptr, down = nullptr;
};

struct Affine {
    Matrix weight = nullptr;
    Values bias   = nullptr;
};

struct NormWeights {
    Values weight = nullptr, bias = nullptr;
};

struct VisionBlockWeights {
    NormWeights norm1, norm2;
    Affine qkv, output, up, down;
};

struct HeadWeights {
    Values weight = nullptr, bias = nullptr;
};

struct Weights {
    const __nv_bfloat16* token_embedding = nullptr; // host, [vocabulary][hidden]
    Values final_norm                    = nullptr;
    std::vector<LayerWeights> layers;
    Affine patch_embedding;
    Values position_embedding = nullptr;
    std::array<VisionBlockWeights, geometry::kVisionDepth> blocks;
    NormWeights merger_norm;
    Affine merger_up, merger_down;
    Values head_tokens = nullptr;
    HeadWeights state_projection, pointer_query, pointer_key, pointer_prompt_query, gesture, status;
    Values pointer_key_position = nullptr;
};

class Model {
public:
    ~Model();
    Model(const Model&)            = delete;
    Model& operator=(const Model&) = delete;

    [[nodiscard]] const Config& config() const noexcept { return config_; }
    [[nodiscard]] const Weights& weights() const noexcept { return weights_; }
    [[nodiscard]] const qwen3_5::frontend::Tokenizer& tokenizer() const noexcept {
        return *tokenizer_;
    }
    [[nodiscard]] const artifact::MaterializationStats& storage_stats() const noexcept {
        return backing_.stats();
    }

private:
    friend std::unique_ptr<Model> load_model(const artifact::Reader&, DeviceContext&,
                                             const StartupObserver*);
    Model() = default;

    artifact::MaterializedArtifact backing_;
    Config config_;
    Weights weights_;
    std::unique_ptr<const qwen3_5::frontend::Tokenizer> tokenizer_;
};

// Whether the artifact's text component is Dexter's.
[[nodiscard]] bool is_dexter(const artifact::Reader& reader);

// The weights go to the device in the release's precision; the token embedding table, of which a
// step reads some 150 rows, stays on the host.
[[nodiscard]] std::unique_ptr<Model> load_model(const artifact::Reader& reader,
                                                DeviceContext& device,
                                                const StartupObserver* observer = nullptr);

} // namespace ninfer::models::dexter
