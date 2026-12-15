#include "models/dexter/model.h"

#include "artifact/binder.h"
#include "artifact/reader.h"
#include "artifact/views.h"

#include <stdexcept>
#include <string_view>
#include <type_traits>
#include <utility>
#include <variant>

namespace ninfer::models::dexter {
namespace {

namespace g = geometry;
using artifact::ArtifactError;
using artifact::Residency;

// The parameters of one load: each names where its resident address goes.
class Table {
public:
    explicit Table(artifact::Binder& binder) : binder_(binder) {}

    void matrix(const std::string& name, std::uint64_t rows, std::uint64_t columns, Matrix& to,
                Residency residency = Residency::Device) {
        items_.push_back({binder_.parameter(name, {rows, columns}, residency, QType::BF16), &to});
    }
    void values(const std::string& name, artifact::Shape shape, Values& to) {
        items_.push_back(
            {binder_.parameter(name, std::move(shape), Residency::Device, QType::FP32), &to});
    }
    void norm(const std::string& name, std::uint64_t width, NormWeights& to) {
        values(name, {width}, to.weight);
        values(name + "_bias", {width}, to.bias);
    }
    void affine(const std::string& name, std::uint64_t rows, std::uint64_t columns, Affine& to) {
        matrix(name, rows, columns, to.weight);
        values(name + "_bias", {rows}, to.bias);
    }
    void head(const std::string& name, std::uint64_t rows, std::uint64_t columns, HeadWeights& to) {
        values(name, {rows, columns}, to.weight);
        values(name + "_bias", {rows}, to.bias);
    }
    // Matrices of equal width one kernel reads as one, which the artifact stores in this order.
    void joined(const std::string& prefix,
                std::initializer_list<std::pair<const char*, std::uint64_t>> parts,
                std::uint64_t columns, Matrix& to) {
        for (const auto& [role, rows] : parts) {
            items_.push_back({binder_.parameter(prefix + role, {rows, columns}, Residency::Device,
                                                QType::BF16),
                              &to, role != parts.begin()->first});
        }
    }

    void resolve(const artifact::MaterializedArtifact& backing) {
        const std::byte* next = nullptr;
        for (auto& item : items_) {
            const auto view    = artifact::bind_view(item.reference, backing);
            const auto region  = contiguous_weight_region(view);
            const auto size    = region.parent->geometry.format == QType::FP32 ? 4u : 2u;
            const auto* at     = region.parent->data + region.begin * size;
            if (region.parent->geometry.layout != QuantLayout::Contiguous || !region.parent->data) {
                throw ArtifactError(item.reference.name + ": not a resident contiguous tensor");
            }
            if (item.follows) {
                if (at != next) {
                    throw ArtifactError(item.reference.name +
                                        ": must lie right after the matrix it is computed with");
                }
            } else {
                std::visit([&](auto* to) { *to = reinterpret_cast<std::remove_pointer_t<
                                               decltype(to)>>(at); },
                           item.to);
            }
            next = at + (region.end - region.begin) * size;
        }
    }

private:
    struct Item {
        artifact::ParameterReference reference;
        std::variant<Matrix*, Values*> to;
        bool follows = false;
    };
    artifact::Binder& binder_;
    std::vector<Item> items_;
};

void bind_text(Table& t, const TextConfig& config, Weights& w) {
    t.matrix("text/token_embedding", config.vocab_size, g::kHidden, w.token_embedding,
             Residency::Host);
    t.values("text/final_norm", {g::kHidden}, w.final_norm);
    w.layers.resize(g::kLayers);
    for (int i = 0; i < g::kLayers; ++i) {
        const std::string p = "text/layers/" + std::to_string(i) + "/";
        auto& layer         = w.layers[i];
        t.values(p + "input_norm", {g::kHidden}, layer.input_norm);
        t.values(p + "mlp_norm", {g::kHidden}, layer.mlp_norm);
        if (config.full_attention[i]) {
            const std::string a = p + "attention/";
            constexpr int wide = g::kHeads * g::kHeadDim, narrow = g::kKvHeads * g::kHeadDim;
            t.joined(a, {{"query", wide}, {"gate", wide}, {"key", narrow}, {"value", narrow}},
                     g::kHidden, layer.attention_input);
            t.values(a + "query_norm", {g::kHeadDim}, layer.query_norm);
            t.values(a + "key_norm", {g::kHeadDim}, layer.key_norm);
            t.matrix(a + "output", g::kHidden, wide, layer.attention_output);
        } else {
            const std::string a = p + "gdn/";
            constexpr int inner = g::kGdnInner;
            t.joined(a, {{"qkv", 3 * inner}, {"z", inner}}, g::kHidden, layer.gdn_input);
            t.joined(a, {{"a", g::kGdnHeads}, {"b", g::kGdnHeads}}, g::kHidden, layer.gdn_gates);
            t.values(a + "a_log", {g::kGdnHeads}, layer.a_log);
            t.values(a + "dt_bias", {g::kGdnHeads}, layer.dt_bias);
            t.matrix(a + "convolution", g::kConvTaps, 3 * inner, layer.convolution);
            t.values(a + "norm", {g::kGdnDim}, layer.gdn_norm);
            t.matrix(a + "output", g::kHidden, inner, layer.gdn_output);
        }
        t.matrix(p + "mlp/gate_up", 2 * g::kWidth, g::kHidden, layer.gate_up);
        t.matrix(p + "mlp/down", g::kHidden, g::kWidth, layer.down);
    }
    const std::string p = "text/policy/";
    constexpr int status = g::kStatusTokens * g::kHidden, action = g::kActionTokens * g::kHidden;
    t.values(p + "head_tokens", {g::kHeadTokens, g::kHidden}, w.head_tokens);
    t.head(p + "state_projection", g::kHidden, g::kStateDim, w.state_projection);
    t.head(p + "pointer_query", g::kPointerDim, action, w.pointer_query);
    t.head(p + "pointer_key", g::kPointerDim, g::kHidden, w.pointer_key);
    t.values(p + "pointer_key_position", {g::kPointerDim, 2}, w.pointer_key_position);
    t.head(p + "pointer_prompt_query", g::kPointerDim, g::kHidden, w.pointer_prompt_query);
    t.head(p + "gesture", g::kGestures, action, w.gesture);
    t.head(p + "status", g::kStatuses, status, w.status);
}

void bind_vision(Table& t, Weights& w) {
    t.affine("vision/patch_embedding", g::kVisionDim, g::kPatchValues, w.patch_embedding);
    t.values("vision/position_embedding", {g::kPositionSide * g::kPositionSide, g::kVisionDim},
             w.position_embedding);
    for (int i = 0; i < g::kVisionDepth; ++i) {
        const std::string p = "vision/blocks/" + std::to_string(i) + "/";
        auto& block         = w.blocks[i];
        t.norm(p + "norm1", g::kVisionDim, block.norm1);
        t.norm(p + "norm2", g::kVisionDim, block.norm2);
        t.affine(p + "attention/qkv", 3 * g::kVisionDim, g::kVisionDim, block.qkv);
        t.affine(p + "attention/output", g::kVisionDim, g::kVisionDim, block.output);
        t.affine(p + "mlp/up", g::kVisionWidth, g::kVisionDim, block.up);
        t.affine(p + "mlp/down", g::kVisionDim, g::kVisionWidth, block.down);
    }
    t.norm("vision/merger/norm", g::kVisionDim, w.merger_norm);
    t.affine("vision/merger/up", g::kMerged, g::kMerged, w.merger_up);
    t.affine("vision/merger/down", g::kHidden, g::kMerged, w.merger_down);
}

} // namespace

Model::~Model() = default;

bool is_dexter(const artifact::Reader& reader) {
    const auto& components = reader.directory().components;
    const auto text        = components.find("text");
    if (text == components.end()) { return false; }
    const auto& config = text->second.config;
    return config.is_object() && config.contains("architectures") &&
           config.at("architectures").is_array() && config.at("architectures").size() == 1 &&
           config.at("architectures")[0] == "DexterPolicy";
}

std::unique_ptr<Model> load_model(const artifact::Reader& reader, DeviceContext& device,
                                  const StartupObserver* observer) {
    if (!is_dexter(reader)) {
        throw ArtifactError("the artifact's text component is not DexterPolicy");
    }
    std::unique_ptr<Model> model(new Model());
    model->config_ = parse_config(reader.directory().component("text").config,
                                  reader.directory().component("vision").config);
    artifact::Binder binder(reader);
    const auto resource = [&](std::string_view role) {
        const auto bytes = binder.host_object(binder.resource("text", role));
        return std::string_view(reinterpret_cast<const char*>(bytes.data()), bytes.size());
    };
    model->tokenizer_ = std::make_unique<const qwen3_5::frontend::Tokenizer>(
        qwen3_5::frontend::TokenizerResources{resource("tokenizer.json"),
                                              resource("tokenizer_config.json"),
                                              resource("generation_config.json")});
    if (model->tokenizer_->vocab_size() > model->config_.text.vocab_size) {
        throw ArtifactError("the tokenizer has more tokens than the embedding table has rows");
    }
    Table table(binder);
    bind_text(table, model->config_.text, model->weights_);
    bind_vision(table, model->weights_);
    auto plan       = std::move(binder).finish();
    model->backing_ = artifact::materialize(reader, std::move(plan), device, observer, nullptr, {});
    table.resolve(model->backing_);
    return model;
}

} // namespace ninfer::models::dexter
