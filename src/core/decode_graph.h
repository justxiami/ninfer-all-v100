#pragma once

#include <cuda_runtime.h>

#include <functional>

namespace ninfer {

class DecodeGraphDefinition {
public:
    DecodeGraphDefinition() = default;
    ~DecodeGraphDefinition();

    DecodeGraphDefinition(const DecodeGraphDefinition&)            = delete;
    DecodeGraphDefinition& operator=(const DecodeGraphDefinition&) = delete;
    DecodeGraphDefinition(DecodeGraphDefinition&& other) noexcept;
    DecodeGraphDefinition& operator=(DecodeGraphDefinition&& other) noexcept;

    void capture(cudaStream_t stream, const std::function<void()>& body);
    // Adopts a graph its owner captured itself -- the draft replay captures on several devices'
    // streams at once (one step's work spans every rank) and needs the handles the captures ended
    // with, which single-stream capture cannot produce.
    void adopt(cudaGraph_t graph) noexcept {
        reset();
        graph_ = graph;
    }
    [[nodiscard]] bool ready() const noexcept;
    void reset() noexcept;
    // The captured graph, for a caller that has to re-address a node (the draft replay rewrites the
    // attention window, which the launcher bakes into two scalar arguments).
    [[nodiscard]] cudaGraph_t handle() const noexcept { return graph_; }

private:
    friend class DecodeGraphExecutable;
    cudaGraph_t graph_ = nullptr;
};

class DecodeGraphExecutable {
public:
    DecodeGraphExecutable() = default;
    ~DecodeGraphExecutable();

    DecodeGraphExecutable(const DecodeGraphExecutable&)            = delete;
    DecodeGraphExecutable& operator=(const DecodeGraphExecutable&) = delete;
    DecodeGraphExecutable(DecodeGraphExecutable&& other) noexcept;
    DecodeGraphExecutable& operator=(DecodeGraphExecutable&& other) noexcept;

    void instantiate(const DecodeGraphDefinition& definition);
    void update(const DecodeGraphDefinition& definition);
    void upload(cudaStream_t stream);
    void launch(cudaStream_t stream);
    [[nodiscard]] bool ready() const noexcept;
    void reset() noexcept;
    [[nodiscard]] cudaGraphExec_t handle() const noexcept { return exec_; }

private:
    cudaGraphExec_t exec_ = nullptr;
};

} // namespace ninfer
