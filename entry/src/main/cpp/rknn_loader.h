#ifndef OPI5P_RKNN_LOADER_H_
#define OPI5P_RKNN_LOADER_H_

#include <cstdint>
#include <string>

#include "rknn_api.h"

namespace rknnyolo {

struct RknnApiTable {
    using InitFn = int (*)(rknn_context*, void*, uint32_t, uint32_t, rknn_init_extend*);
    using DupContextFn = int (*)(rknn_context*, rknn_context*);
    using DestroyFn = int (*)(rknn_context);
    using QueryFn = int (*)(rknn_context, rknn_query_cmd, void*, uint32_t);
    using InputsSetFn = int (*)(rknn_context, uint32_t, rknn_input[]);
    using RunFn = int (*)(rknn_context, rknn_run_extend*);
    using OutputsGetFn = int (*)(rknn_context, uint32_t, rknn_output[], rknn_output_extend*);
    using OutputsReleaseFn = int (*)(rknn_context, uint32_t, rknn_output[]);
    using SetCoreMaskFn = int (*)(rknn_context, rknn_core_mask);

    InitFn init = nullptr;
    DupContextFn dup_context = nullptr;
    DestroyFn destroy = nullptr;
    QueryFn query = nullptr;
    InputsSetFn inputs_set = nullptr;
    RunFn run = nullptr;
    OutputsGetFn outputs_get = nullptr;
    OutputsReleaseFn outputs_release = nullptr;
    SetCoreMaskFn set_core_mask = nullptr;
};

// Runtime dlopen loader for librknnrt.so.
// Decouples the HAP binary from versioned SONAMEs (e.g. OHOS 6.1 v1.6.0 vs OHOS 7.0+ v2.x).
class RknnRuntimeLoader {
public:
    static RknnRuntimeLoader& Instance();

    bool EnsureLoaded(std::string* error_out = nullptr);
    const RknnApiTable& Api() const { return api_; }
    const std::string& LoadedPath() const { return loaded_path_; }

private:
    RknnRuntimeLoader() = default;
    ~RknnRuntimeLoader() = default;

    void* handle_ = nullptr;
    RknnApiTable api_{};
    std::string loaded_path_;
    std::string load_error_;
};

}  // namespace rknnyolo

#endif  // OPI5P_RKNN_LOADER_H_
