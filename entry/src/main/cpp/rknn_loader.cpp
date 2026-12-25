#include "rknn_loader.h"

#include <dlfcn.h>

#include <mutex>
#include <sstream>

#include "ohos_log.h"

namespace rknnyolo {
namespace {

constexpr const char* kLogTag = "RknnYoloNative";

// Search order: HAP-bundled library first, then system/vendor symlinks (version-agnostic).
constexpr const char* kRknnCandidatePaths[] = {
    "librknnrt.so",
    "/vendor/lib64/librknnrt.so",
    "/vendor/lib64/librknnrt.so.1",
    "/system/lib64/librknnrt.so",
    "/vendor/lib64/librknnrt_v1.6.0_ohos_arm64.so",
};

template <typename Fn>
bool ResolveSymbol(void* handle, const char* name, Fn* out, std::string* err) {
    dlerror();
    void* sym = dlsym(handle, name);
    const char* dlerr = dlerror();
    if (sym == nullptr || dlerr != nullptr) {
        if (err != nullptr) {
            *err = std::string("Missing symbol ") + name + ": " + (dlerr ? dlerr : "null");
        }
        return false;
    }
    *out = reinterpret_cast<Fn>(sym);
    return true;
}

}  // namespace

RknnRuntimeLoader& RknnRuntimeLoader::Instance() {
    static RknnRuntimeLoader instance;
    return instance;
}

bool RknnRuntimeLoader::EnsureLoaded(std::string* error_out) {
    static std::mutex load_mutex;
    std::lock_guard<std::mutex> lock(load_mutex);

    if (handle_ != nullptr && api_.init != nullptr) {
        return true;
    }

    std::ostringstream errors;
    for (const char* candidate : kRknnCandidatePaths) {
        dlerror();
        void* h = dlopen(candidate, RTLD_NOW | RTLD_LOCAL);
        if (h == nullptr) {
            const char* e = dlerror();
            errors << candidate << ": " << (e ? e : "dlopen failed") << "; ";
            continue;
        }

        RknnApiTable tbl{};
        std::string sym_err;
        const bool ok =
            ResolveSymbol(h, "rknn_init", &tbl.init, &sym_err) &&
            ResolveSymbol(h, "rknn_dup_context", &tbl.dup_context, &sym_err) &&
            ResolveSymbol(h, "rknn_destroy", &tbl.destroy, &sym_err) &&
            ResolveSymbol(h, "rknn_query", &tbl.query, &sym_err) &&
            ResolveSymbol(h, "rknn_inputs_set", &tbl.inputs_set, &sym_err) &&
            ResolveSymbol(h, "rknn_run", &tbl.run, &sym_err) &&
            ResolveSymbol(h, "rknn_outputs_get", &tbl.outputs_get, &sym_err) &&
            ResolveSymbol(h, "rknn_outputs_release", &tbl.outputs_release, &sym_err) &&
            ResolveSymbol(h, "rknn_set_core_mask", &tbl.set_core_mask, &sym_err);

        if (!ok) {
            errors << candidate << ": " << sym_err << "; ";
            dlclose(h);
            continue;
        }

        handle_ = h;
        api_ = tbl;
        loaded_path_ = candidate;
        load_error_.clear();
        RKNN_LOGI(kLogTag, "Loaded RKNN runtime from %{public}s", loaded_path_.c_str());
        return true;
    }

    load_error_ = "Failed to load librknnrt: " + errors.str();
    if (error_out != nullptr) {
        *error_out = load_error_;
    }
    RKNN_LOGE(kLogTag, "%{public}s", load_error_.c_str());
    return false;
}

}  // namespace rknnyolo
