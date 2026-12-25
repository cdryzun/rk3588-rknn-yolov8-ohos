#include "rga_loader.h"

#include <dlfcn.h>

#include <mutex>

#include "ohos_log.h"

namespace rknnyolo {
namespace {

constexpr const char* kLogTag = "RknnYoloNative";

constexpr const char* kRgaCandidatePaths[] = {
    "librga.so",
    "librga.z.so",
    "/vendor/lib64/passthrough/indirect/librga.z.so",
    "/vendor/lib64/librga.z.so",
    "/vendor/lib64/librga.so",
    "/system/lib64/librga.z.so",
};

template <typename Fn>
bool ResolveSym(void* h, const char* name, Fn* out) {
    dlerror();
    void* s = dlsym(h, name);
    if (s == nullptr || dlerror() != nullptr) {
        return false;
    }
    *out = reinterpret_cast<Fn>(s);
    return true;
}

}  // namespace

RgaRuntimeLoader& RgaRuntimeLoader::Instance() {
    static RgaRuntimeLoader instance;
    return instance;
}

bool RgaRuntimeLoader::EnsureLoaded() {
    static std::mutex mtx;
    std::lock_guard<std::mutex> lock(mtx);

    if (handle_ != nullptr && api_.fn_wrap_vaddr != nullptr) {
        return true;
    }
    if (attempted_) {
        return false;
    }
    attempted_ = true;

    for (const char* path : kRgaCandidatePaths) {
        dlerror();
        void* h = dlopen(path, RTLD_NOW | RTLD_LOCAL);
        if (h == nullptr) {
            continue;
        }
        RgaApiTable tbl{};
        const bool ok =
            ResolveSym(h, "wrapbuffer_virtualaddr_t", &tbl.fn_wrap_vaddr) &&
            ResolveSym(h, "imcheck_t", &tbl.fn_check) &&
            ResolveSym(h, "improcess", &tbl.fn_process) &&
            ResolveSym(h, "imcvtcolor_t", &tbl.fn_cvtcolor) &&
            ResolveSym(h, "imresize_t", &tbl.fn_resize) &&
            ResolveSym(h, "imrotate_t", &tbl.fn_rotate) &&
            ResolveSym(h, "imflip_t", &tbl.fn_flip) &&
            ResolveSym(h, "imStrError_t", &tbl.fn_str_error);
        if (!ok) {
            dlclose(h);
            continue;
        }
        handle_ = h;
        api_ = tbl;
        loaded_path_ = path;
        RKNN_LOGI(kLogTag, "Loaded RGA runtime from %{public}s", loaded_path_.c_str());
        return true;
    }

    RKNN_LOGW(kLogTag, "librga not available in current sandbox; CPU_FALLBACK will be used");
    return false;
}

}  // namespace rknnyolo
