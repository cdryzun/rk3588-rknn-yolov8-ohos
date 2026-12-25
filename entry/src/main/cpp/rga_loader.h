#ifndef OPI5P_RGA_LOADER_H_
#define OPI5P_RGA_LOADER_H_

#include <string>

#include "im2d.h"

namespace rknnyolo {

struct RgaApiTable {
    using WrapVirtualAddrFn = rga_buffer_t (*)(void*, int, int, int, int, int);
    using ImCheckFn = IM_STATUS (*)(const rga_buffer_t,
                                    const rga_buffer_t,
                                    const rga_buffer_t,
                                    const im_rect,
                                    const im_rect,
                                    const im_rect,
                                    int);
    using ImProcessFn = IM_STATUS (*)(rga_buffer_t,
                                      rga_buffer_t,
                                      rga_buffer_t,
                                      im_rect,
                                      im_rect,
                                      im_rect,
                                      int);
    using ImCvtColorFn = IM_STATUS (*)(rga_buffer_t, rga_buffer_t, int, int, int, int);
    using ImResizeFn = IM_STATUS (*)(const rga_buffer_t, rga_buffer_t, double, double, int, int);
    using ImRotateFn = IM_STATUS (*)(const rga_buffer_t, rga_buffer_t, int, int);
    using ImFlipFn = IM_STATUS (*)(const rga_buffer_t, rga_buffer_t, int, int);
    using ImStrErrorFn = const char* (*)(IM_STATUS);

    WrapVirtualAddrFn fn_wrap_vaddr = nullptr;
    ImCheckFn fn_check = nullptr;
    ImProcessFn fn_process = nullptr;
    ImCvtColorFn fn_cvtcolor = nullptr;
    ImResizeFn fn_resize = nullptr;
    ImRotateFn fn_rotate = nullptr;
    ImFlipFn fn_flip = nullptr;
    ImStrErrorFn fn_str_error = nullptr;
};

class RgaRuntimeLoader {
public:
    static RgaRuntimeLoader& Instance();

    bool EnsureLoaded();
    const RgaApiTable& Api() const { return api_; }
    const std::string& LoadedPath() const { return loaded_path_; }

private:
    RgaRuntimeLoader() = default;
    ~RgaRuntimeLoader() = default;

    bool attempted_ = false;
    void* handle_ = nullptr;
    RgaApiTable api_{};
    std::string loaded_path_;
};

}  // namespace rknnyolo

#endif  // OPI5P_RGA_LOADER_H_
