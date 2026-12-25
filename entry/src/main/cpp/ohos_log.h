#ifndef OPI5P_OHOS_LOG_H_
#define OPI5P_OHOS_LOG_H_

#ifdef __OHOS__
#include <hilog/log.h>
#ifndef RKNN_LOG_DOMAIN
#define RKNN_LOG_DOMAIN 0x3200
#endif
#define RKNN_LOGI(tag, fmt, ...) OH_LOG_Print(LOG_APP, LOG_INFO, RKNN_LOG_DOMAIN, tag, fmt, ##__VA_ARGS__)
#define RKNN_LOGW(tag, fmt, ...) OH_LOG_Print(LOG_APP, LOG_WARN, RKNN_LOG_DOMAIN, tag, fmt, ##__VA_ARGS__)
#define RKNN_LOGE(tag, fmt, ...) OH_LOG_Print(LOG_APP, LOG_ERROR, RKNN_LOG_DOMAIN, tag, fmt, ##__VA_ARGS__)
#else
#include <cstdio>
#define RKNN_LOGI(tag, fmt, ...) std::fprintf(stderr, "[I/%s] " fmt "\n", tag, ##__VA_ARGS__)
#define RKNN_LOGW(tag, fmt, ...) std::fprintf(stderr, "[W/%s] " fmt "\n", tag, ##__VA_ARGS__)
#define RKNN_LOGE(tag, fmt, ...) std::fprintf(stderr, "[E/%s] " fmt "\n", tag, ##__VA_ARGS__)
#endif

#endif  // OPI5P_OHOS_LOG_H_
