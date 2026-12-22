/*
 * deptrum_bridge.cpp
 * Thin C wrapper around the Deptrum Stream SDK (Aurora 930).
 * Exposes a pure-C API so Python ctypes can call it without dealing
 * with C++ name mangling, vtables, or shared_ptr ABI details.
 *
 * Uses TWO separate streams (kRgb + kDepth) because the Aurora 930 does not
 * populate depth data when using the combined kRgbd stream type.
 *
 * Build with build_deptrum.sh — produces libdeptrum_bridge.so
 */

#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include "deptrum/aurora900_series.h"
#include "deptrum/device.h"
#include "deptrum/stream.h"

using namespace deptrum;
using namespace deptrum::stream;

// ── Internal context ─────────────────────────────────────────────────────────

struct DeptrumCtx {
    std::shared_ptr<DeviceManager>   mgr;
    std::vector<DeviceInformation>   device_list;
    std::shared_ptr<Device>          device;
    Stream*                          stream       = nullptr;  // combined stream
    std::string                      dev_name;
    Intrinsic                        ir_intri;
    Intrinsic                        rgb_intri;
    Extrinsic                        extrinsic;
    bool                             intrinsics_valid = false;
};

// ── C API ─────────────────────────────────────────────────────────────────────

extern "C" {

/* Create context and scan for USB devices.
 * log_dir: directory for SDK logs (pass "" to suppress).
 * Returns NULL on fatal error. */
void* deptrum_create(const char* log_dir) {
    if (log_dir && *log_dir) {
        DeviceManager::EnableLogging(std::string(log_dir), true);
    }
    auto* ctx = new DeptrumCtx();
    ctx->mgr  = DeviceManager::GetInstance();
    ctx->mgr->RegisterDeviceConnectedCallback();
    int ret = ctx->mgr->GetDeviceList(ctx->device_list);
    if (ret != 0) {
        delete ctx;
        return nullptr;
    }
    return ctx;
}

/* Number of connected Deptrum devices. */
int deptrum_device_count(void* handle) {
    if (!handle) return 0;
    return static_cast<int>(static_cast<DeptrumCtx*>(handle)->device_list.size());
}

/* Open device at index idx.
 * Configures Aurora930 with the same parameters as the official ROS driver.
 * Returns 0 on success. */
int deptrum_open(void* handle, int idx) {
    if (!handle) return -1;
    auto* ctx = static_cast<DeptrumCtx*>(handle);
    if (idx < 0 || idx >= (int)ctx->device_list.size()) return -2;

    ctx->device = ctx->mgr->CreateDevice(ctx->device_list[idx]);
    if (!ctx->device) return -3;

    int ret = ctx->device->Open();
    if (ret != 0) return ret;

    ctx->dev_name = ctx->device->GetDeviceName();

    // Aurora930 reports depth=kInvalid for all FrameMode entries — depth is handled
    // by the kDepthIr stream type, not FrameMode.  We call SetMode with the 640x400
    // IR mode (kRes640x400Ir8Bit = 20) so the camera streams at full resolution.
    // Fall back to index 0 (320x200) if the preferred mode is not in the list.
    {
        std::vector<std::tuple<FrameMode, FrameMode, FrameMode>> modes;
        ctx->device->GetSupportedFrameMode(modes);
        if (!modes.empty()) {
            int chosen = 0;
            for (int i = 0; i < (int)modes.size(); ++i) {
                if (std::get<0>(modes[i]) == kRes640x400Ir8Bit) {
                    chosen = i;
                    break;
                }
            }
            auto [ir, rgb, d] = modes[chosen];
            ctx->device->SetMode(ir, rgb, d);
        }
    }

    // Aurora930 specific configuration.
    // Order mirrors the ROS driver (aurora900_ros2_device.cc SetDeviceParams + InitDevice)
    // with default parameter values from ros2_device.cc declarations.
    auto a9 = std::dynamic_pointer_cast<Aurora900>(ctx->device);
    if (a9) {
        a9->EnableDepthIrMirroring(false);
        a9->SwitchAutoExposure(true);          // Aurora930 always uses AE
        a9->SetRemoveFilterSize(110);
        a9->DepthCorrection(false);            // ROS driver default is false
        a9->SwitchAlignedMode(false);
        a9->FilterOutRangeDepthMap(150, 4000);
        a9->SetLaserDriver(1.0f);
        a9->SetIrFps(15);                      // ROS driver calls this after SetDeviceParams
    }

    // Cache intrinsics
    ret = ctx->device->GetCameraParameters(ctx->ir_intri, ctx->rgb_intri, ctx->extrinsic);
    ctx->intrinsics_valid = (ret == 0);

    return 0;
}

/* Start a single combined stream (kRgb + kDepthIr) — mirrors the ROS driver.
 * Returns 0 on success. */
int deptrum_start(void* handle) {
    if (!handle) return -1;
    auto* ctx = static_cast<DeptrumCtx*>(handle);
    if (!ctx->device) return -2;

    Stream* s = nullptr;
    int ret = ctx->device->CreateStream(s, {StreamType::kRgb, StreamType::kDepthIr});
    if (ret != 0 || !s) return (ret != 0) ? ret : -3;

    ret = s->Start();
    if (ret != 0) {
        ctx->device->DestroyStream(s);
        return ret;
    }
    ctx->stream = s;
    return 0;
}

/* Returns 1 if the combined stream started successfully, 0 otherwise. */
int deptrum_has_depth(void* handle) {
    if (!handle) return 0;
    return static_cast<DeptrumCtx*>(handle)->stream ? 1 : 0;
}

/* Stop and destroy the combined stream. */
int deptrum_stop(void* handle) {
    if (!handle) return -1;
    auto* ctx = static_cast<DeptrumCtx*>(handle);
    if (ctx->stream) {
        ctx->stream->Stop();
        ctx->device->DestroyStream(ctx->stream);
        ctx->stream = nullptr;
    }
    return 0;
}

/* Close device. */
void deptrum_close(void* handle) {
    if (!handle) return;
    auto* ctx = static_cast<DeptrumCtx*>(handle);

    // RegisterDeviceConnectedCallback() in deptrum_create() arms the SDK's
    // hotplug watcher on the process-wide DeviceManager singleton. It is
    // never torn down otherwise, so on an unstable link (e.g. a slip ring)
    // the SDK keeps auto-restarting the device on its own after we've
    // already closed it here — a manual disconnect from the app doesn't
    // actually stop the reconnect loop. Disable it before closing.
    if (ctx->mgr) {
        ctx->mgr->RegisterDeviceConnectedCallback(nullptr, false);
    }

    deptrum_stop(handle);
    if (ctx->device) {
        ctx->device->Close();
        ctx->device.reset();
    }
}

/* Destroy context (call after deptrum_close). */
void deptrum_destroy(void* handle) {
    if (!handle) return;
    deptrum_close(handle);
    delete static_cast<DeptrumCtx*>(handle);
}

/*
 * Grab the next frame from both streams (blocking, timeout_ms each).
 *
 * Outputs:
 *   rgb_buf      – caller-allocated buffer (at least cols*rows*3 bytes)
 *   rgb_w/h      – RGB frame dimensions
 *   rgb_size_out – actual bytes copied
 *   rgb_fmt_out  – ImageFormat: 5=BGR888, 7=YUV_NV12, 9=JPEG
 *   depth_buf    – caller-allocated buffer (uint16 mm, at least cols*rows*2 bytes)
 *   depth_w/h    – depth frame dimensions
 *
 * Returns 0 if at least one stream succeeded.
 */
int deptrum_get_frame(void* handle,
                      unsigned char*  rgb_buf,   int* rgb_w,   int* rgb_h,
                      int*            rgb_size_out, int* rgb_fmt_out,
                      unsigned short* depth_buf, int* depth_w, int* depth_h,
                      int timeout_ms) {
    if (!handle) return -1;
    auto* ctx = static_cast<DeptrumCtx*>(handle);

    if (!ctx->stream) return -2;

    StreamFrames frames;
    int ret = ctx->stream->GetFrames(frames, static_cast<uint32_t>(timeout_ms));
    if (ret != 0) return ret;


    // ── Dispatch frames from the combined stream ──────────────────────────────
    bool got_rgb = false, got_depth = false;

    for (auto& fp : frames.frame_ptr) {
        if (!fp || !fp->data) continue;

        if (!got_rgb && fp->frame_type == kRgbFrame) {
            int fmt = static_cast<int>(fp->image_format);
            if (fmt < 1 || fmt > 9) {
                int expected_bgr = fp->cols * fp->rows * 3;
                int expected_yuv = static_cast<int>(fp->cols * fp->rows * 1.5f);
                if      (fp->size == expected_bgr) fmt = 5;
                else if (fp->size == expected_yuv) fmt = 7;
                else                               fmt = 9;
            }
            if (rgb_buf && rgb_w && rgb_h && rgb_size_out && rgb_fmt_out) {
                *rgb_w        = fp->cols;
                *rgb_h        = fp->rows;
                *rgb_size_out = fp->size;
                *rgb_fmt_out  = fmt;
                std::memcpy(rgb_buf, fp->data.get(), static_cast<size_t>(fp->size));
            }
            got_rgb = true;
        }

        if (!got_depth && (fp->frame_type == kDepthFrame ||
                           (fp->bits_per_pixel == 16 &&
                            fp->frame_type != kRgbFrame &&
                            fp->size == fp->cols * fp->rows * 2))) {
            if (depth_buf && depth_w && depth_h) {
                *depth_w = fp->cols;
                *depth_h = fp->rows;
                std::memcpy(depth_buf,
                            fp->data.get(),
                            static_cast<size_t>(fp->cols * fp->rows) * sizeof(uint16_t));
            }
            got_depth = true;
        }

        if (got_rgb && got_depth) break;
    }

    return 0;
}

/*
 * Read camera intrinsics cached at deptrum_open time.
 * Returns 0 on success, -1 if not available.
 */
int deptrum_get_intrinsics(void* handle,
                           float* ir_fx, float* ir_fy, float* ir_cx, float* ir_cy,
                           int*   ir_w,  int*   ir_h,
                           float* rgb_fx, float* rgb_fy, float* rgb_cx, float* rgb_cy,
                           int*   rgb_w,  int*   rgb_h) {
    if (!handle) return -1;
    auto* ctx = static_cast<DeptrumCtx*>(handle);
    if (!ctx->intrinsics_valid) return -1;

    if (ir_fx)  *ir_fx  = ctx->ir_intri.focal_length[0];
    if (ir_fy)  *ir_fy  = ctx->ir_intri.focal_length[1];
    if (ir_cx)  *ir_cx  = ctx->ir_intri.principal_point[0];
    if (ir_cy)  *ir_cy  = ctx->ir_intri.principal_point[1];
    if (ir_w)   *ir_w   = ctx->ir_intri.cols;
    if (ir_h)   *ir_h   = ctx->ir_intri.rows;

    if (rgb_fx) *rgb_fx = ctx->rgb_intri.focal_length[0];
    if (rgb_fy) *rgb_fy = ctx->rgb_intri.focal_length[1];
    if (rgb_cx) *rgb_cx = ctx->rgb_intri.principal_point[0];
    if (rgb_cy) *rgb_cy = ctx->rgb_intri.principal_point[1];
    if (rgb_w)  *rgb_w  = ctx->rgb_intri.cols;
    if (rgb_h)  *rgb_h  = ctx->rgb_intri.rows;

    return 0;
}

/* Returns a static string with the opened device name. */
const char* deptrum_device_name(void* handle) {
    if (!handle) return "";
    return static_cast<DeptrumCtx*>(handle)->dev_name.c_str();
}

} // extern "C"
