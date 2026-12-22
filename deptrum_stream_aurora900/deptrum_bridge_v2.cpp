// Project bridge using the mentor-supplied Deptrum 1.1.19 headers.
// The original precompiled mentor bridge is retained separately.
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include "deptrum/aurora900_series.h"
#include "deptrum/stream.h"

using namespace deptrum;
using namespace deptrum::stream;

namespace {
thread_local std::string error;
struct Context {
    std::shared_ptr<DeviceManager> manager;
    std::shared_ptr<Device> device;
    Stream* stream = nullptr;
    bool aligned = false;
    ~Context() {
        if (stream && device) { stream->Stop(); device->DestroyStream(stream); }
        if (device) device->Close();
    }
};
void check(int result, const char* operation) {
    if (result != 0) throw std::runtime_error(std::string(operation) + ": " + std::to_string(result));
}
}

extern "C" {
struct AuroraFrameInfo {
    uint64_t rgb_timestamp, depth_timestamp;
    int rgb_index, depth_index, rgb_format, rgb_bytes;
    int rgb_width, rgb_height, depth_width, depth_height;
};
struct AuroraCalibration {
    int rgb_width, rgb_height, depth_width, depth_height;
    float rgb_k[4], depth_k[4]; // fx,fy,cx,cy
    float rgb_distortion[14], depth_distortion[14];
    int rgb_distortion_count, depth_distortion_count;
    float rotation[9], translation_mm[3];
    int aligned, rgb_undistorted;
};

const char* aurora_error() { return error.c_str(); }
int aurora_frame_info_size() { return sizeof(AuroraFrameInfo); }
int aurora_calibration_size() { return sizeof(AuroraCalibration); }

void* aurora_open(int index, int aligned, int filter_size, int depth_correction) {
    try {
        auto ctx = std::make_unique<Context>();
        ctx->manager = DeviceManager::GetInstance();
        std::vector<DeviceInformation> devices;
        check(ctx->manager->GetDeviceList(devices), "GetDeviceList");
        if (index < 0 || index >= static_cast<int>(devices.size()))
            throw std::runtime_error("Camera not enumerated; check USB power/access");
        ctx->device = ctx->manager->CreateDevice(devices[index]);
        if (!ctx->device) throw std::runtime_error("CreateDevice returned null");
        check(ctx->device->Open(), "Open");
        check(ctx->device->SetMode(kRes640x400Ir8Bit, kRes640x400RgbYuv, kInvalid), "SetMode");
        auto aurora = std::dynamic_pointer_cast<Aurora900>(ctx->device);
        if (!aurora) throw std::runtime_error("Device is not an Aurora900-series camera");
        check(aurora->EnableDepthIrMirroring(false), "EnableDepthIrMirroring");
        check(aurora->SwitchAutoExposure(true), "SwitchAutoExposure");
        check(aurora->SetRemoveFilterSize(filter_size), "SetRemoveFilterSize");
        check(aurora->SwitchAlignedMode(aligned != 0), "SwitchAlignedMode");
        aurora->DepthCorrection(depth_correction != 0);
        check(aurora->EnableUndistortRgb(true), "EnableUndistortRgb");
        check(aurora->FilterOutRangeDepthMap(150, 4000), "FilterOutRangeDepthMap");
        check(aurora->SetLaserDriver(1.0f), "SetLaserDriver");
        check(aurora->SetIrFps(15), "SetIrFps");
        ctx->aligned = aligned != 0;
        check(ctx->device->CreateStream(ctx->stream, {StreamType::kRgb, StreamType::kDepthIr}), "CreateStream");
        if (!ctx->stream) throw std::runtime_error("CreateStream returned null");
        check(ctx->stream->Start(), "Start");
        return ctx.release();
    } catch (const std::exception& exc) { error = exc.what(); return nullptr; }
    catch (...) { error = "Unknown native camera error"; return nullptr; }
}

int aurora_calibration(void* handle, AuroraCalibration* out) {
    try {
        if (!handle || !out) throw std::runtime_error("Null calibration argument");
        auto* ctx = static_cast<Context*>(handle);
        Intrinsic ir, rgb;
        Extrinsic ext;
        check(ctx->device->GetCameraParameters(ir, rgb, ext), "GetCameraParameters");
        std::memset(out, 0, sizeof(*out));
        out->rgb_width = rgb.cols; out->rgb_height = rgb.rows;
        out->depth_width = ir.cols; out->depth_height = ir.rows;
        std::copy(rgb.focal_length, rgb.focal_length + 2, out->rgb_k);
        std::copy(rgb.principal_point, rgb.principal_point + 2, out->rgb_k + 2);
        std::copy(ir.focal_length, ir.focal_length + 2, out->depth_k);
        std::copy(ir.principal_point, ir.principal_point + 2, out->depth_k + 2);
        out->rgb_distortion_count = static_cast<int>(rgb.distortion_coeff_type);
        out->depth_distortion_count = static_cast<int>(ir.distortion_coeff_type);
        std::copy(rgb.distortion_coeffs, rgb.distortion_coeffs + 14, out->rgb_distortion);
        std::copy(ir.distortion_coeffs, ir.distortion_coeffs + 14, out->depth_distortion);
        std::copy(ext.rotation_matrix, ext.rotation_matrix + 9, out->rotation);
        std::copy(ext.translation_vector, ext.translation_vector + 3, out->translation_mm);
        out->aligned = ctx->aligned;
        out->rgb_undistorted = 1;
        return 0;
    } catch (const std::exception& exc) { error = exc.what(); return -1; }
    catch (...) { error = "Unknown calibration error"; return -1; }
}

// Exactly one SDK GetFrames call. Require both specific frame types; never
// reinterpret an IR frame as depth. Capacities are checked before every copy.
int aurora_read(void* handle, uint8_t* rgb, int rgb_capacity,
                uint16_t* depth, int depth_capacity, AuroraFrameInfo* info,
                int timeout_ms) {
    try {
        if (!handle || !rgb || !depth || !info) throw std::runtime_error("Null frame argument");
        auto* ctx = static_cast<Context*>(handle);
        StreamFrames frames;
        check(ctx->stream->GetFrames(frames, timeout_ms), "GetFrames");
        std::shared_ptr<StreamFrame> rf, df;
        for (auto& f : frames.frame_ptr) {
            if (!f || !f->data) continue;
            if (f->frame_type == kRgbFrame) rf = f;
            if (f->frame_type == kDepthFrame) df = f;
        }
        if (!rf || !df) return 1; // partial stream group, retry
        if (rf->cols <= 0 || rf->rows <= 0 || rf->size <= 0 || rf->size > rgb_capacity)
            throw std::runtime_error("Invalid RGB size/capacity");
        const int64_t pixels = static_cast<int64_t>(df->cols) * df->rows;
        if (df->cols <= 0 || df->rows <= 0 || pixels > depth_capacity ||
            df->bits_per_pixel != 16 || df->size != pixels * static_cast<int64_t>(sizeof(uint16_t)))
            throw std::runtime_error("Unexpected depth frame type, size or capacity");
        std::memset(info, 0, sizeof(*info));
        info->rgb_timestamp = rf->timestamp; info->depth_timestamp = df->timestamp;
        info->rgb_index = rf->index; info->depth_index = df->index;
        // SDK 1.1.19 leaves image_format unset for decoded 3-channel frames.
        // Its guide defines that exact packed representation as BGR uint8.
        info->rgb_format = (rf->size == static_cast<int64_t>(rf->cols) * rf->rows * 3)
                              ? 5 : static_cast<int>(rf->image_format);
        info->rgb_bytes = rf->size;
        info->rgb_width = rf->cols; info->rgb_height = rf->rows;
        info->depth_width = df->cols; info->depth_height = df->rows;
        std::memcpy(rgb, rf->data.get(), rf->size);
        std::memcpy(depth, df->data.get(), pixels * sizeof(uint16_t));
        return 0;
    } catch (const std::exception& exc) { error = exc.what(); return -1; }
    catch (...) { error = "Unknown capture error"; return -1; }
}

void aurora_close(void* handle) { delete static_cast<Context*>(handle); }
}
