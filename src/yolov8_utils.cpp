// ********************************************************************************************************************
// Copyright (C) 2026 Renesas Electronics Corporation and/or its licensors.
// SPDX-License-Identifier: AGPL-3.0-only
// ********************************************************************************************************************
#include <algorithm>
#include <cmath>
#include <rzv_yolov8/yolov8_utils.hpp>

namespace rzv_model
{
// Refer to the /model.22/dfl/Softmax node in the yolov8_*.onnx model
void YOLOv8Utils::softmax(const float * input, int size, float * output)
{
  float max_val = *std::max_element(input, input + size);
  float sum = 0.0;

  for (int i = 0; i < size; i++) {
    output[i] = exp(input[i] - max_val);
    sum += output[i];
  }

  for (int i = 0; i < size; i++) {
    output[i] /= sum;
  }
}

// Refer to the /model.22/dfl/conv/Conv node in the yolov8_*.onnx model
float YOLOv8Utils::stage_conv(const float * input, int size)
{
  float weight[16];
  for (int i = 0; i < 16; i++) {
    weight[i] = i;
  }

  float result = 0.0;
  for (int i = 0; i < size; i++) {
    result += input[i] * weight[i];
  }

  return result;
}

// Refer to the /model.22/Add_1 node in the yolov8_*.onnx model
void YOLOv8Utils::stage_add_0(
  const std::vector<float> & arr, int32_t h, int32_t w, std::vector<float> & out)
{
  out.resize(static_cast<size_t>(h) * w);

  for (int _h = 0; _h < h; ++_h) {
    for (int _w = 0; _w < w; ++_w) {
      const float param = static_cast<float>(_w) + 0.5f;
      out[_h * w + _w] = arr[_h * w + _w] + param;
    }
  }
}

// Refer to the /model.22/Add_1 node in the yolov8_*.onnx model
void YOLOv8Utils::stage_add_1(
  const std::vector<float> & arr, int32_t h, int32_t w, std::vector<float> & out)
{
  out.resize(static_cast<size_t>(h) * w);

  for (int _h = 0; _h < h; ++_h) {
    const float param = static_cast<float>(_h) + 0.5f;
    for (int _w = 0; _w < w; ++_w) {
      out[_h * w + _w] = arr[_h * w + _w] + param;
    }
  }
}

// Refer to the /model.22/Sub_1 node in the yolov8.onnx model
void YOLOv8Utils::stage_sub_0(
  const std::vector<float> & arr, int32_t h, int32_t w, std::vector<float> & out)
{
  out.resize(static_cast<size_t>(h) * w);

  for (int _h = 0; _h < h; ++_h) {
    for (int _w = 0; _w < w; ++_w) {
      const float param = static_cast<float>(_w) + 0.5f;
      out[_h * w + _w] = param - arr[_h * w + _w];
    }
  }
}

// Refer to the /model.22/Sub_1 node in the yolov8.onnx model
void YOLOv8Utils::stage_sub_1(
  const std::vector<float> & arr, int32_t h, int32_t w, std::vector<float> & out)
{
  out.resize(static_cast<size_t>(h) * w);

  for (int _h = 0; _h < h; ++_h) {
    const float param = static_cast<float>(_h) + 0.5f;
    for (int _w = 0; _w < w; ++_w) {
      out[_h * w + _w] = param - arr[_h * w + _w];
    }
  }
}

// Refer to the /model.22/Mul_5 node in the yolov8_OBB.onnx model
void YOLOv8Utils::stage_mul(float * arr, int32_t h, int32_t w, int32_t mul_val, int32_t div_val)
{
  for (int _h = 0; _h < h; _h++) {
    for (int _w = 0; _w < w; _w++) {
      arr[_h * w + _w] = arr[_h * w + _w] * mul_val / div_val;
    }
  }
}

// Sigmoid function
double YOLOv8Utils::sigmoid(double x) { return 1.0 / (1.0 + exp(-x)); }
}  // namespace rzv_model