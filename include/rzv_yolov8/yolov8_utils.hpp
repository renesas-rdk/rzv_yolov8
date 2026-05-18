// ********************************************************************************************************************
// Copyright (C) 2026 Renesas Electronics Corporation and/or its licensors.
// SPDX-License-Identifier: AGPL-3.0-only
// ********************************************************************************************************************
#pragma once

#include <stdint.h>

#include <vector>

namespace rzv_model
{
class YOLOv8Utils
{
public:
  // Helper functions corresponding to the yolov8_*.onnx model nodes
  static void softmax(const float * input, int size, float * output);
  static float stage_conv(const float * input, int size);
  static void stage_add_0(
    const std::vector<float> & arr, int32_t h, int32_t w, std::vector<float> & out);
  static void stage_add_1(
    const std::vector<float> & arr, int32_t h, int32_t w, std::vector<float> & out);
  static void stage_sub_0(
    const std::vector<float> & arr, int32_t h, int32_t w, std::vector<float> & out);
  static void stage_sub_1(
    const std::vector<float> & arr, int32_t h, int32_t w, std::vector<float> & out);
  static void stage_mul(float * arr, int32_t h, int32_t w, int32_t mul_val, int32_t div_val = 1);
  static double sigmoid(double x);
};
}  // namespace rzv_model