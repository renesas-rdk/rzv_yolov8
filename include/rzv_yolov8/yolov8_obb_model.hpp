// ********************************************************************************************************************
// Copyright (C) 2026 Renesas Electronics Corporation and/or its licensors.
// SPDX-License-Identifier: AGPL-3.0-only
// ********************************************************************************************************************
#pragma once

#include <vector>

#include "rzv_yolov8/yolov8_base.hpp"
#include "rzv_yolov8/yolov8_utils.hpp"

namespace rzv_model
{

struct YOLOv8OBBDetection
{
  cv::RotatedRect obbox;
  int class_id;
  float confidence;
  bool is_valid = false;
  std::string class_name;
};

struct YOLOv8OBBDetectionResult : public ModelResult
{
  std::vector<YOLOv8OBBDetection> detections;
};

class YOLOv8OBBModel : public YOLOv8Base
{
public:
  YOLOv8OBBModel();
  virtual ~YOLOv8OBBModel();

  // Usage examples for running the model:
  // 1. Using the templated run method (recommended):
  //    auto result = model->run<rzv_model::YOLOv8OBBDetectionResult>(input);
  //
  // 2. Alternatively, if you're working with the base class:
  //    auto base_result = model->run(input);
  //    auto typed_result = dynamic_cast<rzv_model::YOLOv8OBBDetectionResult*>(base_result.get());

protected:
  // YOLOv8-OBB specific postprocess implementation
  std::unique_ptr<ModelResult> postprocess(const std::vector<cv::Mat> & output_tensors) override;

  // Number of output tensor size calculation
  int get_output_tensor_size() const override;

private:
  // YOLOv8-OBB specific helper functions
  void split_output_tensors(
    const std::vector<cv::Mat> & output_tensors, std::vector<cv::Mat> & prediction_tensors,
    std::vector<cv::Mat> & dfl_tensors, std::vector<cv::Mat> & angles_tensors);

  void postprocess_dfl_predictions(
    std::vector<cv::Mat> & prediction_tensors, std::vector<cv::Mat> & dfl_tensors,
    std::vector<cv::Mat> & angles_tensors, float * output_buf, int num_classes);

  void angle_process(
    const cv::Mat & angles_tensor, std::vector<float> & angle_all_out,
    std::vector<float> & angle_sin_all_out, std::vector<float> & angle_cos_all_out);

  void dfl_process(
    const cv::Mat & dfl_tensors, std::vector<float> & dfl_all_out,
    const std::vector<float> & angle_sin_out, const std::vector<float> & angle_cos_out);
};

}  // namespace rzv_model