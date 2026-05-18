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

struct YOLOv8Detection
{
  cv::Rect bbox;
  int class_id;
  float confidence;
  bool is_valid = false;
  std::string class_name;
};

struct YOLOv8DetectionResult : public ModelResult
{
  std::vector<YOLOv8Detection> detections;
};

class YOLOv8DetectModel : public YOLOv8Base
{
public:
  YOLOv8DetectModel();
  virtual ~YOLOv8DetectModel();

  // Usage examples for running the model:
  // 1. Using the templated run method (recommended):
  //    auto result = model->run<rzv_model::YOLOv8DetectionResult>(input);
  //
  // 2. Alternatively, if you're working with the base class:
  //    auto base_result = model->run(input);
  //    auto typed_result = dynamic_cast<rzv_model::YOLOv8DetectionResult*>(base_result.get());

protected:
  // YOLOv8-Detect specific postprocess implementation
  std::unique_ptr<ModelResult> postprocess(const std::vector<cv::Mat> & output_tensors) override;

  // Number of output tensor size calculation
  int get_output_tensor_size() const override;

private:
  // YOLOv8-Detect specific helper functions
  void split_output_tensors(
    const std::vector<cv::Mat> & output_tensors, std::vector<cv::Mat> & prediction_tensors,
    std::vector<cv::Mat> & dfl_tensors);

  void postprocess_dfl_predictions(
    std::vector<cv::Mat> & prediction_tensors, std::vector<cv::Mat> & dfl_tensors,
    float * output_buf, int num_classes);

  void dfl_process(const cv::Mat & dfl_tensors, std::vector<float> & dfl_all_out);
};

}  // namespace rzv_model