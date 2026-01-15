// ********************************************************************************************************************
// Copyright [2025] Renesas Electronics Corporation and/or its licensors. All Rights Reserved.
//
// The contents of this file (the "contents") are proprietary and confidential to Renesas Electronics Corporation
// and/or its licensors ("Renesas") and subject to statutory and contractual protections.
//
// Unless otherwise expressly agreed in writing between Renesas and you: 1) you may not use, copy, modify, distribute,
// display, or perform the contents; 2) you may not use any name or mark of Renesas for advertising or publicity
// purposes or in connection with your use of the contents; 3) RENESAS MAKES NO WARRANTY OR REPRESENTATIONS ABOUT THE
// SUITABILITY OF THE CONTENTS FOR ANY PURPOSE; THE CONTENTS ARE PROVIDED "AS IS" WITHOUT ANY EXPRESS OR IMPLIED
// WARRANTY, INCLUDING THE IMPLIED WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE, AND
// NON-INFRINGEMENT; AND 4) RENESAS SHALL NOT BE LIABLE FOR ANY DIRECT, INDIRECT, SPECIAL, OR CONSEQUENTIAL DAMAGES,
// INCLUDING DAMAGES RESULTING FROM LOSS OF USE, DATA, OR PROJECTS, WHETHER IN AN ACTION OF CONTRACT OR TORT, ARISING
// OUT OF OR IN CONNECTION WITH THE USE OR PERFORMANCE OF THE CONTENTS. Third-party contents included in this file may
// be subject to different terms.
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