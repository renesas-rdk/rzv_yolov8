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

#include <memory>
#include <opencv2/dnn/dnn.hpp>
#include <opencv2/opencv.hpp>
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

class Yolov8OBBModel : public YOLOv8Base
{
public:
  Yolov8OBBModel();
  virtual ~Yolov8OBBModel();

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