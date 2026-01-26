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
#include "rzv_yolov8/yolov8_base.hpp"

#include "rzv_yolov8/yolov8_utils.hpp"

namespace rzv_model
{
YOLOv8Base::YOLOv8Base() : BaseModel()
{
  // For YOLOv8, the padding color is (114, 114, 114)
  this->set_padding_color(cv::Scalar(114, 114, 114));

  MODEL_INFO("Initialized YOLOv8 base model");
}

YOLOv8Base::~YOLOv8Base() = default;

void YOLOv8Base::set_class_names(const std::vector<std::string> & class_names)
{
  if (this->image_size == 0) {
    MODEL_ERROR("Image size is not set. Please call set_image_size() before setting class names.");
    return;
  }

  // Set class names and update number of classes
  this->class_names = class_names;
  this->num_classes = static_cast<int>(class_names.size());
  this->total_tensors = this->get_output_tensor_size();
  this->num_inf_out =
    total_tensors * num_80_out + total_tensors * num_40_out + total_tensors * num_20_out;
  MODEL_INFO("Set {} class names for YOLOv8 model", this->num_classes);
}

void YOLOv8Base::set_confidence_threshold(float threshold)
{
  if (threshold >= 0.0f && threshold <= 1.0f) {
    this->prob_threshold = threshold;
    MODEL_INFO("Set confidence threshold to {}", threshold);
  } else {
    MODEL_WARN("Invalid confidence threshold: {} (must be between 0.0 and 1.0)", threshold);
  }
}

void YOLOv8Base::set_nms_threshold(float threshold)
{
  if (threshold >= 0.0f && threshold <= 1.0f) {
    this->nms_threshold = threshold;
    MODEL_INFO("Set MMS threshold to {}", threshold);
  } else {
    MODEL_WARN("Invalid MMS threshold: {} (must be between 0.0 and 1.0)", threshold);
  }
}

void YOLOv8Base::set_dfl_sigmoid_mode(DFLSigmoidMode mode)
{
  this->dfl_sigmoid_mode = mode;
  MODEL_INFO("Set DFL sigmoid mode to {}", static_cast<int>(this->dfl_sigmoid_mode));
}

void YOLOv8Base::set_image_size(int size)
{
  // The image sizes should be multiples of 32 and call this function before setting class names
  if (size % 32 != 0 || size <= 0) {
    MODEL_ERROR("Invalid image size: {} (must be a positive multiple of 32)", size);
    return;
  }
  
  this->image_size = size;
  this->num_80_out = (size / 8) * (size / 8);
  this->num_40_out = (size / 16) * (size / 16);
  this->num_20_out = (size / 32) * (size / 32);
  this->num_grid_points = this->num_80_out + this->num_40_out + this->num_20_out;
}

void YOLOv8Base::set_cpu_dfl_multi_thread(bool enable) { this->cpu_dfl_multi_thread = enable; }

float YOLOv8Base::get_confidence_threshold() const { return this->prob_threshold; }

float YOLOv8Base::get_nms_threshold() const { return this->nms_threshold; }

const std::vector<std::string> & YOLOv8Base::get_class_names() const { return this->class_names; }

DFLSigmoidMode YOLOv8Base::get_dfl_sigmoid_mode() const { return this->dfl_sigmoid_mode; }

bool YOLOv8Base::get_cpu_dfl_multi_thread() const { return this->cpu_dfl_multi_thread; }

cv::Mat YOLOv8Base::preprocess(const ModelInput & input) { return BaseModel::preprocess(input); }

cv::Mat YOLOv8Base::fallback_preprocess(const ModelInput & input)
{
  return BaseModel::software_preprocess(input, true, {0, 0, 0}, {1.0f, 1.0f, 1.0f});
}

void YOLOv8Base::sigmoid_process(
  const cv::Mat & prediction_tensors, std::vector<float> & sigmoid_all_out,
  const DFLSigmoidMode mode)
{
  // For the YOLOv8 prediction outputs with shape [1, num_classes, H, W]
  if (prediction_tensors.dims != 4 || prediction_tensors.size[0] != 1) {
    MODEL_ERROR("Invalid prediction tensor shape");
    return;
  }

  int c = prediction_tensors.size[1];  // number of classes
  int h = prediction_tensors.size[2];
  int w = prediction_tensors.size[3];
  int prediction_size = c * h * w;

  const float * cls = prediction_tensors.ptr<float>();

  // Resize output vector once
  sigmoid_all_out.resize(prediction_size);

  if (mode != DFLSigmoidMode::InDfl) {
    // Direct copy if sigmoid skip is enabled
    std::memcpy(sigmoid_all_out.data(), cls, prediction_size * sizeof(float));
  } else {
    // Apply sigmoid
    for (int i = 0; i < prediction_size; ++i) {
      sigmoid_all_out[i] = YOLOv8Utils::sigmoid(cls[i]);
    }
  }
}
}  // namespace rzv_model