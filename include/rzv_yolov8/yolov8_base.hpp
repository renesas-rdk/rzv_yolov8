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
#include <opencv2/opencv.hpp>
#include <vector>

#include "rzv_model/base_model.hpp"

namespace rzv_model
{

// Tuning of sigmoid timing for acceleration of CPU DFL and post processing.
//    n = 0: Do sigmoid in DFL (Original implementation)
//    n = 1: Skip sigmoid in DFL and do sigmoid after argmax in post processing. (Reduce the sigmoid time to 1/(NUM_CLASS))
//    n = 2: Skip sigmoid in DFL and do sigmoid after threshold processing in post processing.
//           (Reduce the sigmoid time to the number of the detected bounding box before NMS.)
enum class DFLSigmoidMode : int
{
  InDfl = 0,
  AfterArgmax = 1,
  AfterThreshold = 2
};

class YOLOv8Base : public BaseModel
{
public:
  YOLOv8Base();
  virtual ~YOLOv8Base();

  void set_class_names(const std::vector<std::string> & class_names);
  void set_confidence_threshold(float threshold);
  void set_nms_threshold(float threshold);
  void set_dfl_sigmoid_mode(DFLSigmoidMode mode);
  void set_cpu_dfl_multi_thread(bool enable);

  const std::vector<std::string> & get_class_names() const;
  float get_confidence_threshold() const;
  float get_nms_threshold() const;
  DFLSigmoidMode get_dfl_sigmoid_mode() const;
  bool get_cpu_dfl_multi_thread() const;

protected:
  // Override BaseModel methods
  cv::Mat preprocess(const ModelInput & input) override;
  cv::Mat fallback_preprocess(const ModelInput & input) override;

  // Sigmod function processing for DFL output tensors, same for all YOLOv8 models type
  void sigmoid_process(
    const cv::Mat & prediction_tensors, std::vector<float> & sigmoid_all_out,
    const DFLSigmoidMode mode);

  // Number of output tensor size calculation
  virtual int get_output_tensor_size() const = 0;

  // YOLOv8 specific - Number of DFL channels
  static constexpr int REG_MAX = 16;
  static constexpr int NUM_SCALES = 3;  // 3 output scales (80x80, 40x40, 20x20) for YOLOv8

  // Variables for all YOLOv8 models type
  int num_classes = 15;  // Default to DOTA 1.0 classes
  float prob_threshold = 0.5f;
  float nms_threshold = 0.5f;
  std::vector<std::string> class_names;

  // Variables for DFL processing optimization
  DFLSigmoidMode dfl_sigmoid_mode = DFLSigmoidMode::AfterThreshold;
  bool cpu_dfl_multi_thread = true;

  // Same for all YOLOv8 models type - Number of grid points for each output scale
  static constexpr size_t num_80_out = 80u * 80u;  // 80×80 grid
  static constexpr size_t num_40_out = 40u * 40u;  // 40×40 grid
  static constexpr size_t num_20_out = 20u * 20u;  // 20×20 grid
  static constexpr size_t num_grid_points =
    num_80_out + num_40_out + num_20_out;  // Total grid points

  // YOLOv8 specific members, change per model type
  size_t total_tensors;
  size_t num_inf_out;
};
}  // namespace rzv_model
