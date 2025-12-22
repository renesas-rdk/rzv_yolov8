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
#include "rzv_yolov8/yolov8_detect_model.hpp"

#include <algorithm>
#include <cmath>
#include <memory>
#include <opencv2/opencv.hpp>
#include <thread>

#include "rzv_model/utils.hpp"

namespace rzv_model
{

YOLOv8DetectModel::YOLOv8DetectModel() : YOLOv8Base()
{
  RCLCPP_INFO(get_logger(), "YOLOv8 Detect model instance created with default settings");

  // Default class names (can be overridden with set_class_names)
  this->class_names = {"empty"};
}

YOLOv8DetectModel::~YOLOv8DetectModel() = default;

// Split the output tensor into separate parts
void YOLOv8DetectModel::split_output_tensors(
  const std::vector<cv::Mat> & output_tensors, std::vector<cv::Mat> & prediction_tensors,
  std::vector<cv::Mat> & dfl_tensors)
{
  // For YOLOv8-Detect model, we have total 6 outputs after cutting it into multiple outputs:
  // - 0,2,4: prediction tensors
  // - 1,3,5: DFL tensors
  for (size_t i = 0; i < output_tensors.size(); ++i) {
    if (output_tensors[i].empty()) {
      RCLCPP_WARN(get_logger(), "Empty output tensor at index %zu", i);
      continue;
    }
    if (i % 2 == 0) {
      // Even index: prediction tensor
      prediction_tensors.push_back(output_tensors[i]);

      RCLCPP_DEBUG(
        get_logger(), "Prediction tensor %zu shape: [%d, %d, %d, %d]", i, output_tensors[i].size[0],
        output_tensors[i].size[1], output_tensors[i].size[2], output_tensors[i].size[3]);

    } else {
      // Odd index: DFL tensor
      dfl_tensors.push_back(output_tensors[i]);

      RCLCPP_DEBUG(
        get_logger(), "DFL tensor %zu shape: [%d, %d, %d, %d]", i, output_tensors[i].size[0],
        output_tensors[i].size[1], output_tensors[i].size[2], output_tensors[i].size[3]);
    }
  }
}

// Post-process DFL predictions
void YOLOv8DetectModel::postprocess_dfl_predictions(
  std::vector<cv::Mat> & prediction_tensors, std::vector<cv::Mat> & dfl_tensors, float * output_buf,
  int num_classes)
{
  int32_t dfl_c = 4;

  // Prepare output buffers for each scale
  size_t num_class_out[NUM_SCALES] = {
    num_classes * num_80_out, num_classes * num_40_out, num_classes * num_20_out};

  // x, y, w, h: 4 * num_out
  size_t num_dfl_out[NUM_SCALES] = {(4 * num_80_out), (4 * num_40_out), (4 * num_20_out)};

  // Create vectors for each scale
  std::vector<float> dfl_out[NUM_SCALES];
  std::vector<float> sigmoid_out[NUM_SCALES];

  // Resize vectors for each scale
  for (int i = 0; i < NUM_SCALES; ++i) {
    dfl_out[i].resize(num_dfl_out[i]);
    sigmoid_out[i].resize(num_class_out[i]);
  }

  // Create a helper to run tasks in parallel (if enabled)
  auto run_tasks = [&](size_t n, auto task) -> std::vector<std::thread> {
    std::vector<std::thread> threads;
    if (get_cpu_dfl_multi_thread()) {
      threads.reserve(n);
      for (size_t i = 0; i < n; ++i) {
        // Capture i by value, capture this pointer and refs by lambda capture
        threads.emplace_back([this, i, &task]() { task(i); });
      }
    } else {
      // Single-thread: run inline
      for (size_t i = 0; i < n; ++i) {
        task(i);
      }
    }
    return threads;
  };

  // Helper to join threads (no-op for empty vector)
  auto join_all = [](std::vector<std::thread> & threads) {
    for (auto & t : threads) {
      if (t.joinable()) t.join();
    }
  };

  // Prepare tasks
  // Each task processes one tensor, identified by its index
  // index mapping: 0 is 80x80, 1 is 40x40, 2 is 20x20

  // Prediction processing task
  auto prediction_task = [&](size_t idx) {
    const cv::Mat & tensor = prediction_tensors[idx];
    if (tensor.empty()) {
      RCLCPP_WARN(get_logger(), "Empty Prediction tensor at index %zu", idx);
      return;
    }
    if (tensor.dims != 4 || tensor.size[0] != 1) {
      RCLCPP_WARN(
        get_logger(), "Unexpected tensor format at index %zu. Dims: %d", idx, tensor.dims);
      return;
    }
    YOLOv8Base::sigmoid_process(tensor, sigmoid_out[idx], dfl_sigmoid_mode);
  };

  // DFL processing task
  auto dfl_task = [&](size_t idx) {
    const cv::Mat & tensor = dfl_tensors[idx];
    if (tensor.empty()) {
      RCLCPP_WARN(get_logger(), "Empty DFL tensor at index %zu", idx);
      return;
    }
    if (tensor.dims != 4 || tensor.size[0] != 1) {
      RCLCPP_WARN(
        get_logger(), "Unexpected tensor format at index %zu. Dims: %d", idx, tensor.dims);
      return;
    }
    dfl_process(tensor, dfl_out[idx]);
  };

  // Start dfl and predictions in parallel (if enabled)
  auto dfl_threads = run_tasks(dfl_tensors.size(), dfl_task);
  auto prediction_threads = run_tasks(prediction_tensors.size(), prediction_task);

  // Wait for predictions and DFL to finish
  join_all(dfl_threads);
  join_all(prediction_threads);

  RCLCPP_DEBUG(get_logger(), "All post-processing tasks completed");

  // Concatenate all outputs into final output buffer

  // Step 1: Concatenate DFL outputs
  // Offsets for each scale
  size_t offset_80 = 0;
  size_t offset_40 = num_80_out;
  size_t offset_20 = num_80_out + num_40_out;

  std::vector<float> dfl_all_out(dfl_c * num_grid_points);
  for (int c = 0; c < dfl_c; ++c) {
    auto out_it = dfl_all_out.begin() + c * num_grid_points;

    std::copy(
      dfl_out[0].begin() + c * num_80_out, dfl_out[0].begin() + (c + 1) * num_80_out,
      out_it + offset_80);

    std::copy(
      dfl_out[1].begin() + c * num_40_out, dfl_out[1].begin() + (c + 1) * num_40_out,
      out_it + offset_40);

    std::copy(
      dfl_out[2].begin() + c * num_20_out, dfl_out[2].begin() + (c + 1) * num_20_out,
      out_it + offset_20);
  }

  // Step 2: Concatenate Sigmoid outputs
  std::vector<float> sigmoid_all_out(num_classes * num_grid_points);

  for (int c = 0; c < num_classes; ++c) {
    auto out_it = sigmoid_all_out.begin() + c * num_grid_points;
    std::copy(
      sigmoid_out[0].begin() + c * num_80_out, sigmoid_out[0].begin() + (c + 1) * num_80_out,
      out_it + offset_80);

    std::copy(
      sigmoid_out[1].begin() + c * num_40_out, sigmoid_out[1].begin() + (c + 1) * num_40_out,
      out_it + offset_40);

    std::copy(
      sigmoid_out[2].begin() + c * num_20_out, sigmoid_out[2].begin() + (c + 1) * num_20_out,
      out_it + offset_20);
  }

  // Step 3: Concatenate outputs: dfl_all_out, sigmoid_all_out
  float * dst = output_buf;

  std::memcpy(dst, dfl_all_out.data(), dfl_all_out.size() * sizeof(float));
  dst += dfl_all_out.size();

  std::memcpy(dst, sigmoid_all_out.data(), sigmoid_all_out.size() * sizeof(float));
  dst += sigmoid_all_out.size();
  return;
}

// DFL process helper function
void YOLOv8DetectModel::dfl_process(const cv::Mat & dfl_tensors, std::vector<float> & dfl_all_out)
{
  // Validate input tensor: expect shape [1, C, H, W]
  if (dfl_tensors.dims != 4 || dfl_tensors.size[0] != 1) {
    RCLCPP_ERROR(get_logger(), "Invalid DFL tensor shape");
    return;
  }

  const int C = dfl_tensors.size[1];  // 64 (REG_MAX * coords)
  const int H = dfl_tensors.size[2];
  const int W = dfl_tensors.size[3];
  const int HW = H * W;
  const int coords = C / REG_MAX;  // expected to be 4
  const size_t total_elems = static_cast<size_t>(C) * HW;

  const float * src_ptr = dfl_tensors.ptr<float>();

  // Transpose CHW -> HWC for easier per-pixel processing
  std::vector<float> dfl_hwc(total_elems);
  for (int y = 0; y < H; ++y) {
    for (int x = 0; x < W; ++x) {
      const size_t pixel_idx = static_cast<size_t>(y) * W + x;
      for (int c = 0; c < C; ++c) {
        // src is CHW: index = c * H * W + y * W + x
        dfl_hwc[pixel_idx * C + c] = src_ptr[static_cast<size_t>(c) * HW + pixel_idx];
      }
    }
  }

  // Softmax per (REG_MAX) bucket for each pixel and each coordinate channel
  std::vector<float> softmaxed(total_elems);
  for (int y = 0; y < H; ++y) {
    for (int x = 0; x < W; ++x) {
      const size_t pixel_idx = static_cast<size_t>(y) * W + x;
      const float * pixel_base = dfl_hwc.data() + pixel_idx * C;
      float * out_base = softmaxed.data() + pixel_idx * C;

      for (int g = 0; g < coords; ++g) {
        const int offset = g * REG_MAX;
        YOLOv8Utils::softmax(pixel_base + offset, REG_MAX, out_base + offset);
      }
    }
  }

  // Apply stage_conv over each REG_MAX bucket -> produces coords values per pixel
  std::vector<float> staged(HW * coords);
  for (int y = 0; y < H; ++y) {
    for (int x = 0; x < W; ++x) {
      const size_t pixel_idx = static_cast<size_t>(y) * W + x;
      const float * pixel_soft = softmaxed.data() + pixel_idx * C;
      float * pixel_staged = staged.data() + pixel_idx * coords;

      for (int g = 0; g < coords; ++g) {
        pixel_staged[g] = YOLOv8Utils::stage_conv(pixel_soft + g * REG_MAX, REG_MAX);
      }
    }
  }

  // staged: [HW, coords]  (pixel-major)
  std::vector<float> intm_2_0(HW);
  std::vector<float> intm_2_1(HW);
  std::vector<float> intm_2_2(HW);
  std::vector<float> intm_2_3(HW);

  for (int y = 0; y < H; ++y) {
    for (int x = 0; x < W; ++x) {
      const size_t p = static_cast<size_t>(y) * W + x;
      const float * src = staged.data() + p * coords;

      intm_2_0[p] = src[0];
      intm_2_1[p] = src[1];
      intm_2_2[p] = src[2];
      intm_2_3[p] = src[3];
    }
  }

  // Stage add and sub operations
  std::vector<float> intm_3_sub_0(HW);
  std::vector<float> intm_3_sub_1(HW);
  std::vector<float> intm_3_add_0(HW);
  std::vector<float> intm_3_add_1(HW);

  YOLOv8Utils::stage_sub_0(intm_2_0, H, W, intm_3_sub_0);
  YOLOv8Utils::stage_sub_1(intm_2_1, H, W, intm_3_sub_1);
  YOLOv8Utils::stage_add_0(intm_2_2, H, W, intm_3_add_0);
  YOLOv8Utils::stage_add_1(intm_2_3, H, W, intm_3_add_1);

  // Add and sub staged results
  std::vector<float> intm_4_add_out_0(HW);
  std::vector<float> intm_4_add_out_1(HW);
  std::vector<float> intm_4_sub_out_0(HW);
  std::vector<float> intm_4_sub_out_1(HW);

  // Add & Sub
  for (size_t i = 0; i < static_cast<size_t>(HW); ++i) {
    const float sub0 = intm_3_sub_0[i];
    const float sub1 = intm_3_sub_1[i];
    const float add0 = intm_3_add_0[i];
    const float add1 = intm_3_add_1[i];

    intm_4_add_out_0[i] = sub0 + add0;
    intm_4_add_out_1[i] = sub1 + add1;
    intm_4_sub_out_0[i] = add0 - sub0;
    intm_4_sub_out_1[i] = add1 - sub1;
  }

  // Div and Mul operations
  YOLOv8Utils::stage_mul(intm_4_add_out_0.data(), H, W, 2); // divide by 2
  YOLOv8Utils::stage_mul(intm_4_add_out_1.data(), H, W, 2); // divide by 2
  YOLOv8Utils::stage_mul(intm_4_sub_out_0.data(), H, W); // no divide
  YOLOv8Utils::stage_mul(intm_4_sub_out_1.data(), H, W); // no divide

  // Build final channels in CHW (channel-major) order directly
  const int final_ch = 4;
  std::vector<float> final_output(static_cast<size_t>(final_ch) * HW, 0.0f);

  // Final channel layout:
  // Channel 0: intm_4_add_out_0
  // Channel 1: intm_4_add_out_1
  // Channel 2: intm_4_sub_out_0
  // Channel 3: intm_4_sub_out_1
  for (size_t p = 0; p < static_cast<size_t>(HW); ++p) {
    final_output[0 * HW + p] = intm_4_add_out_0[p];
    final_output[1 * HW + p] = intm_4_add_out_1[p];
    final_output[2 * HW + p] = intm_4_sub_out_0[p];
    final_output[3 * HW + p] = intm_4_sub_out_1[p];
  }

  // Copy required size to output vector (original used dfl_size / REG_MAX)
  const size_t copy_size = static_cast<size_t>(C) * HW / REG_MAX;  // equals coords * HW
  dfl_all_out.resize(copy_size);
  std::copy(final_output.begin(), final_output.begin() + copy_size, dfl_all_out.begin());
}

int YOLOv8DetectModel::get_output_tensor_size() const
{
  // For YOLOv8-Detect, output tensor size is num_classes + 4 (4 bbox coords)
  return this->num_classes + 4;
}

std::unique_ptr<ModelResult> YOLOv8DetectModel::postprocess(
  const std::vector<cv::Mat> & output_tensors)
{
  // YOLOv8-Detect output explanation:
  // - Format: Multi-scale Feature Maps (FPN) with shape [1, N, H, W]
  // - Each tensor represents detections at a different scale (typically 80×80, 40×40, and 20×20)
  //   allowing detection of objects at various sizes
  // - The N channels contain:
  //   Channels 0 - 3: Four bounding box parameters (x, y, width, height)
  //   Channels 4 - (numclasses + 3): Class probabilities for N object classes

  auto result = std::make_unique<YOLOv8DetectionResult>();

  if (output_tensors.empty()) {
    RCLCPP_ERROR(get_logger(), "Empty output from YOLOv8-Detect model");
    return result;
  }

  RCLCPP_DEBUG(get_logger(), "Processing %zu output tensors", output_tensors.size());

  // Prepare vectors for detection data
  std::vector<cv::Rect2f> bboxes;
  std::vector<float> confidences;
  std::vector<int> class_ids;
  std::vector<std::string> class_names;

  // Preparation for Post-Processing
  int num_classes = this->num_classes;  // numclass = input call

  size_t num_grid_points = this->num_grid_points;  // Total grid points across all scales

  std::vector<cv::Mat> prediction_tensors;
  std::vector<cv::Mat> dfl_tensors;
  std::vector<float> drpai_output_buf(num_inf_out);

  split_output_tensors(output_tensors, prediction_tensors, dfl_tensors);

  RCLCPP_DEBUG(get_logger(), "prediction_tensors size: %zu ", prediction_tensors.size());
  RCLCPP_DEBUG(get_logger(), "dfl_tensors size: %zu ", dfl_tensors.size());

  // Post-Processing For YOLOv8-Detect
  postprocess_dfl_predictions(
    prediction_tensors, dfl_tensors, drpai_output_buf.data(), num_classes);

  // Create Mat in channel-first format (C × N) from output buffer, then convert it to grid-first format (N × C) via transpose
  // drpai_output_buf is a flat buffer containing all predictions with shape (num_classes + 5, num_grid_points)
  cv::Mat mat_cf(this->get_output_tensor_size(), num_grid_points, CV_32F, drpai_output_buf.data());
  cv::Mat predictions;
  cv::transpose(mat_cf, predictions);

  // Apply post-processing steps on predictions such as decoding bounding boxes and class scores
  float probability = 0;
  int pred_class = -1;

  // Threshold for non-sigmoid value
  float th_prob = 0;
  if (get_dfl_sigmoid_mode() >= DFLSigmoidMode::AfterThreshold) {
    if (this->prob_threshold <= 0) {
      th_prob = -FLT_MAX;
    } else if (this->prob_threshold >= 1) {
      th_prob = FLT_MAX;
    } else {
      th_prob = logf(this->prob_threshold / (1.0f - this->prob_threshold));
    }
    RCLCPP_DEBUG(get_logger(), "Threshold for non-sigmoid value: %.2f", th_prob);
  } else {
    // Threshold for sigmoid value
    th_prob = this->prob_threshold;  // TH_PROB
  }

  for (size_t i = 0; i < num_grid_points; i++) {
    float max_pred;
    if (get_dfl_sigmoid_mode() >= DFLSigmoidMode::AfterThreshold)
      max_pred = -FLT_MAX;
    else
      max_pred = 0;

    for (int j = 0; j < num_classes; j++) {
      // Rows 0-3 contain bounding box data; class scores start from 4 to (num_classes + 3)
      float score = predictions.at<float>(i, j + 4);
      if (score > max_pred) {
        pred_class = j;
        max_pred = score;
      }
    }
    // Store the result into the list if the probability is more than the threshold
    probability = max_pred;
    if (get_dfl_sigmoid_mode() == DFLSigmoidMode::AfterArgmax)
      probability = YOLOv8Utils::sigmoid(probability);

    if (probability > th_prob) {
      float center_x = predictions.at<float>(i, 0);
      float center_y = predictions.at<float>(i, 1);
      float box_w = predictions.at<float>(i, 2);
      float box_h = predictions.at<float>(i, 3);
      RCLCPP_DEBUG(get_logger(), "probability: %.2f", probability);

      if (get_dfl_sigmoid_mode() >= DFLSigmoidMode::AfterThreshold)
        probability = YOLOv8Utils::sigmoid(probability);

      // Get class name
      std::string class_name;
      if (pred_class >= 0 && pred_class < static_cast<int>(this->class_names.size())) {
        class_name = this->class_names[pred_class];
      } else {
        RCLCPP_WARN(
          get_logger(), "Predicted class id %d is out of range, assigning default name",
          pred_class);
        class_name = "class_" + std::to_string(pred_class);
      }

      // Store detection data, bbox is the oriented bounding box
      bboxes.push_back(cv::Rect2f(center_x - box_w / 2.0f, center_y - box_h / 2.0f, box_w, box_h));
      confidences.push_back(probability);
      class_ids.push_back(pred_class);
      class_names.push_back(class_name);
    }
  }

  // Apply Non-Maximum Suppression
  std::vector<int> indices =
    Utils::non_maximum_suppression(bboxes, confidences, this->prob_threshold, this->nms_threshold);

  RCLCPP_DEBUG(get_logger(), "Number of detections after NMS: %zu", indices.size());

  // Process the kept detections
  for (int idx : indices) {
    // Convert detection to original image space
    float x1 = bboxes[idx].x;
    float y1 = bboxes[idx].y;
    float x2 = x1 + bboxes[idx].width;
    float y2 = y1 + bboxes[idx].height;

    // Map coordinates back to original image space
    cv::Point2f top_left = map_coordinates_to_original(cv::Point2f(x1, y1));
    cv::Point2f bottom_right = map_coordinates_to_original(cv::Point2f(x2, y2));

    // Calculate box width and height
    float box_w = bottom_right.x - top_left.x;
    float box_h = bottom_right.y - top_left.y;

    // Ensure box width and height are non-negative
    YOLOv8Detection detection;
    detection.bbox = cv::Rect(
      static_cast<int>(std::round(top_left.x)), static_cast<int>(std::round(top_left.y)),
      static_cast<int>(std::round(box_w)), static_cast<int>(std::round(box_h)));
    detection.class_id = class_ids[idx];
    detection.confidence = confidences[idx];
    detection.class_name = class_names[idx];
    detection.is_valid = true;

    result->detections.push_back(detection);
    RCLCPP_DEBUG(
      get_logger(), "Final detection: %s at: %2d, %d, %d, %d with score %0.2f",
      detection.class_name.c_str(), detection.bbox.x, detection.bbox.y, detection.bbox.width,
      detection.bbox.height, detection.confidence);
  }

  if (indices.empty()) {
    RCLCPP_DEBUG(get_logger(), "No detections passed NMS");
  }
  return result;
}

}  // namespace rzv_model