# rzv_yolov8

A ROS2 C++ package providing YOLOv8 object detection models optimized for Renesas RZ/V processors with DRP-AI acceleration support.

## Overview

This package implements YOLOv8 family models including:

* **YOLOv8 Detection**: Standard object detection with axis-aligned bounding boxes
* **YOLOv8 OBB (Oriented Bounding Box)**: Object detection with rotated bounding boxes for oriented objects
* Other YOLOv8 family model variants such as segmentation and pose estimation can be added in future releases.

The classes are designed to be used via the ``rzv_model::BaseModel`` interface (from dependency rzv_model) and override the YOLOv8-specific post-processing.

## Features

* YOLOv8 Detect model support (axis-aligned bounding boxes)
* YOLOv8 OBB model support (rotated bounding boxes)
* DFL (Distribution Focal Loss) decoding implemented in C++ (softmax + expectation)
* Optional multi-threaded CPU post-processing for DFL/sigmoid/angles and DFL sigmoid optimization modes to reduce CPU cost.

## Usage

For preparing the AI model files and converting to the DRP-AI compatible format, please refer to the:
- [Ultralytics YOLO Docs](https://docs.ultralytics.com/)
- [RUHMI MPU DRP-AI3](https://github.com/renesas/ruhmi-mpu-drp-ai3): the models must be compiled with RUHMI MPU DRP-AI3 (see `rzv_model`). The `hand_models` repository has the YOLOv8 compile script and a tutorial in `compilation/tutorial_model_compilation.md`; `chess_pieces_model/compilation/README.md` shows the steps for a YOLOv8 model end to end.

### Basic YOLOv8 Detection

```cpp
#include "rzv_yolov8/yolov8_detect_model.hpp"

// Create model instance
auto model = std::make_unique<rzv_model::YOLOv8DetectModel>();

// Configure model
std::vector<std::string> class_names = {"person", "car", "bicycle", "dog", "cat"}; // Must match model training
model->set_class_names(class_names);
model->set_confidence_threshold(0.5f);
model->set_nms_threshold(0.4f);
model->set_cpu_dfl_multi_thread(false);

// Load model
model->load("path/to/yolov8_model");

// Process image
cv::Mat bgr_image = cv::imread("image.png");
// Convert BGR → RGBA
cv::Mat rgba_image;
cv::cvtColor(bgr_image, rgba_image, cv::COLOR_BGR2RGBA);
// Convert RGBA → YUV422 YUYV
cv::Mat yuv422_image = rzv_model::Utils::rgba_to_yuv422(rgba_image, rzv_model::YUV422Format::YUYV);

// Run inference
auto object_image_input = rzv_model::ModelInput{yuv422_image, cv::Rect(0, 0, input_image.cols, input_image.rows)};
auto result = model->run<rzv_model::YOLOv8DetectionResult>(object_image_input);

// Process results
for (const auto & detection : result->detections) {
  if (detection.is_valid) {
    std::cout << "Class: " << detection.class_name << " Confidence: " << detection.confidence
              << " BBox: [" << detection.bbox.x << ", " << detection.bbox.y << ", "
              << detection.bbox.width << ", " << detection.bbox.height << "]" << std::endl;
  }
}
```

### YOLOv8 OBB Detection

```cpp
#include "rzv_yolov8/yolov8_obb_model.hpp"

// Create OBB model instance
auto obb_model = std::make_unique<rzv_model::Yolov8OBBModel>();

// Configure model
std::vector<std::string> class_names = {"ship", "plane", "vehicle"}; // Must match model training
obb_model->set_class_names(class_names);
obb_model->set_confidence_threshold(0.6f);
obb_model->set_nms_threshold(0.5f);
model->set_cpu_dfl_multi_thread(false);

// Load model
obb_model->load("path/to/yolov8_obb_model");

// Process image
cv::Mat bgr_image = cv::imread("image.png");
// Convert BGR → RGBA
cv::Mat rgba_image;
cv::cvtColor(bgr_image, rgba_image, cv::COLOR_BGR2RGBA);
// Convert RGBA → YUV422 YUYV
cv::Mat yuv422_image = rzv_model::Utils::rgba_to_yuv422(rgba_image, rzv_model::YUV422Format::YUYV);

// Run inference
auto object_image_input = rzv_model::ModelInput{yuv422_image, cv::Rect(0, 0, yuv422_image.cols, yuv422_image.rows)};
auto result = obb_model->run<rzv_model::YOLOv8OBBDetectionResult>(object_image_input);

// Process oriented bounding box results
for (const auto & detection : result->detections) {
  if (detection.is_valid) {
    cv::RotatedRect obbox = detection.obbox;
    std::cout << "Class: " << detection.class_name << " Confidence: " << detection.confidence
              << " Center: (" << obbox.center.x << ", " << obbox.center.y << ")"
              << " Size: " << obbox.size.width << "x" << obbox.size.height
              << " Angle: " << obbox.angle << std::endl;
  }
}
```

## Configuration Options

### Model Parameters

```cpp
// Set confidence threshold (0.0 - 1.0)
model->set_confidence_threshold(0.5f);

// Set NMS threshold (0.0 - 1.0)
model->set_nms_threshold(0.4f);

// Configure DFL sigmoid optimization mode
model->set_dfl_sigmoid_mode(rzv_model::DFLSigmoidMode::AfterThreshold);

// Enable/disable multi-threading for CPU DFL processing
model->set_cpu_dfl_multi_thread(true);

// Set custom class names, the size must match the model's trained classes
std::vector<std::string> custom_classes = {"class1", "class2", "class3"};
model->set_class_names(custom_classes);
```

#### DFL Sigmoid Modes and multi-threading
The package supports different sigmoid optimization modes for improved inference time:

* **InDfl**: Apply sigmoid during DFL processing
* **AfterArgmax**: Skip sigmoid in DFL, apply after argmax (reduces computation)
* **AfterThreshold**: Skip sigmoid in DFL, apply after threshold filtering (maximum optimization - default)

The package also allows enabling multi-threading for CPU-based DFL post-processing to further speed up inference on multi-core processors. Please adjust these settings based on your model size type and number of classes.

## ROS2 Integration
This package optionally provides a CMake integration module to simplify usage in ROS2
packages. When enabled, the exported CMake files allow other ROS2 nodes to link against
this model framework using `find_package(rzv_yolov8)` and `ament_target_dependencies`.

It can also be built as a standalone C++ library using
make or CMake when ROS2 dependencies (ament and other ROS packages) are removed.

## Dependencies

- rzv_model (base model interface)
- OpenCV

## License
This package is licensed under AGPLv3 according to the LICENSE of Ultralytics YOLOv8.