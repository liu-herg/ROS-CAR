# Jetson Inference Shunt Pipeline 说明

本文档简单说明 `jetson_inference_shunt.py` 的运行流程。

## 整体流程

当前脚本在 Jetson Nano 上执行两级端侧推理流程：

1. 使用 OpenCV + GStreamer 打开 CSI 摄像头。
2. 在预览窗口中手动截取一张图片。
3. 将图片交给第一个 YOLOv8 TensorRT 小模型推理。
4. 如果第一个模型的最高置信度达到阈值，直接采用第一个模型结果。
5. 如果第一个模型置信度不足，再交给第二个 YOLOv8 TensorRT 小模型推理。
6. 如果第二个模型置信度达到阈值，采用第二个模型结果。
7. 如果两个端侧小模型置信度都不足，则标记为 `CLOUD_PENDING`。
8. 云端大模型接口已预留，后续部署云端模型后可以接入。

## 默认模型

```python
model1 = YOLO("/home/nvidia/data-shunt/models/yolov8n_fp16.engine")
model2 = YOLO("/home/nvidia/data-shunt/models/yolov8n_2_fp16.engine")
```

## 置信度逻辑

`CANDIDATE_THRESHOLD` 用于保留低置信度候选框，默认较低，避免低置信度结果直接变成空。

`THRESHOLD` 是第一个模型的通过阈值。

`STAGE2_THRESHOLD` 是第二个模型的通过阈值。如果没有单独设置，则默认等于 `THRESHOLD`。

低置信度检测结果不会被直接丢弃，会写入 JSON 的 `detections1`、`detections2`、`stage1_report` 和 `stage2_report` 中。

## 阶段含义

```text
STAGE1_LOCAL
  第一个小模型置信度达到阈值，直接采用第一个模型结果。

STAGE2_LOCAL
  第一个小模型置信度不足，第二个小模型置信度达到阈值。

CLOUD
  云端模型返回了有效结果。

CLOUD_PENDING
  两个端侧小模型置信度都不足，当前等待云端模型接入。
```

## 运行方式

只测试摄像头：

```bash
./run_jetson_data_shunt.sh camera-test
```

截图一次并推理一次：

```bash
./run_jetson_data_shunt.sh once
```

连续手动截图推理：

```bash
./run_jetson_data_shunt.sh repeat
```

在 `repeat` 模式下：

```text
按 Enter / Space / C：截取当前画面并推理一次
按 Q / Esc：退出程序
```

## 输出文件

默认保存到：

```text
deploy/picture/<时间>_capture.jpg
deploy/output/<时间>_result.jpg
deploy/output/<时间>_result.json
```

其中：

```text
picture 目录保存原始截图
output 目录保存带检测框的结果图和 JSON 结果
```

JSON 中包含最终阶段、最终检测结果、两个模型的候选检测结果，以及每个阶段的置信度判断信息。

