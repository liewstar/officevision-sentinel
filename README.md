# OfficeVision Sentinel

[English](#english) | [中文](#中文)

## 中文

OfficeVision Sentinel 是一个面向办公场景的智能视频监控系统，基于 `Python + PyQt5 + OpenCV + YOLO` 构建，聚焦实时感知、行为分析和事件留痕。

### 核心能力

- 实时视频接入：支持本地视频文件与摄像头输入
- 行人检测：支持 Ultralytics YOLO 与 ONNX Runtime 推理路径
- 轨迹跟踪：多目标轨迹管理与状态维护
- 区域分析：入口区、办公区、受限区与自定义区域判定
- 人脸识别：支持 SFace 多尺度识别流程与人脸库管理
- 事件中心：告警记录、出入记录、交互记录与报表展示
- 数据存档：SQLite 持久化存储与快照留存

### 技术栈

- 桌面端：PyQt5
- 视频与视觉：OpenCV、NumPy
- 检测模型：Ultralytics YOLO / ONNX Runtime
- 配置：YAML
- 数据库：SQLite

### 快速开始

1. 安装依赖

```bash
pip install -r requirements.txt
```

2. 运行项目

```bash
python main.py
```

### 目录说明

- `main.py`：程序入口
- `app/ui/`：桌面端界面
- `app/services/pipeline.py`：核心处理流水线
- `app/algorithms/`：检测、跟踪、识别与规则模块
- `config/`：系统配置与人员配置
- `data/`：运行数据与日志

### 工程定位

该仓库定位为可持续迭代的工程化项目，重点在模块化、可配置性和可演进能力，适用于安防监控、行为分析与智慧办公场景的原型验证与功能扩展。

---

## English

OfficeVision Sentinel is an intelligent office video surveillance system built with `Python + PyQt5 + OpenCV + YOLO`, focused on real-time perception, behavior analysis, and event traceability.

### Key Features

- Real-time video input from files and cameras
- Person detection with Ultralytics YOLO and ONNX Runtime pipelines
- Multi-target tracking with stable identity states
- Region-based analysis for entry, office, restricted, and custom zones
- Face recognition workflow with SFace and gallery management
- Event center for alerts, access logs, interaction logs, and reports
- Persistent storage with SQLite and snapshot archives

### Tech Stack

- Desktop UI: PyQt5
- Vision: OpenCV, NumPy
- Detection: Ultralytics YOLO / ONNX Runtime
- Configuration: YAML
- Storage: SQLite

### Quick Start

1. Install dependencies

```bash
pip install -r requirements.txt
```

2. Run the app

```bash
python main.py
```

### Project Structure

- `main.py`: application entry point
- `app/ui/`: desktop interface
- `app/services/pipeline.py`: core processing pipeline
- `app/algorithms/`: detection, tracking, recognition, and rule engines
- `config/`: runtime and people configuration
- `data/`: runtime data and logs

### Positioning

This repository is maintained as an engineering-oriented project with a focus on modular design, configurability, and long-term extensibility for office security and behavior intelligence scenarios.
