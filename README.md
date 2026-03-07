# 办公区域视频监控系统 MVP

这是一个基于 `Python + PyQt5` 的最小可运行版本，目标是先跑通以下链路：

- 视频输入（摄像头 / 视频文件）
- 人员检测（优先 `Ultralytics YOLO`，失败时回退到 `OpenCV HOG`）
- 简单多目标跟踪（质心跟踪）
- 区域判定（入口区 / 办公区 / 受限区）
- 人脸识别占位实现（OpenCV Haar + 简单特征）
- 行为规则告警
- SQLite 存档
- PyQt5 界面展示

## 运行方式

1. 安装依赖：

   ```bash
   pip install -r requirements.txt
   ```

2. 运行程序：

   ```bash
   python main.py
   ```

3. 在界面中：

- 点击“打开视频”加载本地视频
- 或点击“启动摄像头”使用默认摄像头
- 点击“重载人脸库”刷新 `config/people.yaml` 对应的人脸图片

## 当前实现说明

- `app/ui/main_window.py`：主界面
- `app/workers/video_worker.py`：视频读取与后台处理线程
- `app/services/pipeline.py`：检测、跟踪、识别、规则、存档主流程
- `app/algorithms/detector.py`：YOLO / HOG 检测器
- `app/algorithms/tracker.py`：简单质心跟踪器
- `app/algorithms/face_recognition.py`：MVP 人脸识别占位模块
- `app/algorithms/rules.py`：区域行为规则判断
- `app/database.py`：SQLite 存档

## 下一步建议

建议下一轮优先做这三件事：

1. 用 `InsightFace` 替换当前占位人脸识别模块
2. 加一个 PyQt 区域绘制工具，替代手改 `config/config.yaml`
3. 把简单质心跟踪切换为 `ByteTrack`

