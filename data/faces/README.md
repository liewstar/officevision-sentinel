# 人脸样本目录说明

请按以下方式放置样本图片：

- `data/faces/emp_001/sample_01.jpg`
- `data/faces/visitor_001/sample_01.jpg`

然后在 `config/people.yaml` 中维护对应的 `person_code`、`name` 和 `person_type`。

默认识别后端为 `opencv_sface`，可在 `config/config.yaml` 中切换识别配置或阈值参数。
