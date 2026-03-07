# 人脸样本目录说明

请按以下方式放置样本图片：

- `data/faces/emp_001/sample_01.jpg`
- `data/faces/visitor_001/sample_01.jpg`

然后在 `config/people.yaml` 中维护对应的 `person_code`、`name` 和 `person_type`。

当前 MVP 使用的是基于 OpenCV Haar + 简单灰度向量的占位识别方式，后续可以无缝替换为 `InsightFace`。

