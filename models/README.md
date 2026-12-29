# 本地模型文件

模型文件体积较大，未纳入 Git 跟踪。运行本项目前，请从上游下载并放到本目录，文件名保持不变：

| 文件名 | 用途 | 上游下载地址 |
| --- | --- | --- |
| `face_landmarker.task` | MediaPipe 人脸关键点 | <https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task> |
| `pose_landmarker_lite.task` | MediaPipe 姿态关键点 | <https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task> |
| `face_detection_yunet_2023mar.onnx` | OpenCV YuNet 人脸检测（人脸筛选/录入） | <https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx> |
| `face_recognition_sface_2021dec.onnx` | OpenCV SFace 人脸特征（人脸筛选/录入） | <https://github.com/opencv/opencv_zoo/raw/main/models/face_recognition_sface/face_recognition_sface_2021dec.onnx> |

示例：

```bash
mkdir -p models
curl -L -o models/face_landmarker.task \
  https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task
curl -L -o models/pose_landmarker_lite.task \
  https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task
curl -L -o models/face_detection_yunet_2023mar.onnx \
  https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx
curl -L -o models/face_recognition_sface_2021dec.onnx \
  https://github.com/opencv/opencv_zoo/raw/main/models/face_recognition_sface/face_recognition_sface_2021dec.onnx
```

第三方模型及代码的许可归各自上游所有，本项目不重新分发这些模型。请在下载及商业使用前核对上游仓库和模型卡片中的许可条款。
