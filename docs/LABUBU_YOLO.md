# 用 YOLO 检测拉布布（自定义训练）

标准 COCO 预训练模型**没有** `labubu` 类。已移除 ORB 模板模式后，要在本程序里稳定识别拉布布，需要**自己训练**（或下载已含 `labubu` 类别的权重）。

若要与**可乐、芬达**一起训成一个模型，请看 **[TRAINING_COKE_FANTA_LABUBU.md](TRAINING_COKE_FANTA_LABUBU.md)** 与目录 `datasets/coke_fanta_labubu/`。

## 1. 数据

- 拍摄或收集拉布布照片：多角度、多光照、与桌面/手/饮料同框的场景更好。
- 用 [Label Studio](https://labelstud.io/)、[Roboflow](https://roboflow.com/) 或 `labelImg` 等工具画 **YOLO 格式** 矩形框，类别名设为 `labubu`（小写与程序里语音解析一致）。

若助手模式还要问「可乐在哪」，可在同一数据集中增加 `bottle`、`can`、`cup` 等类，做成**多类数据集**，训练一个模型同时检出饮料和拉布布。

## 2. 数据集布局示例

```
datasets/labubu/
  images/train/   *.jpg
  images/val/
  labels/train/   *.txt
  labels/val/
  data.yaml
```

`data.yaml` 示例（单类仅拉布布）：

```yaml
path: datasets/labubu
train: images/train
val: images/val
names:
  0: labubu
```

多类时按顺序递增 `0: ... 1: ...`。

## 3. 训练（Ultralytics）

仓库里已提供脚本与空目录模板：`datasets/labubu/`（见其中 `README.txt`）。

```bash
pip install ultralytics
python demo/train_yolo.py --data datasets/labubu/data.yaml
```

可选参数：`--epochs 100`、`--imgsz 640`、`--batch 8`（显存不够时减小）、`--device cpu` 或 `0`。

等价命令行：`yolo detect train data=datasets/labubu/data.yaml model=yolov8n.pt epochs=80 imgsz=640`

训练结束后在 `runs/detect/` 下找最新一次运行的 `weights/best.pt`。

## 4. 在本项目中使用

抓取主目标为拉布布：

```bash
python demo/app.py --mode webcam --model runs/detect/train/weights/best.pt --target-label labubu --lang zh
```

当前主程序仅加载 **`.pt`** 权重；如需 ONNX 请自行集成推理栈。

## 5. 助手模式

助手默认会关注 `bottle, can, cup, labubu`。若你的模型**没有**其中某个类，只是少检出，不会报错；若类名与默认不一致，请用 `--target-labels` 列出你数据集中真实的英文/小写类名。
