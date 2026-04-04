# 使用 `data.v2i.yolov8`（Roboflow 超市数据集 v2）

你的目录是 **Roboflow YOLOv8 格式**，共 **21 类**（牛奶、薯片、各种罐装饮料、彩色盒子等）。许可证见 `data.v2i.yolov8/README.roboflow.txt`（CC BY 4.0）。

## 1. 不要直接用自带的 `data.yaml`

官方包里的 `train: ../train/images` 路径是错的。请用已修正的：

**`data.v2i.yolov8/data_local.yaml`**

## 2. 训练

在仓库根目录 `cv` 下：

```bash
python demo/train_yolo.py --data data.v2i.yolov8/data_local.yaml --epochs 120 --model yolov8n.pt
```

权重一般在 `runs/detect/train/weights/best.pt`（若多次训练可能是 `train2` 等目录）。

## 3. 跑主程序（与当前代码对齐）

- 模型输出的标签是 **`coca_cola_can`、`fanta_can`** 这类名字，**不是** COCO 的 `bottle`。  
- 工程里已做映射：**可乐语音** ≈ `coca_cola_can` / `pepsi_cola_can`，**芬达** ≈ `fanta_can`，**雪碧** ≈ `sprite_can`；其余类别在中文播报里会用 `demo/roboflow_market_v2.py` 里的中文表（如「蒙牛牛奶」「红牛」）。

### 助手模式（前面有什么 / 哪种饮料在哪）

在**不写一长串 `--target-labels`** 的情况下，用数据集 yaml **自动载入全部 21 类**：

```bash
python demo/app.py --mode webcam --model runs/detect/train/weights/best.pt ^
  --data-yaml data.v2i.yolov8/data_local.yaml --assistant-mode --lang zh
```

（仍可与 `--voice-control`、`--source-url` 等组合使用。）

### 主抓取目标（单手引导）

任选一类名，例如抓可乐罐：

```bash
python demo/app.py --mode webcam --model runs/detect/train/weights/best.pt ^
  --target-label coca_cola_can --lang zh
```

多类同时作为候选（置信度取最高）：

```bash
python demo/app.py ... --target-labels "coca_cola_can,fanta_can,sprite_can" ...
```

### 若你后来把 **labubu** 训进同一模型

需保证 `data.yaml` 里的 `names` 与工程里其它逻辑一致，并在语音里继续用「拉布布」。当前 **`data_local.yaml` 只有 21 类，没有 labubu**；三分类拉布布请用 `datasets/coke_fanta_labubu/data.yaml` 或合并数据集后重新生成 yaml。

## 4. 与本仓库代码的对应关系

| 模块 | 作用 |
|------|------|
| `demo/roboflow_market_v2.py` | 21 类名单、可乐/芬达/雪碧映射、中文友好名 |
| `demo/yolo_dataset_yaml.py` | 从 `data.yaml` 读取 `names`（供 `--data-yaml`） |
| `demo/app.py` | `_infer_drink_from_det`、`_is_drink_detection`、`_friendly_label` 等已支持该类数据集 |
