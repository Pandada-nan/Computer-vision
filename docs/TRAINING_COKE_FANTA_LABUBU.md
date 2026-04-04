# 训练：可乐 + 芬达 + 拉布布（一个 YOLO 模型）

可以。**一个模型、三个类**很常见。类名请固定为（小写）：

| ID | 类名 | 说明 |
|----|------|------|
| 0 | `coke` | 可口可乐罐/瓶（你拍什么就标什么，别混进百事若你想区分） |
| 1 | `fanta` | 芬达罐/瓶 |
| 2 | `labubu` | 拉布布玩偶 |

程序里已把 `coke`、`fanta` 当饮料、`labubu` 当玩偶处理，与上述名字一致即可。

---

## 第一步：准备图片

1. **每类至少几十张，最好每类 100～300+**（越多、场景越丰富，越稳）。
2. **尽量均衡**：不要某一类特别多、另一类很少，否则模型会偏科。
3. **场景多样化**（很重要）：
   - 不同桌面、背景、距离（近/远）、角度（平视、俯视、斜拍）
   - 不同光照：正常光、台灯、窗边、略暗
   - **同框**：可乐和芬达同时出现、拉布布和饮料同框（和真实使用一致）
   - 轻微遮挡、手拿着罐子，可少量加
4. **分辨率**：手机/摄像头日常清晰度即可；训练时会缩放到 640。

---

## 批量导入 Labubu 原图（自动命名 + 整图标注）

原先提供的 `demo/prepare_labubu_import.py` 已从仓库移除。请手工将图片复制到 `datasets/coke_fanta_labubu/images/train/`，按需命名；在 `labels/train/` 为每张图写同名 `.txt`，拉布布可用整图框 **`2 0.5 0.5 1 1`**（与 `data.yaml` 中 labubu=2 一致）。主体很小或背景很大时，请用 LabelImg 等改框。

---

## 第二步：标注（YOLO txt 格式）

工具任选：[Roboflow](https://roboflow.com/)、[Label Studio](https://labelstud.io/)、[labelImg](https://github.com/tzutalin/labelImg)。

- 格式：每张图一个同名 `.txt`，每行  
  `class_id x_center y_center width height`  
  数值均为相对整张图的 **0～1 比例**。
- **class_id 必须与 `data.yaml` 一致**：`0=coke`，`1=fanta`，`2=labubu`。
- 框要紧贴可见的罐身/瓶身/玩偶主体，不要框太大留白。

导出若类名是中文，请在导出设置里改成英文 `coke` / `fanta` / `labubu`，或导出后批量改 yaml 与 txt 里的 id 对应关系。

---

## 第三步：划分 train / val

- 约 **80% 进 `images/train` + `labels/train`**，**20% 进 `images/val` + `labels/val`**。
- **同一张图不要同时出现在 train 和 val**。
- **各类在 train、val 里都要有一定数量**，避免 val 里某一类为 0。

目录已模板化：`datasets/coke_fanta_labubu/`（与 `data.yaml` 中 `path: .` 一致，在**该文件夹的父目录**执行训练命令时要用对路径，见下）。

---

## 第四步：训练命令

在**仓库根目录**（`cv`）执行：

```bash
pip install ultralytics
python demo/train_yolo.py --data datasets/coke_fanta_labubu/data.yaml --epochs 120 --imgsz 640
```

**想效果更好可尝试：**

| 做法 | 说明 |
|------|------|
| 更大底模 | `--model yolov8s.pt` 或 `yolov8m.pt`（更准但更慢、更吃显存） |
| 轮数 | `--epochs 150`～`200`，看 val 曲线是否还在涨 |
| 显存不够 | `--batch 8` 或 `4`，或 `--device cpu`（会慢很多） |
| 重复实验 | 固定随机种子意义不大，多看 mAP 与实机摄像头抽测 |

训练结束后在 `runs/detect/` 下找最新一次运行的 `weights/best.pt`。

---

## 第五步：接到本程序

助手/多目标时，三类都要检出：

```bash
python demo/app.py --mode webcam --model runs/detect/train/weights/best.pt ^
  --target-labels "coke,fanta,labubu" --assistant-mode --lang zh
```

只练「抓可乐」时主目标可设：

```bash
python demo/app.py --mode webcam --model runs/detect/train/weights/best.pt --target-label coke --lang zh
```

语音仍可问「可乐在哪」「芬达在哪」「拉布布在哪」；检出框的 `label` 会直接是 `coke`/`fanta`/`labubu`，比纯颜色猜牌子稳得多。

---

## 效果不好的常见原因

1. **某类样本太少或太像**（永远同一角度、同一罐）。
2. **标错类**（可乐标成 fanta）或 **id 与 yaml 不一致**。
3. **val 和 train 太像**（同场景拆两半），线上换房间就掉点——要多场景。
4. **框太松或太紧**，模型学不到清晰轮廓。
5. **epoch 太少**或 **batch 过大导致欠拟合**（可适当减 batch）。

若你愿意，可把各类大概张数、是否同框、用的标注工具发出来，再针对性改 `data.yaml` 或训练参数。
