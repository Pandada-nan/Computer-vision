# COMP5523 Group Project - Interactive Vision-Assisted Object Grasping

本项目实现一个面向视障辅助场景的交互式抓取引导系统，核心目标是通过摄像头实时估计“手-目标物体”的相对位置，并输出语音引导指令，帮助用户完成抓取。

公开仓库：[Pandada-nan/Computer-vision](https://github.com/Pandada-nan/Computer-vision)

## 项目结构

- `demo/app.py`：主入口，支持 `webcam` / `synthetic` 模式（实时引导 + 可选持续问答）
- `demo/app_snapshot_photo.py`：**独立**「先拍照再识别」模式，适合演示台固定摆拍、弱网或远距离画面不稳定时使用
- `demo/detectors.py`：目标检测（**Ultralytics YOLO `.pt` 权重**）
- `demo/hand_tracker.py`：MediaPipe 手部关键点检测
- `demo/guidance.py`：相对位置到动作指令的策略引擎
- `demo/speech.py`：离线语音播报
- `demo/evaluate_log.py`：日志评估脚本
- `data.v2i.yolov8/`：Roboflow 超市数据集；**21 类**见 `data_local.yaml`；**严格 21 类**见 `data_local_21_strict.yaml`；**22 类（含 `labubu`）**见 `data_local_22.yaml`
- `docs/COMP5523_小组作业详细执行方案.md`：任务拆解、分工、时间线与评估方案

**关于 ONNX：** 本仓库**未内置** ONNX 推理后端。日常只需使用 **`.pt`**；若在命令行把 `--model` 指到 **`.onnx`**，程序会报错并提示改用 `.pt`。若你将来要在边缘设备上用 ONNX Runtime 部署，需要自行接入推理代码（本仓库不提供）。

## 运行环境

- 系统：Windows 10/11
- Python：3.10+

创建虚拟环境并安装依赖：

```bash
py -3.10 -m venv .venv310
.venv310\Scripts\activate
pip install -r demo/requirements.txt
```

## 三种演示场景（手机摄像头 + 语音）

以下命令假定你在**电脑**上运行，视频来自**手机**（DroidCam / Iriun 等）。请把占位符换成你手机 App 里显示的 **局域网 IP** 和 **端口**（DroidCam 常见为 `4747`，视频路径常见为 `/video`，以 App 为准）：

- `--source-url "http://你的手机局域网IP:端口/video"`（把 **IP、端口** 换成手机 DroidCam / Iriun 等 App 里显示的数值，勿照抄他人设备。）

`--model` 指向本仓库中的 `best.pt`（若你本地目录层级不同，按实际 `runs/.../weights/best.pt` 修改）。Vosk 模型需自行下载解压到 `models/...`（见下文「持续语音命令控制」）。在仓库根目录执行时可加一行 `cd` 指向你的克隆路径。

### 1) 拍照识别模式（`app_snapshot_photo.py`）

流程：先说唤醒词，再触发「识别前方物体」→ 可多帧投票；之后可问「XXX 在哪」（沿用**上一次**识别结果，不重复拍照）、「我拿的是 XXX 吗」（会**再拍**一次确认）。

```bash
cd /path/to/Computer-vision
python demo/app_snapshot_photo.py --model "runs/detect/runs/detect/train7/weights/best.pt" --source-url "http://你的手机局域网IP:端口/video" --flip none --voice-control --vosk-model "models/vosk-model-cn-0.22" --vosk-model-en "models/vosk-model-en-us-0.22" --wake-word "小助理,hello" --lang zh
```

- `--model` 与类别数一致即可（例如 22 类可用 `train7`，21 类可用 `train9`）。
- 可调：`--snapshot-burst`、`--snapshot-vote-min`；快照目录 `--snapshot-save-dir`（默认 `demo/snapshots`）。

### 2) 21 类：饮料 / 薯片等（**不含 labubu**）

```bash
cd /path/to/Computer-vision
python demo/app.py --mode webcam --assistant-mode --voice-control --model "runs/detect/runs/detect/train9/weights/best.pt" --data-yaml "data.v2i.yolov8/data_local_21_strict.yaml" --wake-word "小助理,hello" --vosk-model "models/vosk-model-cn-0.22" --vosk-model-en "models/vosk-model-en-us-0.22" --lang zh --flip none --source-url "http://你的手机局域网IP:端口/video" --priority stable --log-file "demo/session_log_voice_21class.csv"
```

若你的 21 类训练与 `data_local.yaml`（非 strict）一致，可将 `--data-yaml` 改为 `data.v2i.yolov8/data_local.yaml`。

### 3) 22 类（**含 labubu**）

```bash
cd /path/to/Computer-vision
python demo/app.py --mode webcam --assistant-mode --voice-control --model "runs/detect/runs/detect/train7/weights/best.pt" --data-yaml "data.v2i.yolov8/data_local_22.yaml" --wake-word "小助理,hello" --vosk-model "models/vosk-model-cn-0.22" --vosk-model-en "models/vosk-model-en-us-0.22" --lang zh --flip none --perspective camera --source-url "http://你的手机局域网IP:端口/video" --log-file "demo/session_log_voice_normal.csv"
```

`data_local_22.yaml` 中最后一类为 `labubu`（id 21），须与 22 类权重一致。

---

## 运行方式

### 1) 合成场景（用于验证引导逻辑）

```bash
python demo/app.py --mode synthetic
```

控制键：
- `W/A/S/D`：移动手部点
- `R`：随机重置目标点
- `Q`：退出

### 2) 摄像头 + YOLO（默认 COCO 预训练）

```bash
python demo/app.py --mode webcam --model yolov8n.pt --target-label bottle --lang zh
```

`--target-label` 必须是当前模型里存在的类名（COCO 如 `cup`、`bottle`）。多类候选：

```bash
python demo/app.py --mode webcam --model yolov8n.pt --target-labels "bottle,can,cup" --lang zh
```

### 3) 自定义 `.pt` 权重（非 COCO）

使用你自己训练的 `best.pt` 时，`--target-label` / `--target-labels` / `--data-yaml` 须与模型里真实的类名一致（小写、与数据集 `names` 一致）。

## 评估与日志

主程序默认记录 `demo/session_log.csv`，包含每帧检测状态、距离、指令和 FPS。

评估命令：

```bash
python demo/evaluate_log.py --log-file demo/session_log.csv --grasp-threshold 70
```

输出指标：
- 目标检测率
- 手部检测率
- 平均手-目标距离
- 首次进入抓取阈值的帧索引（time-to-reach）

## 机制说明（简要）

1. 目标检测：YOLO（Ultralytics `.pt`）得到目标框中心。  
2. 手部跟踪：获取手部关键点（使用食指指尖作为操作点）。  
3. 空间估计：计算手部点和目标点的 `dx/dy/distance`。  
4. 引导策略：将空间关系转为离散动作指令（left/right/up/down/forward/stop）。  
5. 语音反馈：按冷却时间节流播报，避免重复语音干扰。  

## 语言设置

- 英文：`--lang en`
- 中文：`--lang zh`

示例（中文播报）：

```bash
python demo/app.py --mode webcam --model yolov8n.pt --target-label bottle --lang zh
```

若系统未安装中文语音包，程序仍可运行，但可能退回英文音色。

## 摄像头方向调整

主程序与拍照模式默认 **`--flip none`**（避免手机流左右与真实摆放不一致）。若你本机画面左右反了，再改为 `horizontal`。

### 前置/后置摄像头配置

**普通引导模式（非 assistant-mode）**：
- **前置摄像头**：请设置 `--flip horizontal`
- **后置摄像头**：请设置 `--flip none`

**启用 assistant-mode（问答模式）**：
- **前置摄像头**：请设置 `--flip none --perspective self`
- **后置摄像头**：请设置 `--flip none --perspective camera`

镜像翻转：

```bash
python demo/app.py --mode webcam --model yolov8n.pt --target-label bottle --lang zh --flip horizontal
```

- `--flip horizontal`：左右镜像（需要时再开）
- `--flip vertical`：上下翻转
- `--flip both`：上下+左右翻转

旋转角度：

```bash
python demo/app.py --mode webcam --model yolov8n.pt --target-label bottle --lang zh --rotate 180
```

- `--rotate 90` / `180` / `270`
- 可与 `--flip` 同时使用

运行中动态调整（无需重启）：
- 在摄像头窗口右上角点击 `Flip` 和 `Rotate` 按钮
- 或使用快捷键：`F`（切换翻转）/ `T`（切换旋转）

## 手机作为摄像头（推荐测试方式）

步骤：
1. 手机安装 `DroidCam`（或 `Iriun Webcam`）
2. 电脑安装对应桌面客户端并连接手机
3. 运行下面命令扫描可用摄像头编号：

```bash
python demo/list_cameras.py --max-id 10
```

4. 选择输出中的可用编号，启动主程序：

```bash
python demo/app.py --mode webcam --model yolov8n.pt --target-label bottle --lang zh --camera-id 1
```

也可以直接使用手机 IP 流地址（无需 `--camera-id`）：

```bash
python demo/app.py --mode webcam --model yolov8n.pt --target-label bottle --lang zh --source-url "http://你的手机局域网IP:端口/video"
```

说明：
- 若电脑原有摄像头是 `0`，手机通常是 `1` 或 `2`
- 连接后画面卡顿可尝试降低手机端分辨率

## 持续语音命令控制（可选）

该功能用于“持续命令交互”，不是自由聊天。支持在运行中语音控制：
- 暂停 / 继续（或恢复）
- 退出
- 切换目标（如“目标是labubu”“换成杯子”）

### 安装与模型

```bash
pip install -r demo/requirements.txt
```

下载中文模型后解压（示例路径）：
- `models/vosk-model-small-cn-0.22/`

### 启动示例

```bash
python demo/app.py --mode webcam --model yolov8n.pt --target-label bottle --lang zh --source-url "http://你的手机局域网IP:端口/video" --voice-control --vosk-model "models/vosk-model-small-cn-0.22"
```

常用语音命令示例：
- “暂停”
- “继续”
- “目标是labubu”
- “换成杯子”
- “退出”

## 持续场景问答模式（启动一次后持续问）

该模式用于“不开新命令、持续提问并获得回答”：
- 支持提问“前面有什么”
- 支持提问“labubu在哪/可乐在哪/雪碧在哪”
- 支持提问“它离我多远（估算）”
- 支持回答“左/右/正前方 + 几点钟方向 + 估算距离”

说明：在 `--assistant-mode --voice-control` 下，系统会关闭循环引导语音（如“正在搜索目标物体”）以避免打断问答，保留问答与命令反馈播报。

启动示例（手机流 + 中文问答）：

```bash
python demo/app.py --mode webcam --assistant-mode --voice-control --vosk-model "models/vosk-model-small-cn-0.22" --model yolov8n.pt --target-labels "bottle,can,cup,cell phone" --lang zh --source-url "http://你的手机局域网IP:端口/video"
```

降噪建议（推荐）：
- 增加唤醒词，只处理包含唤醒词的问题：

```bash
python demo/app.py --mode webcam --assistant-mode --voice-control --wake-word "助手" --vosk-model "models/vosk-model-small-cn-0.22" --model yolov8n.pt --target-labels "bottle,can,cup,cell phone" --lang zh --source-url "http://你的手机局域网IP:端口/video"
```

中英自动回复（不切换命令）：

```bash
python demo/app.py --mode webcam --assistant-mode --voice-control --wake-word "小助理,hello" --vosk-model "models/vosk-model-small-cn-0.22" --vosk-model-en "models/vosk-model-small-en-us-0.15" --model yolov8n.pt --target-labels "bottle,can,cup,cell phone" --lang auto --source-url "http://你的手机局域网IP:端口/video"
```

完整版语音模型（推荐课堂演示）：
- 中文：`models/vosk-model-cn-0.22`
- 英文：`models/vosk-model-en-us-0.22`

课堂模式（噪声环境推荐）：

```bash
python demo/app.py --mode webcam --assistant-mode --voice-control --classroom-mode --wake-word "小助理,hello" --wake-window 4.0 --ptt-mode toggle --vosk-model "models/vosk-model-cn-0.22" --vosk-model-en "models/vosk-model-en-us-0.22" --model yolov8n.pt --target-labels "bottle,can,cup,cell phone" --lang auto --strict-realtime --source-url "http://你的手机局域网IP:端口/video"
```

按键说话（PTT）可选：
- `--ptt-mode off`：一直收音
- `--ptt-mode hold`：按空格后开放 `--ptt-window` 秒收音
- `--ptt-mode toggle`：按空格切换收音开/关
- 运行中可按 `P` 切换 PTT 模式，窗口右上角也可点击切换

说明：
- 默认关闭 partial ASR，减少环境误触发
- 如需更快触发可加 `--use-partial-asr`（但噪声敏感会更高）
- `--lang auto` 时，系统根据提问文本自动选择中文或英文回复

可调阈值（用于稳定性调参）：
- `--priority stable|realtime`（默认 `stable`）：稳定优先减少框抖动与误答；实时优先更接近「立刻跟画面」
- `--yolo-conf`（默认 0.3）：主抓取目标置信度
- `--assistant-yolo-conf`（默认 0.25）：助手场景 YOLO 置信度，越低越容易检出但噪声增加

示例（摄像头移动较多时）：

```bash
python demo/app.py --mode webcam --assistant-mode --voice-control --vosk-model "models/vosk-model-small-cn-0.22" --model yolov8n.pt --target-labels "bottle,can,cup,cell phone,labubu" --lang zh --assistant-yolo-conf 0.2 --source-url "http://你的手机局域网IP:端口/video"
```

检测抖动时可进一步增加短时记忆：

```bash
python demo/app.py --mode webcam --assistant-mode --voice-control --wake-word "小助理,hello" --vosk-model "models/vosk-model-small-cn-0.22" --model yolov8n.pt --target-labels "bottle,can,cup,cell phone,labubu" --lang auto --assistant-yolo-conf 0.2 --memory-ttl 3.0 --source-url "http://你的手机局域网IP:端口/video"
```

`--memory-ttl` 越大，短时掉检时越不容易答“没看到”，但也会增加旧结果滞留时间。

严格实时模式（推荐固定支架测试）：

```bash
python demo/app.py --mode webcam --assistant-mode --voice-control --wake-word "小助理,hello" --vosk-model "models/vosk-model-small-cn-0.22" --model yolov8n.pt --target-labels "bottle,can,cup,cell phone" --lang auto --strict-realtime --source-url "http://你的手机局域网IP:端口/video"
```

说明：
- 开启 `--strict-realtime` 后会自动压低记忆时长（接近实时状态）
- 关闭 partial ASR，降低误触发与滞后回答

说明：在 `assistant-mode` 下，系统默认不锁定主目标，直接按提问对象回答（例如直接问“labubu 在哪里”）。

建议提问句式：
- “我前面有什么”
- “labubu在哪里”
- “可乐在哪个方向”
- “雪碧离我多远”

口语近似也可识别（已做同义词和兜底）：
- “我前面有啥/有啥子”
- “可乐在哪边/在哪个位置”
- “那个还有多远”

