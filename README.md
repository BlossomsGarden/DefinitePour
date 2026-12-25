# DefinitePour · 何时停倒？

[模型权重与七点标注数据集](https://huggingface.co/BlossomsGarden/DefinitePour) · 包含 OpenWAM V2、DINOv3 液面检测器和液面训练数据，不含 OpenWAM 原始示教数据。

**同一套触觉 OpenWAM 权重执行两个 System 0 技能：POUR 持续倾倒，STOP 收腕放回。外置 System 1 用左腕鱼眼画面的七个关键点判断什么时候切换。**

| [▶ 倒椰浆 · 第 4 线](demos/geometry/task_1.mp4) | [▶ 倒橙汁 · 第 1 线](demos/geometry/task_7.mp4) |
| :---: | :---: |
| [![椰浆：两路均确认](demos/geometry/task_1.jpg)](demos/geometry/task_1.mp4) | [![橙汁：两路结果不同](demos/geometry/task_7.jpg)](demos/geometry/task_7.mp4) |
| 离底 **59.182 mm**，几何第 **861** 帧确认，黑线第 887 帧确认。 | 离底 **32.258 mm**，几何第 **502** 帧确认，黑线未确认。 |

每段左侧是几何估计，右侧是实拍黑线对照。黄线是目标，白点是液面前缘；绿色表示**曾连续到线**，不是当前读数。橙汁末帧的几何估计已回落到目标以下。两段均为离线回放，不代表真机停倒精度或实际加入量。

## 从七点到两个技能

```mermaid
flowchart LR
    A[左腕原始鱼眼画面] --> B[DINOv3 七点检测]
    B --> C[System 1 · 杯姿与近壁液高]
    D[杯体五条刻度 + 鱼眼内参] --> C
    C --> E{连续到线？}
    E -->|未确认| F[System 0 · POUR]
    E -->|一次切换| G[System 0 · STOP]
    H[共享 WiTac OpenWAM · 双腕视觉与十指触觉] --> F
    H --> G
```

- **[分层控制](deploy/add_milk_v2/liquid_transition.py)**：先确认液面在目标以下，再连续 5 帧到线且跨度至少 50 ms，发出一次原生 `n` 切换事件。
- **[触觉 OpenWAM](openwam/model/tactile/module.py)**：双腕视觉、指尖力和形变信号共同参与动作预测，切换技能不换权重。
- **[几何测量](deploy/add_milk_v2/liquid_geometry.py)**：前六点拟合杯姿，第七点的视线与分段杯壁求交。二维比例仅用于排除异常，切换阈值用毫米，不用像素比例。

## 离线复现

Python 3.10+，无需权重、原始视频或机器人。在仓库根目录运行：

```bash
python -m pip install numpy scipy opencv-python-headless
python -m demos.geometry.crossing
```

内附两段共 752 帧的 DINOv3 预测。按 30 Hz、零推理延迟模拟时钟，预期输出 861 和 502。此命令运行几何估计和门控，不发送机器人指令。

[杯体标定与演示制作](demos/geometry/README.md) · [更多检测对照](demos/README.md) · [代码范围与依赖](NOTICE.md)

本项目提供控制、触觉与检测核心模块，不包含完整 OpenWAM 训练栈、机器人客户端或原始 LeRobot v3 训练数据。
