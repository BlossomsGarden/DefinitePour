# 杯体与固定刻度

![杯身五条实测刻线、截面直径及目标高度](dimensions.png)

[杯型与任务配置](../../deploy/add_milk_v2/cup.json) 以杯底为零点，沿杯轴向上，单位 mm。相邻截面线性插值，不假设整只杯子是单一圆台。图中尺寸不是内腔容量标定。

| 离线样本 | 源帧（含两端） | 几何 / 黑线首次确认 | 数据 |
| --- | --- | --- | --- |
| [椰浆](task_1.mp4) | 365–915 | 861 / 887 | [七点](task_1.json) · [结果](task_1.summary.json) |
| [橙汁](task_7.mp4) | 325–525 | 502 / 未确认 | [七点](task_7.json) · [结果](task_7.summary.json) |

### 控制判据

从仓库根目录运行 `python -m demos.geometry.crossing`。每帧七行 `[x, y, visibility]`，顺序为杯口左、右、前，杯底左、右、前，液面前缘。[内参](../../deploy/add_milk_v2/left_wrist.json) 对应 1920×1536 左腕原图。先顺时针旋转，再按任务 ROI 裁剪缩放至 512×512。模型输入不去畸变，几何模块对点做鱼眼反投影。

部署门控要求先有两帧低于预备阈值，再有五帧到线。无解、失效或跳变会清空证据，不回退到图像比例。更换杯型、视角或相机时需重新校验尺寸、ROI 和内参。

### 视频里的两路对照

左侧参考实现枚举杯口与杯底近远弧的四种组合，选重投影误差最小的杯姿；部署版直接拟合近侧弧。右侧在手工指定的窗口内逐帧拟合黑线，与液面点在同一列比较。两路各自连续五帧达到阈值后保持绿色；黑线不参与控制，也不是人工真值。橙汁末 15 帧的液面相对黑线中位差为 −1.82 px。

重画尺寸图需要 Pillow 和 Noto Sans CJK。以下命令从仓库根目录运行：

```bash
python demos/geometry/dimensions.py deploy/add_milk_v2/cup.json dimensions.png
```

仅在另有**与预测完全对应、从第 0 帧开始**的原始视频时才能重绘双路视频。需 FFmpeg、Pillow、Noto Sans CJK 和支持 FFmpeg 线程参数的 OpenCV。以下示例使用独立输出目录，原始流不随仓库发布。

```bash
mkdir -p outputs
for task in 1 7; do
  python demos/geometry/replay.py demos/geometry deploy/add_milk_v2/left_wrist.json "$task" \
    "outputs/task_$task.poses.csv" --dimensions 62.7 97.7 121
done
python demos/geometry/mark_replay.py 1 left_1.h265 outputs --seed 210 278 290 --video
python demos/geometry/mark_replay.py 7 left_7.h265 outputs --seed 235 284 357 --video
```
