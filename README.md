
# 快速开始
## 1.月面检测
检测月面圆并生成结果（保存到 `<output>/detected/circles.csv`，可选叠加预览到 `<output>/detected/`）：
```bash
python main.py detect --input ./images --output ./out --preview
```

## 2. 图像裁剪
按检测圆心裁剪图像（输出到 `<output>/cropped/`）：
```bash
python main.py crop --input ./images --output ./out --size 640
```
  或者指定非正方形尺寸：
```bash
python main.py crop --input ./images --output ./out --width 800 --height 600
```
## 3. 亮度均衡化
亮度一致化（可选，二选一，输出到 `<output>/equalized/` 或 `<output>/histmatched/`）：

  - 使用相邻帧增益均衡（equalize）：
    ```bash
    python main.py equalize --input ./out/cropped --output ./out
    ```
  - 使用直方图匹配（histmatch）：
    ```bash
    python main.py histmatch --input ./out/cropped --output ./out --ref-mode ema
    ```
## 4. 图像对齐(尚未完成)
对齐到首帧（输出到 `<output>/aligned/`，并在该目录写出 `transforms.jsonl`）：

  - 使用 equalize 结果：
    ```bash
    python main.py align --input ./out/equalized --output ./out
    ```
  - 使用 histmatch 结果：
    ```bash
    python main.py align --input ./out/histmatched --output ./out
    ```
  - 若未进行亮度一致化，也可直接对齐裁剪结果：
    ```bash
    python main.py align --input ./out/cropped --output ./out
    ```


# 使用方法
所有子命令入口在 `main.py` 中, 运行方式为 `python main.py <subcommand> [options]`。

## 1. detect
`detect`用于每张图像检测月面圆.
包含以下参数：
- `--input`: 输入目录. 需要它来批量读取待处理图像.
- `--output`: 输出根目录. 输出结果写入 `<output>/detected`.
- `--preview`: 保存叠加圆的预览图. 便于快速人工检查结果.
- `--debug`: 额外保存调试图, 如阈值、边缘图. 帮助调参与排查失败原因. 输出结果写入 `<output>/debug`. 
- `--skip-detected`: 如果 `<output>/detected/circles.csv` 已有结果则跳过图片检测. 节省重复计算时间.
- `--manual`: 打开交互式校对界面手动修正. 解决自动检测失败或边缘不完整等情况.

最简单的检测月面指令:
```bash
python main.py detect \
      --input path/to/images \
      --output output/folder \
```
自动检测月面后增加人工检查部分, 因为有些情况下自动检测不准确:
```bash
python main.py detect \
      --input path/to/images \
      --output output/folder \
      --manual
```
## 2. crop

`crop`用于图像裁剪, 以`detect`检测的月面为中心裁剪. 包含以下参数:
- `--input`: 原始图目录.
- `--output`: 输出目录, 输出结果写入 `<output>/cropped/`.
- `--size`: 方形裁剪边长. 若未指定 `--width/--height` 使用它.
- `--width`/`--height`: 非正方形裁剪尺寸. 需要它们以适配不同输出分辨率需求.

## 3. equalize
`equalize`用于相邻帧亮度均衡. 包含以下参数:
- `--input`: 已裁剪图像目录.
- `--output`: 输出根目录, 输出结果写入 `<output>/equalized/`.
- `--circles`: `circles.csv` 路径; 默认使用 `<output>/detected/circles.csv`. 用于构造月面掩膜.
- `--ema-alpha`: 增益的指数滑动平均系数 [0-1]. 抑制帧间闪烁; 0 表示不平滑.
- `--mask-shrink`: 掩膜收缩比, 避开月缘高对比区域. 提高统计鲁棒性.
- `--min-gain`/`--max-gain`: 增益上下界. 防止过度放大或压暗.
- `--apply-space`: `rgb` 在各通道等比缩放, `ycrcb` 只调整亮度 Y. 保护颜色不失真.

## 4. histmatch

`histmatch` 是基于直方图匹配的亮度一致化. 该方法与 `equalize` 产生类似的效果, 二者只用其一即可.  
包含以下参数: 
- `--input`/`--output`: 同上, 输出写入 `histmatched/`.
- `--circles`: 同上.
- `--reference`: 指定参考图像; 若省略, 按 `--ref-mode` 选择参考策略.
- `--ref-mode`: `first` 固定为首帧, `pooled` 使用全局稳健参考, `ema` 随时间平滑更新参考. 解决不同拍摄阶段亮度分布漂移.
- `--ema-alpha`: 当 `ref-mode=ema` 时参考的平滑系数.
- `--mask-shrink`: 同上.
- `--apply-space`: 同上.

## 5. align（尚未完成）

`align` 用于将裁剪后的图像对齐到首帧，基于特征匹配估计相似变换（旋转+等比缩放+平移）。当前实现为实验性，参数与行为可能变动。

- `--input`: 裁剪后图像目录。
- `--output`: 输出根目录；对齐结果写入 `<output>/aligned/`，并在该目录写出 `transforms.jsonl`。
- `--feature`: 特征类型，`orb` 或 `sift`。
- `--debug`: 写出匹配可视化到 `<output>/debug/`。
- `--circles`: `circles.csv` 路径；默认使用 `<output>/detected/circles.csv`，用于确定圆半径以构造 ROI。

说明:
- 参考帧为输入目录中的首张图像。
- 若匹配不足或估计失败，将回退为单位变换（直接拷贝），并在统计中标注 `num_inliers=-1`。
