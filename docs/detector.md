# 自动找靶和找箭

## 步骤

1. `src/locate.py` 从黄心向外找同心的红、蓝、黑，拟合透视，得到摆正的靶面。
2. `src/arrows.py` 用小神经网络在摆正的靶面上标出箭入靶的点，并把原图和镜像的结果取平均。
3. 得分 0.7 以上的点直接标出。低于 0.7 的点只用来补足填写的箭数，并提示重点核对。

## 实测

30 张没有用于训练的真实照片，共 178 支箭。与人工标注的箭尖相差不超过靶面半径的 5%（80 cm 靶上 2 cm）算找到。运行的是应用里的完整流程，箭数按实际填写。

| 照片 | 找到 | 标出的点里正确的 | 误差中位数（按 80 cm 靶） |
|---|---|---|---|
| 原图 | 93% | 96% | 1.5 mm |
| 调暗到 45% | 91% | 94% | 2.0 mm |
| 调亮到 150% | 94% | 97% | 1.6 mm |
| 偏暖光 | 94% | 97% | 1.8 mm |
| 偏冷光 | 92% | 95% | 2.2 mm |
| 模糊 | 93% | 95% | 1.4 mm |
| 重度压缩（JPEG 30） | 94% | 95% | 1.5 mm |
| 缩小到 900 px | 93% | 96% | 1.9 mm |
| 缩小到 640 px | 93% | 95% | 1.7 mm |
| 斜拍再加 8° 旋转 | 95% | 98% | 1.4 mm |
| 加噪点 | 93% | 97% | 1.5 mm |

原图上，找到的箭有 95% 得分与人工标注一致，10% 的箭误差超过 3.5 mm。30 张里有 15 张完全不用改。151 个 0.7 分以上的点全部是真箭。

这些数字略偏乐观：得分门槛、镜像平均和模型版本是看着这批照片选定的，靶面查找也用其中一部分照片调过。照片只来自两个来源，你的场地、靶纸和箭可能不同。

## 已知的弱点

- 箭尖被别的箭挡住时最容易漏。
- 正对镜头、虚焦的箭尾有时会被当成箭尖，得分通常低于 0.7。
- 黄心不在画面里时找不到靶面。

## 训练数据与许可

训练用 50 张照片、300 支箭，加上合成的箭、光线和模糊变化。

- fletchworks 的 Roboflow 数据集 “[fletcheorks-test](https://universe.roboflow.com/fletchworks/fletcheorks-test)”，经 [pixelglide/aimify](https://github.com/pixelglide/aimify) 获得，[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。箭尖由本项目重新标注。`tests/fixtures/outdoor_*.jpg` 来自这里，缩小后使用。
- [Surrog/ArcheryCounter](https://github.com/Surrog/ArcheryCounter) 的照片和箭尖标注。`tests/fixtures/indoor_two_faces.jpg` 来自这里，缩小后使用。许可见下。
- 主干网络从 [timm](https://github.com/huggingface/pytorch-image-models) 的 `mobilenetv2_100.ra_in1k` 权重开始训练，Apache 2.0。

### ArcheryCounter

```text
MIT License

Copyright (c) 2019 Francois Ancel

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
