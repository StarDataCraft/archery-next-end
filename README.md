# 下一组 · Next End · 次のエンド

拍一张靶面照片，得到这一组的得分、箭群分析，以及下一组只练一件事的建议。界面支持中文、英文和日文，按手机使用设计。

A phone-first archery coach. Photograph the target, confirm the arrows, and get the score, what the group shows, and one thing to work on next. Chinese, English and Japanese.

![记录、建议、历史](docs/screenshots.jpg)

历史一栏的截图用的是演示数据。

## 怎么用

1. 设好距离、靶纸和箭数。
2. 上传照片（箭不用拔），或选“不用照片”直接在靶图上点。
3. 核对编号是否落在箭入靶的位置。点一下添加，拖动调整，按住时有放大镜。白线和印刷环线对不上时，用“对齐”。
4. 保存，看建议。历史和设置自动存在这台设备的浏览器里，请不时在“历史”里下载备份。

旧版导出的 `log.json` 可以直接导入。

## 计分和判断的依据

- **对齐**：先用红色区域粗定位，再用金/红、红/蓝、蓝/黑、黑/白四条边界拟合透视（`src/alignment.py`）。
- **计分**：箭杆碰到环线按高环计。箭杆外径和靶纸实际尺寸都参与计算（`src/scoring.py`）。
- **散布方向、单箭异常、进步或退步**：只有超出随机波动时才会报告（`src/evidence.py`）。6 支箭很少，单独一组常常看不出结论，所以会合并最近同条件的几组。
- **口令**：同一个口令先用满 3 组再判断有没有效果（`src/coach.py`）。
- **瞄具调整**：按相似三角形估算，偏移量 ×（眼睛到准星 ÷ 射距）。

建议是待验证的假设，不能代替现场教练。感到疼痛请停止射箭。

## 已知限制

- 自动找箭只用一张真实照片和合成图验证过，换靶纸、光线或箭羽颜色后可能漏检或误检，所以每次都要核对。
- 靶纸卷曲严重时，外环附近的对齐仍会有偏差。
- 一张照片只处理一个靶面，不支持三联靶。
- 记录只在当前浏览器里，不会跨设备同步。

## 开发

需要 Python 3.11 或更高版本。

```bash
pip install -r requirements.txt pytest ruff
streamlit run app.py
pytest
ruff check .
```

| 位置 | 内容 |
| --- | --- |
| `app.py` | 入口 |
| `src/ui/` | 三个页面 |
| `src/components/` | 标点编辑器和浏览器存储（原生 JS，无需构建） |
| `src/photo.py`、`src/cv_target.py`、`src/alignment.py` | 照片到点位 |
| `src/analysis.py` | 点位到得分、指标和建议，不依赖界面 |
| `src/storage.py` | 记录格式、导入校验、导出 |
