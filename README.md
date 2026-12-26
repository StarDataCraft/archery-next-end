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

- **找靶面**：从黄心向外，依次要求红、蓝、黑同心出现，再用四条颜色边界拟合透视（`src/locate.py`、`src/alignment.py`）。
- **找箭**：一个约 8 MB 的小神经网络在摆正的靶面上标出箭入靶的位置（`src/arrows.py`）。训练数据和实测结果见 [docs/detector.md](docs/detector.md)。
- **计分**：箭杆碰到环线按高环计。箭杆外径和靶纸实际尺寸都参与计算（`src/scoring.py`）。
- **散布方向、单箭异常、进步或退步**：只有超出随机波动时才会报告（`src/evidence.py`）。6 支箭很少，单独一组常常看不出结论，所以会合并最近同条件的几组。
- **口令**：同一个口令先用满 3 组再判断有没有效果（`src/coach.py`）。
- **建议**：主题由统计结果和书中内容决定，见下面的“AI 教练”。
- **瞄具调整**：按相似三角形估算，偏移量 ×（眼睛到准星 ÷ 射距）。

## AI 教练

建议以 Simon Needham 的《Archery: The Art of Repetition》为依据。`src/book.py` 是逐章读后用自己的话写的要点，每条标有 PDF 页码。

没有配置模型时，直接显示整理好的中、英、日三语卡片。配置后，模型根据这一组的数据和你写的感受，从允许的主题里选一个，只依据这些要点写建议，也可以追问。模型不能改动得分、诊断和目标；答案缺出处、跑题或语言不对时，会自动退回卡片。

开启方法：

1. 在 [Google AI Studio](https://aistudio.google.com/apikey) 免费申请一个 API key。
2. 打开 Streamlit Cloud 的 App settings → Secrets，按 `.streamlit/secrets.toml.example` 填入并保存。

也可以换成 Groq 或其他兼容 OpenAI 接口的服务。只会发送落点统计和你输入的文字，不发送照片。Google 的免费档可能把内容用于改进产品，页面上已向使用者说明。

建议是待验证的假设，不能代替现场教练。感到疼痛请停止射箭。

## 已知限制

- 自动找箭大约每 20 支会漏 1 支，箭尖被别的箭挡住时最容易漏，所以每次都要核对。
- 黄心没有拍进去的特写找不到靶面，需要手动对齐和标点。
- 照片里有几张靶时，只处理最大、最居中的一张。
- 靶纸卷曲严重时，外环附近的对齐仍会有偏差。
- 不支持三联靶。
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
| `src/photo.py`、`src/locate.py`、`src/alignment.py`、`src/arrows.py` | 照片到点位 |
| `src/book.py`、`src/coach.py` | 书中要点、建议卡片和选题逻辑 |
| `src/llm.py`、`src/advisor.py` | 可选的 AI 教练 |
| `src/analysis.py` | 点位到得分、指标和建议，不依赖界面 |
| `src/storage.py` | 记录格式、导入校验、导出 |
