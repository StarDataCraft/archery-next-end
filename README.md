# 下一组 · Next End · 次のエンド

拍一张靶面照片，得到这一组的得分、箭群分析，以及下一组只练一件事的建议。每组连照片一起存进历史，再从历史看出最近的倾向。界面支持中文、英文和日文，按手机使用设计。

A phone-first archery coach. Photograph the target, confirm the arrows, and get the score, what the group shows, and one thing to work on next. Every end is kept with its photo, and the history shows your recent tendencies. Chinese, English and Japanese.

![记录、建议、历史](docs/screenshots.jpg)

历史一栏的截图用的是演示数据。

## 怎么用

1. 设好距离、靶纸和箭数。
2. 选照片（箭不用拔，可以一次选多张，逐张核对），直接拍照，或选“不用照片”在靶图上点。
3. 核对编号是否落在箭入靶的位置。点一下添加，拖动调整，按住时有放大镜。白线和印刷环线对不上时，用“对齐”。
4. 保存，看建议；批量补录时用“保存，核对下一张”。中途刷新或关掉页面，回来会从没核对完的那张继续。
5. 在“历史”里按日、周、月、年看成绩和倾向，看每一组的照片和当时的感受，也可以让 AI 教练写阶段小结。

## 账户和储存

- **账户**：点右上角注册，用账户名和密码，不需要邮箱。注册时给一个恢复码，忘记密码时用它重设。登录后，这台设备上已有的记录会并入账户。
- **存什么**：每组的照片（约 720 px 的摆正小图）、落点、感受、建议、问答、阶段小结和设置都存进数据库，换手机或清除浏览器数据都不影响。
- **断线**：先留在浏览器里，连上后自动补传。两台设备改了同一组时，以较新的为准。
- **不登录**也能用，记录只在当前浏览器里（IndexedDB）。iPhone 的 Safari 会清掉约 7 天没打开的网站数据，所以建议登录。
- 每组按照片的拍摄时间排序，可以修改。同一张照片不会重复记录。随时可以在“历史 → 备份”里下载全部数据，也能从备份恢复。

开启账户（应用管理者做一次）：

1. 在 [Neon](https://neon.com) 免费建一个项目，复制 Connection string。
2. 在 Streamlit Cloud 的 App settings → Secrets 里加上：

```toml
[database]
url = "postgresql://…"
```

表会自动建好。想限制注册，可以再加一行 `invite = "邀请码"`。选 Neon 是因为它的免费数据库闲置后会自动唤醒，不会像有的服务那样停一周就暂停。免费额度 1 GB，约可存一万组连照片的记录；快满时停止存新照片，得分和落点照常保存。

安全（`src/cloud.py`）：密码用加盐的 scrypt 保存，登录令牌和恢复码只存哈希；连续输错会限次；改密码会让其他设备退出。每次查询都限定在服务器确认过的账户内。数据库管理者在技术上能看到训练记录，但看不到密码。

## 计分和判断的依据

- **找靶面**：从黄心向外，依次要求红、蓝、黑同心出现，再用四条颜色边界拟合透视（`src/locate.py`、`src/alignment.py`）。
- **找箭**：一个约 8 MB 的小神经网络在摆正的靶面上标出箭入靶的位置（`src/arrows.py`）。训练数据和实测结果见 [docs/detector.md](docs/detector.md)。
- **计分**：箭杆碰到环线按高环计。箭杆外径和靶纸实际尺寸都参与计算（`src/scoring.py`）。
- **散布方向、单箭异常、进步或退步**：只有超出随机波动时才会报告（`src/evidence.py`）。6 支箭很少，单独一组常常看不出结论，所以会合并最近同条件的几组。
- **最近的倾向**：把同条件的组按练习日合并，检查五件事：是否进步、是否总偏一侧、是否某个方向更散、是否常有一支跑掉、当天后半程是否变差（`src/insights.py`）。同一天的几组很相似，所以比较以天为单位，进步与否要前后各满 3 天才下结论。用模拟的射手检验过：有 3 天以上记录时，其实没有变化却被报出来的机会，每一项约 1%–8%，“是否进步”最高。
- **口令**：同一个口令先用满 3 组再判断有没有效果（`src/coach.py`）。
- **建议**：主题由统计结果和书中内容决定，见下面的“AI 教练”。
- **瞄具调整**：按相似三角形估算，偏移量 ×（眼睛到准星 ÷ 射距）。

## AI 教练

建议以 Simon Needham 的《Archery: The Art of Repetition》为依据。`src/book.py` 是逐章读后用自己的话写的要点，每条标有 PDF 页码。

没有配置模型时，直接显示整理好的中、英、日三语卡片。配置后，模型根据这一组的数据和你写的感受，从允许的主题里选一个，只依据这些要点写建议，也可以追问。在“历史”里还能让它根据最近几天的统计和你写的感受写一份阶段小结。模型不能改动得分、诊断和目标；答案缺出处、跑题或语言不对时，会自动退回卡片。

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
| `src/components/` | 标点编辑器、批量选图、照片历史、备份和浏览器存储（原生 JS，无需构建） |
| `src/photo.py`、`src/locate.py`、`src/alignment.py`、`src/arrows.py` | 照片到点位 |
| `src/book.py`、`src/coach.py` | 书中要点、建议卡片和选题逻辑 |
| `src/llm.py`、`src/advisor.py` | 可选的 AI 教练 |
| `src/insights.py`、`src/periods.py` | 多组记录里的倾向，按日、周、月、年汇总 |
| `src/cloud.py`、`src/sync.py` | 账户、数据库，以及和浏览器的同步 |
| `src/analysis.py` | 点位到得分、指标和建议，不依赖界面 |
| `src/storage.py`、`src/state.py` | 记录格式、导入校验、草稿和要写回浏览器的改动 |
