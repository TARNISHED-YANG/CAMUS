# HealBench Web 简要设计方案

## 1. 项目目标

本网站用于本地演示论文项目 HealBench：面向现代文生图模型中难以被传统指标衡量的“疗愈性”“心理舒适度”等主观视觉属性，展示数据集构建、奖励打分器，以及基于奖励模型微调后的 SD3.5-medium 文生图效果。

页面采用 H5 + 原生 JavaScript + CSS 实现，后端仅承担本地文件读取、图片上传、模型推理和生成结果保存。所有新增施工文件都放在：

`/mnt/data/WXJ/s2i/healbench_web`

不会修改外部数据集、模型权重或已有代码目录。

## 2. 已确认资料

- 项目说明：`healbench_web/target.md`
- 类别定义：`/mnt/data/WXJ/s2i/cate.json`
  - 当前实际统计：19 个大类，94 个小类
  - `target.md` 中写到 96 个小类，后续页面建议写成“当前 cate.json 中记录 94 个小类”，避免数字不一致
- 数据集元数据：`/mnt/data/WXJ/s2i/Videomaterial/cate/Df_pro.json`
  - 当前实际统计：34,025 条样例
  - 字段：`path`, `top_cat`, `sub_cat`, `caption`, `top_score`, `sub_score`
  - 覆盖 19 个大类，92 个大类-小类组合
- 数据集展示图片目录：`/mnt/data/WXJ/s2i/Videomaterial/BV_OUTPUT/output`
- 饼图 PDF：`/mnt/data/WXJ/s2i/healbench_web/pie.pdf`
- 打分器代码：`/mnt/data/WXJ/s2i/T2I_models/reward_model2.py`
- 打分器权重：`/mnt/data/WXJ/s2i/T2I_models/checkpoints/reward_blip_v2_3head/best.pt`
- SD3.5-medium 基座：
  `/mnt/data/WXJ/s2i/RL_T2I/flow_grpo-main_1/downloaded_models/stabilityai_stable-diffusion-3.5-medium`
- Flow-GRPO LoRA checkpoint：
  `/mnt/data/WXJ/s2i/T2I_RL/flow_grpo_v2/logs/sd35_m_blip_reward_v2_pro_captions_fast/checkpoints/checkpoint-6560`
  - 实际 LoRA 目录是其下的 `lora/`

## 3. 总体架构

采用一个本地 Flask 小后端 + 一个原生前端单页应用。

前端：

- `index.html`：三页式导航，使用 hash 或 tab 切换三个板块
- `static/css/style.css`：页面布局、响应式样式、展示卡片、表单和 loading 状态
- `static/js/app.js`：读取类别、调用接口、处理上传、渲染结果

后端：

- `app.py`：本地演示服务器、API、模型懒加载、文件流式读取
- 不使用命令行传参，不使用 argparse
- 所有路径、GPU、推理参数都写在文件顶部配置区

运行时目录：

- `runtime/uploads/`：临时保存用户上传图片
- `runtime/generated/`：保存 SD3.5-m 生成结果
- `runtime/cache/`：如需缩略图或 PDF 首图缓存，只写在这里

## 4. 顶部配置区设计

后端 `app.py` 顶部集中放置所有超参数和路径，后续不通过命令行传参修改：

```python
WEB_ROOT = Path(__file__).resolve().parent

CATE_JSON = Path("/mnt/data/WXJ/s2i/cate.json")
DF_PRO_JSON = Path("/mnt/data/WXJ/s2i/Videomaterial/cate/Df_pro.json")
DATASET_IMAGE_ROOT = Path("/mnt/data/WXJ/s2i/Videomaterial/BV_OUTPUT/output")
PIE_PDF = WEB_ROOT / "pie.pdf"

FEATURED_IMAGE_PATHS = [
    "/mnt/data/WXJ/s2i/Videomaterial/BV_OUTPUT/output/- 大自然的精华 8K HDR 120FPS Dolby Vision -.f30080_frame_00009.jpg",
    "/mnt/data/WXJ/s2i/Videomaterial/BV_OUTPUT/output/- 大自然的精华 8K HDR 120FPS Dolby Vision -.f30080_frame_00048.jpg",
    "/mnt/data/WXJ/s2i/Videomaterial/BV_OUTPUT/output/2026.3.9｜45mins学习记录｜原倍速｜白噪音｜无字幕｜无滤镜.f30080_frame_00046.jpg",
    "/mnt/data/WXJ/s2i/Videomaterial/BV_OUTPUT/output/10款惊艳美味的草莓蛋糕和甜点｜芝士蛋糕、巧克力蛋糕、迷你蛋糕｜ASMR家庭烘焙｜Cooking tree.f30080_frame_00052.jpg",
]

REWARD_CODE_DIR = Path("/mnt/data/WXJ/s2i/T2I_models")
REWARD_CKPT = Path("/mnt/data/WXJ/s2i/T2I_models/checkpoints/reward_blip_v2_3head/best.pt")
REWARD_DEVICE = "cuda:7"
REWARD_DTYPE = "float16"

SD_BASE_MODEL = Path("/mnt/data/WXJ/s2i/RL_T2I/flow_grpo-main_1/downloaded_models/stabilityai_stable-diffusion-3.5-medium")
SD_LORA_CHECKPOINT = Path("/mnt/data/WXJ/s2i/T2I_RL/flow_grpo_v2/logs/sd35_m_blip_reward_v2_pro_captions_fast/checkpoints/checkpoint-6560")
SD_LORA_DIR = SD_LORA_CHECKPOINT / "lora"
SD_DEVICE = "cuda:5"
SD_DTYPE = "float16"
SD_STEPS = 40
SD_GUIDANCE_SCALE = 7.5
SD_WIDTH = 512
SD_HEIGHT = 512
SD_MAX_SEQUENCE_LENGTH = 256
SD_SEED = 42
```

打分模型加载到 GPU7，SD3.5-m + LoRA 加载到 GPU5。两个模型都采用懒加载：首次调用对应接口时才加载，避免打开首页就占满显存。

## 5. 页面 1：数据集介绍

目标：讲清 HealBench 为什么需要，以及数据集如何从视频材料构建为带类别和 caption 的图像集合。

页面内容：

- 项目问题：传统 CLIP/HPS 等指标偏审美或语义一致性，不能直接衡量“令人放松/心理舒适”的视觉属性
- 数据集流程：
  - 搜集疗愈图像主题
  - 形成 19 个大类和小类体系
  - 从 B 站、YouTube 等长视频切帧、去重
  - 使用 QwenV3-7B 生成标题
  - 使用 LAION aesthetic、HPSv3 等质量模型筛选
  - 使用 SigLIP2 编码并按相似度分类
- 统计卡片：
  - 19 个大类
  - cate.json 中 94 个小类
  - Df_pro.json 中 34,025 条标注样例
  - target.md 中提到 182 个长视频、约 10 万切帧、筛选后约 3 万张图像
- PDF 展示：
  - 直接嵌入 `pie.pdf`
  - 浏览器不支持 PDF 预览时，后续可在 `runtime/cache/` 中生成首图 PNG 作为 fallback
- 类别展示：
  - 左侧展示 19 个大类
  - 点击大类后展示对应小类
  - 不做每个类别对应图片检索，只展示类别体系和数量统计
- 问题设计只做简述：
  - 三个维度：语义相关性、疗愈匹配度、美学质量
  - 单张图像匹配大类与小类问题，由 VLM 给出 0-10 分和理由
  - 页面不展开全部问题模板，避免首页信息过重

图片展示策略：

- 不复制外部图片
- 在 `app.py` 顶部维护 `FEATURED_IMAGE_PATHS` 数组，放入我们精心挑选的展示图路径
- 前端请求 `/api/dataset/featured`
- 图片通过后端白名单接口读取，例如 `/media/dataset/<sample_id>`
- 后端只允许读取 `FEATURED_IMAGE_PATHS` 中列出的图片，浏览器无需直接访问绝对路径，也不会修改数据集目录

## 6. 页面 2：奖励打分器

目标：本地上传一张图片，选择大类和小类，输出疗愈奖励模型分数。

用户输入：

- 图片上传：`jpg`, `jpeg`, `png`, `webp`
- 大类选择：来自 `cate.json`
- 小类选择：随大类联动

上传处理：

- 前端使用 `FormData` 发送图片和类别
- 后端保存到 `healbench_web/runtime/uploads/`
- 用 `PIL.Image.open(...).convert("RGB")` 读取
- 文件名使用 UUID，避免中文路径、重名和特殊字符问题
- 可设置最大上传大小，例如 20MB

模型调用：

- 从 `reward_model2.py` 导入 `BLIPRewardScorerV2`
- 使用 `REWARD_CKPT` 加载权重
- 使用 `REWARD_DEVICE = "cuda:7"`
- `BLIPRewardScorerV2` 的输入是图片和文本，因此后端根据所选类别构造文本条件：

```text
A healing image in the category "{top_cat}", specifically "{sub_cat}", with relaxing, psychologically comfortable visual qualities.
```

输出设计：

- 主分数：默认展示 1:2:1 加权后的疗愈分数
  - 奖励模型三头 `semantic/healing/quality` 各自约为 0-30
  - 因此主分数为 `semantic + 2 * healing + quality`，范围约为 0-120
- 同时展示三头分数：
  - semantic
  - healing
  - quality
- 同时保留 raw total，便于论文汇报时解释模型内部输出

接口草案：

- `GET /api/categories`
  - 返回大类、小类映射
- `POST /api/reward/score`
  - multipart 表单：`image`, `top_cat`, `sub_cat`
  - 返回：`semantic`, `healing`, `quality`, `weighted_score_0_120`, `raw_score_0_90`, `condition_text`

## 7. 页面 3：Flow-GRPO 微调后的 SD3.5-m

目标：输入一段文字，调用 SD3.5-medium 基座 + Flow-GRPO LoRA，生成一张图像并在网页展示。

用户输入：

- prompt 文本框
- 可选展示但不开放为命令行参数的配置：
  - steps
  - guidance scale
  - seed
  - width / height

模型加载：

- 复用 `T2I_models/SD35_m_RL.py` 中的思路
- 基座由 `SD_BASE_MODEL` 指向本地 SD3.5-medium
- LoRA 由 `SD_LORA_DIR` 指向 `checkpoint-6560/lora`
- 使用 `PeftModel.from_pretrained(pipe.transformer, SD_LORA_DIR)`
- 使用 `SD_DEVICE = "cuda:5"`
- 首次点击生成时懒加载，后续请求复用同一 pipeline

生成结果：

- 输出保存到 `healbench_web/runtime/generated/`
- 文件名包含时间戳或 UUID
- 前端拿到生成图片 URL 后展示
- 同时展示 prompt、seed、steps、guidance scale，便于演示复现

接口草案：

- `POST /api/sd35/generate`
  - JSON：`{"prompt": "..."}`
  - 返回：`image_url`, `prompt`, `seed`, `steps`, `guidance_scale`, `width`, `height`

## 8. 前端交互风格

整体风格建议偏论文项目展示，不做营销 landing page：

- 首屏直接进入项目内容和三页导航
- 视觉上清爽、克制、偏学术演示
- 数据集页使用统计条、类别 chips、图片网格
- 打分页使用上传预览、类别选择、分数组件
- 生成页使用 prompt 输入、生成状态、结果预览
- 所有耗时操作都有 loading 状态和错误提示

三页导航：

- Dataset
- Reward Scorer
- Fine-tuned SD3.5-m

## 9. 文件边界

计划新增文件：

```text
healbench_web/
  design_plan.md
  app.py
  index.html
  static/
    css/
      style.css
    js/
      app.js
  runtime/
    uploads/
    generated/
    cache/
```

只读外部路径：

- `cate.json`
- `Df_pro.json`
- `BV_OUTPUT/output`
- `T2I_models`
- SD3.5-medium 基座
- LoRA checkpoint

只写内部路径：

- `healbench_web/runtime/uploads`
- `healbench_web/runtime/generated`
- `healbench_web/runtime/cache`

## 10. 风险与待确认点

- 当前 `cate.json` 统计为 94 个小类，而 `target.md` 写到 96 个小类；建议页面按实际文件展示，并在文案中避免写死 96。
- `Df_pro.json` 有 34,025 条样例，和 `target.md` 中“约 3 万张”一致，可作为首页展示数据源。
- SD3.5-m 加载较慢且占显存，建议懒加载并在页面上明确显示“模型加载中”。
- 打分器和 SD3.5-m 分别占用 GPU7/GPU5，若演示机器上已有其他进程占卡，需只改顶部配置区。
- 当前 LoRA 实际目录是 `checkpoint-6560/lora`，不是 `checkpoint-6560` 根目录。
- 后续实现时需要在实际模型环境中验证 `torch`, `diffusers`, `peft` 等依赖是否可用。

## 11. 审阅后施工顺序

1. 搭建 `app.py` 的顶部配置区、静态文件服务和基础 API。
2. 实现首页数据读取、类别统计、PDF 嵌入和图片样例流式展示。
3. 实现奖励模型懒加载、上传图片打分接口和前端打分页。
4. 实现 SD3.5-m + LoRA 懒加载、文本生成接口和前端生成页。
5. 做本地联调：页面可打开、类别联动正常、图片上传可打分、prompt 可生成图像。
