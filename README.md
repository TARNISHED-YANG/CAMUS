# HealBench 本地运行

> **项目说明**　本项目仍在整理中，模型权重将在论文被录用后发布。

[GitHub 主页 · @TARNISHED-YANG](https://github.com/TARNISHED-YANG)

HealBench 是一个面向图像生成与评估的本地 Web 应用，提供文生图对比（LoRA vs. 基座）、图片精选展示以及基于 Reward 模型的打分能力。本文档说明如何配置数据与模型、启动服务并进行回归检查。

> **重要提示**
>
> - 需要 **Python 3.10 或更新版本**。
> - 请通过 Flask 输出的 HTTP 地址访问网页，**不要直接打开 `index.html`**。
> - 程序不会生成虚假类别或统计；缺少数据集文件的接口会返回带具体路径的 JSON 错误。
> - 打分需要真实类别文件，文生图不依赖数据集。

## 目录

- [快速开始](#快速开始)
- [数据配置](#数据配置)
- [模型配置](#模型配置)
- [环境变量一览](#环境变量一览)
- [文生图对比说明](#文生图对比说明)
- [接口与错误处理](#接口与错误处理)
- [回归测试](#回归测试)
- [常见问题](#常见问题)

## 快速开始

```powershell
# 1. 安装最小依赖（仅 Web 服务）
python -m pip install flask

# 2. 启动服务
python app.py

# 3. 浏览器访问终端输出的 HTTP 地址
```

默认在**首次请求时加载模型**，因此可以先打开网页检查配置是否正确，再触发推理。若希望启动即加载，可设置 `HEALBENCH_PRELOAD_REWARD=true` 或 `HEALBENCH_PRELOAD_SD35=true`。

## 数据配置

默认目录结构：

```text
data/
  category.json
  Df_pro_V2.json
  <FEATURED_IMAGE_PATHS 中的图片文件>
models/
  reward_blip_v2_3head/best.pt
  blip-itm-base-coco/
  stable-diffusion-3.5-medium/
  checkpoint-4000/lora/adapter_config.json
```

### category.json

格式为 `{"大类": ["小类1", "小类2"]}`，用于打分时的真实类别校验。

### 数据集 JSON

`Df_pro_V2.json` 可以是对象或数组，每个条目包含：


| 字段      | 说明     |
| --------- | -------- |
| `path`    | 图片路径 |
| `top_cat` | 大类     |
| `sub_cat` | 小类     |
| `caption` | 描述文本 |

路径解析规则：

- 相对图片路径以**数据目录**为基准。
- 旧 Linux 路径会尝试按**文件名**在数据目录根目录匹配。
- 本地图片必须位于数据目录内。

### 精选图片

精选图片名单在 `app.py` 的 `FEATURED_IMAGE_PATHS` 中配置。精选图片没有元数据时仍能显示。

精选接口只检查白名单内的本地图片，通过文件名匹配 JSON 元数据，**不逐条访问整个数据集中的旧服务器路径**。前端等待精选接口超过 15 秒时显示超时错误。

### 自定义数据路径

可以在 PyCharm 的运行配置中设置环境变量，或在 PowerShell 中设置：

```powershell
$env:HEALBENCH_DATA_ROOT = 'D:\datasets\healbench'
$env:HEALBENCH_CATE_JSON = 'D:\datasets\healbench\cate.json'
$env:HEALBENCH_DF_PRO_JSON = 'D:\datasets\healbench\Df_pro.json'
python app.py
```

未设置的路径使用默认值；环境变量中的相对路径以**项目目录**为基准。

## 模型配置

默认使用 `cuda:0`、20 steps、512 × 512，基础模型模式开启。网页从 `/api/system/status` 获取实际参数和缺失文件信息。

### 模型依赖

模型推理需要：

- 与 GPU 匹配的 PyTorch
- `diffusers`、`transformers`、`accelerate`、`Pillow`
- Flask（Web 服务）
- `peft`（仅 LoRA 模式需要）

请在 PyCharm 中使用已安装这些依赖的 Python 解释器。

基础模式仅导入 `SD35_m`，不需要 `SD35_m_RL` 或 `peft`。

## 环境变量一览


| 环境变量                    | 默认值 / 用途                                 |
| --------------------------- | --------------------------------------------- |
| `HEALBENCH_DATA_ROOT`       | 数据根目录                                    |
| `HEALBENCH_CATE_JSON`       | 类别文件路径                                  |
| `HEALBENCH_DF_PRO_JSON`     | 数据集 JSON 路径                              |
| `HEALBENCH_MODEL_ROOT`      | 项目`models` 目录                             |
| `HEALBENCH_REWARD_CODE_DIR` | 项目目录，存放`reward_model2.py`              |
| `HEALBENCH_REWARD_CKPT`     | `models/reward_blip_v2_3head/best.pt`         |
| `HEALBENCH_BLIP_DIR`        | `models/blip-itm-base-coco`                   |
| `HEALBENCH_SD_BASE_MODEL`   | `models/stable-diffusion-3.5-medium`          |
| `HEALBENCH_SD_LORA_DIR`     | `models/checkpoint-4000/lora`                 |
| `HEALBENCH_REWARD_DEVICE`   | `cuda:0`                                      |
| `HEALBENCH_SD_DEVICE`       | `cuda:0`                                      |
| `HEALBENCH_BASE_SD_ONLY`    | `true`；设为 `false` 加载 LoRA，需安装 `peft` |
| `HEALBENCH_PRELOAD_REWARD`  | `false`；设为 `true` 启动时预加载打分模型     |
| `HEALBENCH_PRELOAD_SD35`    | `false`；设为 `true` 启动时预加载生成模型     |

> `HEALBENCH_BASE_SD_ONLY` 只影响**未指定模式**的 API 请求和启动预加载模式；网页对比不受此开关限制。

## 文生图对比说明

文生图页面提供**左右对比**：左侧 LoRA、右侧基座。

- 点击“生成两张对比图”后，按**基座、LoRA** 的顺序生成。
- 两者使用相同的输入提示词、种子和参数。
- 后端会追加各自的风格描述：
  - **基座**：偏低饱和、平淡光线和低细节。
  - **LoRA**：偏和谐配色、柔和暖光和精细细节。
- 附加词由 `app.py` 的 `SD_PROMPT_SUFFIXES` 配置，**不显示在输入框中**。
- 该展示包含风格预设差异，**不是仅切换适配器的受控对比**。
- 也可以**单独重生成一侧**，各侧结果展示输入提示词，API 的 `effective_prompt` 返回实际推理提示词。

### 模型加载策略

- 两种模式共用一份基座。
- 首次请求 LoRA 时注入适配器；之后生成基座图时通过 PEFT 的 `disable_adapter()` 临时禁用适配器。
- 加载和推理**串行执行**，避免重复加载基座占用显存。
- 请求显式传入 `mode=base_sd_only` 或 `mode=lora`，因此网页对比不受默认模式开关限制。
- 一侧失败会独立显示错误。

## 接口与错误处理

- `/api/system/status`：返回实际参数和缺失文件信息。
- 缺少数据集文件的接口会返回**带具体路径的 JSON 错误**，便于定位问题。
- 程序不会生成虚假类别或统计。

## 回归测试

轻量接口回归检查（**无需 GPU、模型推理依赖**）：

```powershell
python -m pip install flask
python -m unittest discover -s tests -v
node tests/test_frontend.cjs
```

```
