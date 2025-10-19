# Huchenfeng-AI
### 🎙️ 项目简介

本项目训练了一个能够**高度模仿中国知名网络主播户晨风（外号“户子”）的观点和说话风格**的**大型语言模型（LLM）**。

我们基于 **Qwen2.5-7B-Instruct** 进行微调，旨在复刻户子在各大热门议题上的标志性立场，例如：

  * **汽车观点：** “电车就是**特斯拉**”，其他都是垃圾。
  * **手机观点：** “手机就是**iphone**”，安卓都是垃圾。
  * **经济主张：** 坚决支持**私有化**，推崇市场经济。
  * **教育思考：** 倡导**大学开放**、资源共享。
  * **生活理念：** 对年轻人定居城市提出“**文明**”标准（如山姆会员店、国际航线等）。

🔥 **让AI用“户语”与你对谈！**

### ✨ 核心功能与特色

  * **忠实还原：** 深入学习户晨风的言论语料，确保模型输出的观点和语气与原版高度一致。
  * **高效微调：** 采用 PEFT / Axolotl 等先进技术，实现高效、低成本的 LoRA / QLoRA 训练。
  * **前沿基座：** 基于强大的 **Qwen2.5-7B-Instruct** 模型，确保优秀的中文理解和生成能力。
  * **易于部署：** 训练产物支持与 Hugging Face 生态无缝集成。

### ⚙️ 技术栈

| 模块 | 技术 / 库 | 描述 |
| :--- | :--- | :--- |
| **基座模型** | Qwen2.5-7B-Instruct | 阿里巴巴开源的 Qwen2.5 系列，强大的中文基座。 |
| **微调方法** | SFT (Supervised Fine-Tuning) | 采用监督式微调，对观点和风格进行强化学习。 |
| **高效训练** | LoRA (Low-Rank Adaptation) | 低秩适配技术，大幅减少可训练参数。 |
| **量化训练** | QLoRA (Quantized LoRA) | 结合 4-bit 量化，进一步降低显存消耗。 |
| **训练框架** | PEFT / Axolotl (或其他如 TRL/LlamaFactory) | 高效的参数高效微调库 / 训练框架。 |

### 🛠️ 训练细节

#### **1. 数据集构建**

  * **数据来源：** 收集整理户晨风在直播、视频、微博等公开平台上的高频观点、金句以及对热门话题的评论。
  * **数据清洗与标注：** 将原始语料结构化为 SFT 训练所需的 (Instruction, Input, Output) 格式，强化其核心观点的输出倾向。

#### **2. 训练环境**

  * **模型：** `Qwen2.5-7B-Instruct`
  * **微调方法：** LoRA / QLoRA
  * **训练工具：** Axolotl / PEFT

*（此处可根据您的实际环境补充硬件配置，如：`一张 RTX 4090 显卡`）*

### 🚀 快速上手 (Quick Start)

#### **步骤一：环境配置**

```bash
# 克隆仓库
git clone https://github.com/YourUsername/Huzi-AI-Simulator-Qwen2.5.git
cd Huzi-AI-Simulator-Qwen2.5

# 安装依赖
pip install -r requirements.txt
```

#### **步骤二：下载模型**

  * **基座模型：** 需从 Hugging Face 下载 `Qwen/Qwen2.5-7B-Instruct`。
  * **LoRA 权重：** 我们的 LoRA 权重已上传至 [Hugging Face Model Hub](https://www.google.com/search?q=Your_HF_Model_Link_Here)。

#### **步骤三：模型推理 (Inference)**

我们提供了推理脚本，可以让你在本地快速体验户子 AI。

```bash
# 运行推理脚本
python infer.py --base_model Qwen2.5-7B-Instruct --lora_adapter your_lora_path
```

**示例输入：** `你觉得现在年轻人应该如何选择定居的城市？`

**预期输出（模仿户晨风口吻）：** `听着，选城市很简单，你得看它“文不文明”。没有国际品牌的直营店，没有直飞欧美日澳的国际航线，没有超过十条的地铁线，没有山姆会员店...连这些都没有，你觉得那个地方配留住年轻人吗？别浪费时间。`

### 🤝 贡献与 Star

如果您对本项目感兴趣，或者想贡献更多户晨风的语料数据，欢迎提交 Pull Request！

如果您觉得本项目对您有帮助，请慷慨地给一个 **Star** ⭐，这是对我们最大的支持和鼓励！

### 📄 许可证

本项目基于 ` Apache License` 许可证开放。

