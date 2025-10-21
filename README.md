# Huchenfeng-AI

<!-- [English version]() -->

### 项目简介

本项目训练了一个能够高度模仿中国知名网络主播户晨风的观点和说话风格的大语言模型。

我们基于 **Qwen2.5-7B-Instruct** 进行微调，旨在复刻户子在各大热门议题上的标志性立场


### ✨ 技术实现细节
- 数据集：基于[户晨风直播对话](https://github.com/Olcmyk/HuChenFeng),对原有的md文件进行对话处理成jsonl，及parquet格式作为微调训练数据，对应的处理好后的数据集已经在huggingface上开源，具体见[这里](https://huggingface.co/datasets/wangzh12023/HuChenFeng-live-dialogue)。

- 微调方法： SFT
- 框架： PEFT 





### 🚀 快速上手 

> 你可以根据本repo提供的训练脚本，调整参数后在自己的集群上训练。



1. 安装依赖
```bash
git clone https://github.com/wangzh12023/Huchenfeng-AI.git
cd Huchenfeng-AI

# 安装依赖
pip install ...
# TBD：写requirements.txt
# 为了防止torch遍地飞，本作者偷懒在之前的某实验环境直接进行的实验，所以你需要根据本实验的训练脚本自行写requirements.txt，如果遇到问题可以提issue。
```

2. 配置shell脚本

- 将 `train.sh.template` 重命名为 `train.sh`，并填写你的 Hugging Face Token 和 Weights & Biases API Key。

3. 配置训练参数

- 根据你的硬件资源，调整 `train_model.py` 中的训练参数，例如 batch size、学习率等。batch size过大可能会导致GPU爆显存。





### 后续优化方向
- 数据集：现有数据集大约有200k+条对话，对于微调来说已经十分充足，但是训练数据的质量一般，

- 存在问题： 现有的训练效果（1个epoch）来看，模型在推理上可能学习到了很多网友的说话风格和思维，原因推测是模型微调时建模的是user和assistent的对话的全序列而非assistent的回答，导致计算损失的时候计算了总损失，尽管loss不高，最终的效果可能也并非理想。但是如果只计算assistent的回答部分的loss，可能导致不能充分建模问答的上下文关系。

### 🤝 贡献与 Star

如果您对本项目感兴趣，或者想贡献更多户晨风的语料数据，欢迎提交 Pull Request！

如果您有任何建议或意见，也欢迎通过 Issue 与我们交流。

如果您觉得本项目对您有帮助，请慷慨地给一个 **Star** ⭐，这是对我们最大的支持和鼓励！

###  特别鸣谢

感谢 [Olcmyk](https://github.com/Olcmyk) 提供的宝贵数据和支持。

