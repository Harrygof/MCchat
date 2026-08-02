# CMExam LoRA SFT 方案

## 1. 目标

使用 Qwen2.5-7B-Instruct 作为基础模型，通过 LoRA 在 CMExam 中文医学考试数据上进行监督微调，提升模型的中文医学选择题能力。

训练完成后需要分别评估：

1. CMExam 测试集准确率，用于衡量医学能力提升。
2. C-Eval、MMLU-Pro、MATH-500 和 HumanEval+，用于检查激活 LoRA 后是否出现明显的通用能力下降。

计划实现的文件：

    training/sft/train_cmexam_lora.py
    scripts/run_cmexam_sft.sh

本方案阶段不实现训练代码。

## 2. 模型与训练方式

基础模型：

    /home/u2023311705/programme/MCchat/model/models--Qwen--Qwen2.5-7B-Instruct

训练方式：

- 标准 BF16 LoRA SFT。
- 基础模型参数冻结。
- 只训练 LoRA 参数。
- 不进行 4-bit 量化，不依赖 bitsandbytes。
- 使用 Hugging Face Transformers 和 PEFT 实现。

如果后续确认单卡显存不足，再单独考虑 QLoRA，不在第一版中增加该复杂度。

## 3. 数据划分

训练集：

    data/datasets--fzkuji--CMExam/train.json

验证集：

    data/datasets--fzkuji--CMExam/valid.json

测试集：

    data/datasets--fzkuji--CMExam/test.json

使用原则：

- train.json 参与梯度训练。
- valid.json 只用于验证损失、超参数判断和最佳 checkpoint 选择。
- test.json 在训练期间完全不读取，只在训练完成后通过 vLLM 评估。
- 不修改任何原始数据集文件，清洗和格式转换全部在内存中完成。

## 4. 数据特点与清洗

CMExam 本地数据使用一行一个 JSON 对象的格式，虽然扩展名为 .json，但实际应按 JSONL 读取。

训练集共 54,497 条，字段包括：

- Question：题干。
- Options：选项列表，通常为 A 至 E。
- Answer：单选或多选答案。
- Explanation：答案解析。

需要进行以下清洗：

1. 过滤训练集中 5 条答案字母超出可用选项的异常数据。
2. 删除训练集中 1 条完全重复数据。
3. 过滤验证集中 1 条缺少答案的数据。
4. 统一多选答案顺序，例如 EAC 归一化为 ACE。
5. 检查 Question、Options、Answer 和 Explanation 的基本字段完整性。

清洗后预计保留约 54,491 条训练数据。

数据中约 3% 为多选题，不能按纯单选任务处理。例如：

    Answer: ABCE

训练和评估时都需要支持多选答案。

## 5. Chat 训练格式

每条数据转换为 Qwen Chat 格式。

System 示例：

    你是一名中文医学考试助手。题目可能是单选题或多选题，
    请给出所有正确选项并进行解析。

User 示例：

    下列各项，最符合“主诉”书写要求的是
    A. 患高血压病3年
    B. 心绞痛反复发作3年
    C. 3年前开始多饮，多食，多尿
    D. 吞咽困难，进行性加重已1月余
    E. 某医院确诊为肺癌，介绍病人来诊

Assistant 示例：

    答案：D
    解析：主诉一般包括患者就诊的主要症状或体征及持续时间……

多选题输出格式：

    答案：ABCE
    解析：……

答案放在解析之前，原因是：

- 评估脚本可以在生成开头稳定解析答案。
- 即使模型没有完全遵守“只输出答案”的评估指令，也不容易因为生成长度限制而丢失最终答案。
- 单选和多选可以使用统一的解析规则。

## 6. Loss 掩码

只对 Assistant 内容计算语言模型损失：

| 消息部分 | 是否计算 Loss |
|---|---|
| System | 否 |
| User | 否 |
| Assistant | 是 |

每条样本末尾添加模型的结束 token。

这样可以避免模型将训练容量浪费在复述系统提示、问题和选项上，把监督信号集中在答案与解析中。

## 7. LoRA 配置

第一版推荐参数：

| 参数 | 默认值 |
|---|---:|
| rank | 16 |
| alpha | 32 |
| dropout | 0.05 |
| bias | none |
| task type | CAUSAL_LM |

目标模块：

    q_proj
    k_proj
    v_proj
    o_proj
    gate_proj
    up_proj
    down_proj

即 Attention 和 MLP 中的主要线性层都加入 LoRA。

选择 rank 16 的原因：

- 54K 医学选择题数据充足，但任务形式相对集中。
- 对 7B 模型具有足够的领域适配能力。
- 相比 rank 32 或 64，占用显存更少，adapter 文件更小。
- 更适合作为兼顾领域能力和通用能力保留的第一组实验。

如果第一版领域提升不足，可进行第二组实验：

| 参数 | 第二组实验 |
|---|---:|
| rank | 32 |
| alpha | 64 |

不建议第一轮直接使用 rank 64。

## 8. 序列长度

推荐默认值：

    max_seq_length = 2048

原因：

- CMExam 大部分题目和解析较短。
- 2048 可以覆盖绝大多数样本。
- 极少数超长解析可能被截断，但答案位于 Assistant 输出开头，不会丢失主要监督标签。
- 相比 4096，训练速度更快、显存占用更低。

显存充足时可以测试：

    max_seq_length = 4096

预计 4096 的收益有限，不作为第一版默认参数。

## 9. 训练超参数

第一版推荐：

| 参数 | 默认值 |
|---|---:|
| num_train_epochs | 2 |
| learning_rate | 1e-4 |
| lr_scheduler_type | cosine |
| warmup_ratio | 0.03 |
| weight_decay | 0.01 |
| max_grad_norm | 1.0 |
| bf16 | true |
| gradient_checkpointing | true |
| seed | 42 |

选择两轮训练的原因：

- 一轮预计可以产生明显提升，但医学解析风格可能尚未充分学习。
- 两轮是领域适配和过拟合风险之间较稳健的起点。
- 三轮及以上更容易强化考试格式偏好，并增加通用能力下降风险。

学习率使用 1e-4，而不是更激进的 2e-4，主要为了降低 LoRA 激活后的能力漂移和灾难性遗忘风险。

## 10. Batch 配置

单卡安全默认值：

| 参数 | 默认值 |
|---|---:|
| per_device_train_batch_size | 1 |
| gradient_accumulation_steps | 16 |
| effective batch size | 16 |

显存充足时可以使用：

| 参数 | 可选值 |
|---|---:|
| per_device_train_batch_size | 2 |
| gradient_accumulation_steps | 8 |
| effective batch size | 16 |

多卡训练的全局 batch 计算方式：

    全局 batch = 单卡 batch × GPU 数量 × 梯度累积步数

建议将全局 batch 保持在 16 或 32。

训练脚本中的单卡 batch、梯度累积步数和最大长度都应支持通过 shell 环境变量覆盖。

## 11. 精度、优化器与显存

推荐配置：

    torch_dtype = bfloat16
    optimizer = adamw_torch_fused

同时启用：

    model.config.use_cache = false
    gradient_checkpointing_enable
    enable_input_require_grads

训练完成后恢复适合推理的配置。

标准 BF16 LoRA 的主要显存组成包括：

- BF16 基础模型权重。
- 激活值。
- LoRA 参数、梯度和优化器状态。

如果 24GB 单卡出现 OOM，优先依次尝试：

1. 保持最大长度 2048，将单卡 batch 调为 1。
2. 确认 gradient checkpointing 已启用。
3. 使用长度分组和动态 padding。
4. 仍无法运行时再考虑 QLoRA。

## 12. Padding 与样本组织

第一版建议：

- 使用动态 padding。
- 使用长度分组，减少同一 batch 中的无效 padding。
- 暂不启用复杂的跨样本 packing。

原因是动态 padding 配合长度分组实现简单、行为清晰，也更容易保证 Assistant-only loss mask 正确。

后续如果训练吞吐明显受短样本 padding 影响，再考虑带 EOS 隔离和正确 loss mask 的 packing。

## 13. 日志、验证与保存

推荐配置：

| 参数 | 默认值 |
|---|---:|
| logging_steps | 10 |
| eval_steps | 500 |
| save_steps | 500 |
| save_total_limit | 2 |
| load_best_model_at_end | true |
| metric_for_best_model | eval_loss |

训练过程使用 valid.json 计算验证损失。

最终 CMExam ACC 不在 Trainer 内生成计算，而是在训练结束后通过现有的 localhost vLLM 评估脚本统一计算，保证基础模型和 LoRA 模型使用完全相同的推理与判分流程。

## 14. 输出形式

计划输出目录：

    outputs/cmexam_lora/

内容大致包括：

    outputs/cmexam_lora/
    ├── checkpoint-xxxx/
    ├── final_adapter/
    │   ├── adapter_config.json
    │   └── adapter_model.safetensors
    ├── trainer_state.json
    └── train_metrics.json

只保存 PEFT LoRA adapter，不复制完整的 7B 基础模型。

final_adapter 可以直接交给 vLLM 的 LoRA 服务参数加载。

## 15. 训练前后评测

### 15.1 基础模型

启动基础模型 vLLM 服务，然后运行：

    OUTPUT_DIR=eval_outputs/cmexam_base bash scripts/run_cmexam_eval.sh

### 15.2 LoRA 模型

使用基础模型启动 vLLM，并通过 enable-lora 和 lora-modules 加载 final_adapter，然后运行：

    MODEL_NAME=对应的LoRA服务名 \
    OUTPUT_DIR=eval_outputs/cmexam_lora \
    bash scripts/run_cmexam_eval.sh

CMExam 评估输出：

    eval_outputs/cmexam_base/
    eval_outputs/cmexam_lora/

主要查看 summary.json 中：

- overall accuracy。
- single-choice accuracy。
- multiple-choice strict accuracy。
- parse failures。

### 15.3 通用能力

LoRA 训练后继续运行四项通用能力评估：

- C-Eval。
- MMLU-Pro。
- MATH-500。
- HumanEval+。

使用与基础模型完全一致的提示词、采样参数和判分规则，判断激活 LoRA 后是否出现明显能力下降。

## 16. 推荐的第一组实验

最终默认配置汇总：

| 项目 | 配置 |
|---|---|
| 基础模型 | Qwen2.5-7B-Instruct |
| 训练方式 | BF16 LoRA SFT |
| LoRA rank | 16 |
| LoRA alpha | 32 |
| LoRA dropout | 0.05 |
| 目标层 | Attention 与 MLP 全部主要线性层 |
| 最大长度 | 2048 |
| 训练轮数 | 2 |
| 学习率 | 1e-4 |
| Scheduler | Cosine |
| Warmup | 3% |
| Weight decay | 0.01 |
| 全局 batch | 16 |
| 精度 | BF16 |
| Gradient checkpointing | 开启 |
| Loss | 只计算 Assistant 部分 |
| 输出格式 | 答案在前，解析在后 |
| 最终产物 | PEFT LoRA adapter |

这组配置以稳定为优先，目标是在明显提升 CMExam 医学考试能力的同时，尽量减少 LoRA 激活后的通用能力损失。
