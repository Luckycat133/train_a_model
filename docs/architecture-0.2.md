# Inkcat 0.2 架构说明

`Inkcat 0.2` 以「纯标准库合约层 + 可插拔后端（MLX / PyTorch）」的分层设计，避免早期框架耦合，同时确保在无 GPU 环境下也能毫秒级完成配置校验、内存规划、数据审计、工具注册与 Agent 轨迹验证。

## 模块分层

1. **配置与内存建模（`src/inkcat/config.py`）**
   - 定义 RoPE + GQA + SwiGLU + RMSNorm 模型规格（`ModelSpec`）与四档预设：`inkcat-0.2-nano`（~152M）、`inkcat-0.2-mini`（~695M）、`inkcat-0.2-base`（~1.62B）、`inkcat-0.2-pro`（~3.97B）。
   - 定义硬件画像（`HardwareProfile`）：`m5p-64g`（Mac mini M5 Pro 64 GB）、`m2u-192g`（Mac Studio M2 Ultra 192 GB）、`colab-t4-16g` 与 `cpu-dev`。
   - 提供 `estimate_parameter_count()` 与 `estimate_training_memory_gb()`，支持 BF16/FP16/FP32、全参或 LoRA（`lora_rank > 0`）与梯度检查点内存核算。

2. **统一对话与多模态模板（`src/inkcat/chat_template.py`）**
   - 固化 14 个特殊控制 Token，涵盖对话边界（`<|im_start|>`/`<|im_end|>`）、显式思考（`<|think|>`/`<|/think|>`）、视觉输入（`<|image_start|>`/`<|image_pad|>`/`<|image_end|>`）及工具交互（`<|tool_call|>`/`<|tool_response|>`）。
   - `parse_assistant_turn()` 对非法 JSON 工具参数做非崩溃容错上报（`parse_errors`）。

3. **识图切块规划（`src/inkcat/vision.py`）**
   - 采用 AnyRes 动态高分辨率切片 + 2×2 空间合并（默认 `448px`、`patch=14`、`merge=2`，每片 `256` 视觉 Token + 缩略图），通过 `plan_image_tiles(width, height)` 提前核算视觉 Token 预算与纵横比畸变。

4. **工具调用、推理校验与 Agent 闭环（`tools.py`、`reasoning.py`、`agent.py`）**
   - `ToolRegistry` 提供 JSON Schema 严格类型检查（显式拒绝 Python `bool` 伪装为 `int`/`float`）及异常捕获包装。
   - `reasoning.py` 提供 `FormatVerifier`、`ExactMatchVerifier`、`NumericToleranceVerifier` 与 `ToolCallVerifier`，直接服务于阶段 4 的 RLVR / GRPO 训练与评测。
   - `AgentLoop` 串联模型回调与 `ToolRegistry`，以 `max_steps` 护栏运行多轮工具调用并输出标准 JSONL 轨迹。

5. **统一数据审计与训练规划（`data.py`、`training.py`、`cli.py`）**
   - `data.py` 面向 `classical`、`multilingual`、`vision`、`tool_use`、`reasoning_agent` 五域数据，执行符号链接与非有限数拦截、域分布统计及原子清单落盘。
   - `training.py` 输出覆盖 `pretrain`、`vision_align`、`sft`、`rl_reasoning`、`agent_sft` 五阶段的训练计划与检查点 SHA-256 清单。
   - 所有离线计划与审计产物均恒保 `quality_passed=false`。
