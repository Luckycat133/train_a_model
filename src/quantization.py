"""
灵猫墨韵 AWQ 量化实现
激活感知权重量化 (Activation-aware Weight Quantization)

主要功能：
- 支持 4位 和 8位 量化
- 激活感知权重量化
- 权重分组量化
- 完整的量化/反量化流程
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple, List
from dataclasses import dataclass
import logging
import warnings

logger = logging.getLogger(__name__)


@dataclass
class QuantizationConfig:
    """量化配置"""
    bits: int = 4  # 量化位数，支持 4 或 8
    group_size: int = 128  # 量化分组大小
    has_zero_point: bool = False  # 是否使用零点
    symmetric: bool = True  # 是否对称量化


class AWQLinear(nn.Module):
    """
    AWQ 量化线性层
    
    这是一个轻量级实现，专注于：
    1. 基础 AWQ 算法实现
    2. 激活感知权重量化
    3. 支持 4位/8位 量化
    """
    
    def __init__(
        self,
        in_features: int,
        out_features: int,
        config: Optional[QuantizationConfig] = None,
        bias: bool = True,
    ):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.config = config or QuantizationConfig()
        
        # 验证配置
        assert self.config.bits in [4, 8], "Only 4-bit and 8-bit quantization supported"
        assert self.config.group_size > 0, "Group size must be positive"
        
        # 计算量化参数
        self.group_size = self.config.group_size
        self.bits = self.config.bits
        self.num_groups = (in_features + self.group_size - 1) // self.group_size
        
        # 注册量化权重和缩放因子的 buffer
        # 注意：在实际部署中，这些会被进一步压缩存储
        self.register_buffer('qweight', torch.empty((out_features, in_features), dtype=torch.int8))
        self.register_buffer('scales', torch.empty((out_features, self.num_groups), dtype=torch.float32))
        
        if self.config.has_zero_point:
            self.register_buffer('zero_points', torch.empty((out_features, self.num_groups), dtype=torch.int8))
        else:
            self.zero_points = None
        
        if bias:
            self.register_buffer('bias', torch.empty(out_features, dtype=torch.float32))
        else:
            self.bias = None
        
        # 标记是否已量化
        self._quantized = False
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """前向传播 - 在线反量化并计算"""
        if not self._quantized:
            raise RuntimeError("AWQLinear layer not quantized yet. Call quantize() first.")
        
        # 反量化权重
        weight = self._dequantize_weight()
        
        # 确保数据类型匹配
        weight = weight.to(x.dtype)
        bias = self.bias.to(x.dtype) if self.bias is not None else None
        
        return F.linear(x, weight, bias)
    
    def _dequantize_weight(self) -> torch.Tensor:
        """反量化权重"""
        out_features, in_features = self.qweight.shape
        
        # 将权重重塑为分组格式
        qweight_reshaped = self.qweight.view(out_features, self.num_groups, self.group_size)
        scales_reshaped = self.scales.unsqueeze(-1)
        
        if self.config.has_zero_point:
            zero_points_reshaped = self.zero_points.unsqueeze(-1)
            weight = (qweight_reshaped.to(torch.float32) - zero_points_reshaped.to(torch.float32)) * scales_reshaped
        else:
            weight = qweight_reshaped.to(torch.float32) * scales_reshaped
        
        # 重塑回原始形状
        weight = weight.view(out_features, in_features)
        return weight
    
    @torch.no_grad()
    def quantize(
        self,
        weight: torch.Tensor,
        input_activations: Optional[List[torch.Tensor]] = None,
    ):
        """
        执行 AWQ 量化
        
        Args:
            weight: 原始全精度权重 [out_features, in_features]
            input_activations: 激活值样本，用于激活感知量化
        """
        out_features, in_features = weight.shape
        if out_features != self.out_features or in_features != self.in_features:
            warnings.warn(
                f"Weight shape {(out_features, in_features)} does not match expected "
                f"{(self.out_features, self.in_features)}; resizing buffers",
                UserWarning,
                stacklevel=2,
            )
            self.out_features = out_features
            self.in_features = in_features
            self.num_groups = (in_features + self.group_size - 1) // self.group_size
            self.register_buffer('qweight', torch.empty((out_features, in_features), dtype=torch.int8, device=weight.device))
            self.register_buffer('scales', torch.empty((out_features, self.num_groups), dtype=torch.float32, device=weight.device))
            if self.config.has_zero_point:
                self.register_buffer('zero_points', torch.empty((out_features, self.num_groups), dtype=torch.int8, device=weight.device))
            if self.bias is not None:
                self.register_buffer('bias', torch.empty(out_features, dtype=torch.float32, device=weight.device))

        # 计算缩放因子
        if input_activations is not None and len(input_activations) > 0:
            scales = self._compute_activation_aware_scales(weight, input_activations)
        else:
            scales = self._compute_basic_scales(weight)
        
        # 量化权重
        qweight, zero_points = self._quantize_weight_core(weight, scales)
        
        # 保存量化结果
        if qweight.dtype != torch.int8 and ((qweight < -128).any() or (qweight > 127).any()):
            raise ValueError("Quantized weight values exceed int8 range [-128, 127]")
        self.qweight.copy_(qweight.to(torch.int8))
        self.scales.copy_(scales.to(torch.float32))

        if self.config.has_zero_point and zero_points is not None:
            if zero_points.dtype != torch.int8 and ((zero_points < -128).any() or (zero_points > 127).any()):
                raise ValueError("Zero point values exceed int8 range [-128, 127]")
            self.zero_points.copy_(zero_points.to(torch.int8))
        
        self._quantized = True
    
    def _compute_group_scales(self, tensor: torch.Tensor) -> torch.Tensor:
        """计算分组量化缩放因子"""
        out_features, _ = tensor.shape
        tensor_reshaped = tensor.view(out_features, self.num_groups, self.group_size)

        qmax = 2 ** (self.bits - 1) - 1
        qmin = -2 ** (self.bits - 1)

        if self.config.symmetric:
            max_val = tensor_reshaped.abs().max(dim=-1)[0]
            scales = max_val / qmax
        else:
            min_val = tensor_reshaped.min(dim=-1)[0]
            max_val = tensor_reshaped.max(dim=-1)[0]
            scales = (max_val - min_val) / (qmax - qmin)

        return torch.clamp(scales, min=1e-8)

    def _compute_basic_scales(self, weight: torch.Tensor) -> torch.Tensor:
        """基础缩放因子计算 - 仅使用权重"""
        return self._compute_group_scales(weight)

    def _compute_activation_aware_scales(self, weight: torch.Tensor, input_activations: List[torch.Tensor]) -> torch.Tensor:
        """激活感知缩放因子计算 - AWQ 的核心"""
        _, in_features = weight.shape
        if not input_activations:
            return self._compute_group_scales(weight)
        normalized = []
        for act in input_activations:
            if act.shape[-1] != in_features:
                logger.debug(
                    "Skipping activation tensor with feature dim %d != weight in_features %d",
                    act.shape[-1],
                    in_features,
                )
                continue
            normalized.append(act.reshape(-1, in_features).to(device=weight.device, dtype=torch.float32))
        if not normalized:
            return self._compute_group_scales(weight)
        all_acts = torch.cat(normalized, dim=0)
        act_importance = all_acts.abs().mean(dim=0)
        weighted_weight = weight * act_importance.unsqueeze(0)
        return self._compute_group_scales(weighted_weight)
    
    def _quantize_weight_core(
        self,
        weight: torch.Tensor,
        scales: torch.Tensor,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """核心量化逻辑"""
        out_features, in_features = weight.shape
        
        # 重塑权重和缩放因子
        weight_reshaped = weight.view(out_features, self.num_groups, self.group_size)
        scales_reshaped = scales.unsqueeze(-1)
        
        qmax = 2 ** (self.bits - 1) - 1
        qmin = -2 ** (self.bits - 1)
        
        if self.config.symmetric:
            # 对称量化
            qweight = torch.round(weight_reshaped / scales_reshaped)
            zero_points = None
        else:
            # 非对称量化 - 计算零点
            min_val = weight_reshaped.min(dim=-1, keepdim=True)[0]
            zero_points = torch.round(-min_val / scales_reshaped).squeeze(-1)
            zero_points = torch.clamp(zero_points, qmin, qmax)
            
            qweight = torch.round(weight_reshaped / scales_reshaped) + zero_points.unsqueeze(-1)
        
        # 裁剪到量化范围
        qweight = torch.clamp(qweight, qmin, qmax)
        
        # 重塑回原始形状
        qweight = qweight.view(out_features, in_features)
        
        return qweight, zero_points
    
    @classmethod
    def from_linear(
        cls,
        linear: nn.Linear,
        config: Optional[QuantizationConfig] = None,
        input_activations: Optional[List[torch.Tensor]] = None,
    ) -> 'AWQLinear':
        """从现有线性层创建量化层"""
        awq_linear = cls(
            linear.in_features,
            linear.out_features,
            config=config,
            bias=linear.bias is not None,
        )
        
        # 复制偏置
        if linear.bias is not None:
            awq_linear.bias.copy_(linear.bias.to(torch.float32))
        
        # 执行量化
        awq_linear.quantize(linear.weight, input_activations)
        
        return awq_linear


@torch.no_grad()
def quantize_model(
    model: nn.Module,
    config: Optional[QuantizationConfig] = None,
    input_activations: Optional[dict] = None,
    layers_to_quantize: Optional[List[str]] = None,
) -> nn.Module:
    """
    量化整个模型
    
    Args:
        model: 要量化的模型
        config: 量化配置
        input_activations: 每层的激活值字典 {layer_name: [activations]}
        layers_to_quantize: 要量化的层名称列表，None表示所有线性层
    
    Returns:
        量化后的模型
    """
    config = config or QuantizationConfig()
    
    def _replace_module(module: nn.Module, prefix: str = ''):
        """递归替换模块中的线性层"""
        for name, child in module.named_children():
            full_name = f'{prefix}.{name}' if prefix else name
            
            # 检查是否需要量化这个层
            should_quantize = (
                isinstance(child, nn.Linear) and
                (layers_to_quantize is None or any(ln in full_name for ln in layers_to_quantize))
            )
            
            if should_quantize:
                # 获取该层的激活值
                acts = input_activations.get(full_name, None) if input_activations else None
                
                # 替换为量化层
                awq_linear = AWQLinear.from_linear(child, config, acts)
                setattr(module, name, awq_linear)
            else:
                # 递归处理子模块
                _replace_module(child, full_name)
    
    # 创建模型副本
    import copy
    quantized_model = copy.deepcopy(model)
    
    # 替换线性层
    _replace_module(quantized_model)
    
    return quantized_model


@torch.no_grad()
def collect_activations(
    model: nn.Module,
    dataloader: torch.utils.data.DataLoader,
    num_samples: int = 32,
    device: Optional[torch.device] = None,
) -> dict:
    """
    收集模型各层的激活值，用于激活感知量化
    
    Args:
        model: 模型
        dataloader: 数据加载器
        num_samples: 收集的样本数
        device: 设备
    
    Returns:
        激活值字典 {layer_name: [activations]}
    """
    activations = {}
    hooks = []
    
    def make_hook(name):
        def hook(module, input, output):
            if name not in activations:
                activations[name] = []
            if len(activations[name]) < num_samples:
                # 保存输出激活值（通常是这个层的输出）
                # 注意：也可以保存 input[0]，取决于我们要捕捉什么
                if isinstance(output, tuple):
                    # 如果是 tuple，取第一个元素
                    act = output[0]
                else:
                    act = output
                if isinstance(act, torch.Tensor):
                    activations[name].append(act.detach().cpu())
        return hook

    # 为所有线性层注册钩子
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear):
            hook = module.register_forward_hook(make_hook(name))
            hooks.append(hook)

    # 前向传播收集激活
    model.eval()
    samples_collected = 0

    try:
        with torch.no_grad():
            for batch in dataloader:
                if samples_collected >= num_samples:
                    break

                did_forward = False
                batch_samples = 1
                # 处理批次
                if isinstance(batch, dict):
                    input_ids = batch.get('input_ids')
                    if input_ids is not None:
                        if isinstance(input_ids, torch.Tensor):
                            batch_samples = input_ids.shape[0] if input_ids.ndim > 0 else 1
                            if device:
                                input_ids = input_ids.to(device)
                            model(input_ids)
                            did_forward = True
                elif isinstance(batch, torch.Tensor):
                    batch_samples = batch.shape[0] if batch.ndim > 0 else 1
                    if device:
                        batch = batch.to(device)
                    model(batch)
                    did_forward = True
                elif isinstance(batch, (list, tuple)) and len(batch) > 0:
                    # 处理列表/元组批次
                    first = batch[0]
                    if isinstance(first, torch.Tensor):
                        batch_samples = first.shape[0] if first.ndim > 0 else 1
                        if device:
                            first = first.to(device)
                        model(first)
                        did_forward = True

                if did_forward:
                    samples_collected += min(batch_samples, num_samples - samples_collected)
    finally:
        # 移除钩子
        for hook in hooks:
            hook.remove()

    return activations
