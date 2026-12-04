"""Reinforcement Learning trainer prototypes (DPO/GRPO) built on ``BaseTrainer`` and ``runtime``."""

from __future__ import annotations

import copy
from dataclasses import dataclass, replace
import os
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.data import DataLoader, Dataset
except Exception:  # pragma: no cover
    torch = None
    nn = None
    F = None

from src.data.records import read_training_samples
from src.logger import get_logger
from src.model import SimpleTransformer
from src.training.runtime import (
    attach_mla_metadata, load_classical_tokenizer, load_pretrained_checkpoint, top_p_sample_next_token,
    unwrap_logits
)
from .base_trainer import BaseTrainer, TrainingConfig

logger = get_logger("LingmaoMoyun.RL")


def _encode_truncated(tokenizer: Any, text: str, limit: int) -> List[int]:
    try:
        ids = tokenizer.encode(text, max_length=limit, truncation=True)
    except TypeError:
        ids = tokenizer.encode(text)
    return list(ids[: max(limit, 1)])


@dataclass
class RLConfig(TrainingConfig):
    """Configuration for DPO and GRPO alignment trainers."""

    method: str = "dpo"
    beta: float = 0.1
    gamma: float = 1.0
    epsilon: float = 0.2
    epsilon_old: float = 0.2
    ref_model: Optional[nn.Module] = None
    reward_model_path: Optional[str] = None
    preference_data_file: Optional[str] = None
    tokenizer_path: str = "tokenizer.json"
    grpo_group_size: int = 4
    max_response_length: int = 512
    reward_weights: Optional[Dict[str, float]] = None
    kl_coef: float = 0.1
    clip_reward: float = 5.0
    normalize_rewards: bool = True
    use_ema: bool = False
    ema_beta: float = 0.99
    dpo_alpha: float = 1.0
    grpo_advantage_norm: bool = True


class PreferenceDataset(Dataset):
    """Preference dataset parsing ``(prompt, chosen, rejected)`` triples."""

    def __init__(self, data_path: str, tokenizer: Any, max_length: int = 1024, max_prompt_length: int = 512):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.max_prompt_length = max_prompt_length
        self.samples = read_training_samples(data_path, self._parse_item, logger.warning)
        logger.info(f"Loaded {len(self.samples)} preference pairs for RL training")

    @staticmethod
    def _parse_item(item: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        prompt = item.get("prompt") or item.get("instruction")
        chosen = item.get("chosen") or item.get("chosen_response") or item.get("output")
        rejected = item.get("rejected") or item.get("rejected_response")
        if prompt and chosen and rejected:
            return {"prompt": prompt, "chosen": chosen, "rejected": rejected}
        return None

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        sample = self.samples[idx]
        prompt_ids = _encode_truncated(self.tokenizer, sample["prompt"], self.max_prompt_length)
        rem = max(1, self.max_length - len(prompt_ids))
        chosen_ids = _encode_truncated(self.tokenizer, sample["chosen"], rem)
        rejected_ids = _encode_truncated(self.tokenizer, sample["rejected"], rem)
        return {
            "prompt_ids": torch.tensor(prompt_ids, dtype=torch.long),
            "chosen_ids": torch.tensor(chosen_ids, dtype=torch.long),
            "rejected_ids": torch.tensor(rejected_ids, dtype=torch.long),
            "prompt": sample["prompt"],
            "chosen": sample["chosen"],
            "rejected": sample["rejected"],
        }


class RLTrainer(BaseTrainer):
    """Shared RL base trainer handling reference model cloning and optional EMA tracking."""

    def __init__(
        self, config: Optional[RLConfig] = None, model: Optional[nn.Module] = None,
        ref_model: Optional[nn.Module] = None, train_loader: Optional[DataLoader] = None,
        eval_loader: Optional[DataLoader] = None, accelerator: Optional[Any] = None,
        tokenizer: Optional[Any] = None, device: Optional[torch.device] = None, use_accelerate: bool = True
    ):
        if config is None:
            config = RLConfig()
        super().__init__(
            config=config, model=model, train_loader=train_loader, eval_loader=eval_loader, device=device,
            use_accelerate=use_accelerate, accelerator=accelerator
        )
        self.tokenizer = tokenizer
        self.ref_model = ref_model
        self.ema_model: Optional[nn.Module] = None
        if config.use_ema:
            self._setup_ema()

    def _build_transformer(self, label: str) -> nn.Module:
        model = SimpleTransformer.from_config(self.config.architecture_config())
        logger.info(f"{label} model built with {sum(p.numel() for p in model.parameters()):,} parameters")
        return model

    def _build_ref_model(self) -> nn.Module:
        ref_model = copy.deepcopy(self.model) if self.model is not None else self._build_transformer("Reference")
        for param in ref_model.parameters():
            param.requires_grad = False
        ref_model.to(self.device)
        ref_model.eval()
        return ref_model

    def _setup_ema(self) -> None:
        if self.model is None:
            return
        self.ema_model = copy.deepcopy(self.model)
        for param in self.ema_model.parameters():
            param.requires_grad = False
        self.ema_model.to(self.device)

    def _update_ema(self) -> None:
        if self.ema_model is None or self.model is None:
            return
        with torch.no_grad():
            for ema_p, p in zip(self.ema_model.parameters(), self.model.parameters()):
                ema_p.data.mul_(self.config.ema_beta).add_(p.data, alpha=1 - self.config.ema_beta)


class DPOTrainer(RLTrainer):
    """Direct Preference Optimization (DPO) trainer."""

    def __init__(
        self, config: Optional[RLConfig] = None, model: Optional[nn.Module] = None,
        ref_model: Optional[nn.Module] = None, train_loader: Optional[DataLoader] = None,
        eval_loader: Optional[DataLoader] = None, accelerator: Optional[Any] = None,
        tokenizer: Optional[Any] = None, device: Optional[torch.device] = None, use_accelerate: bool = True
    ):
        if config is None:
            config = RLConfig(method="dpo")
        config.method = "dpo"
        super().__init__(
            config=config, model=model, ref_model=ref_model, train_loader=train_loader, eval_loader=eval_loader,
            accelerator=accelerator, tokenizer=tokenizer, device=device, use_accelerate=use_accelerate
        )

    def build_model(self) -> nn.Module:
        return self.model if self.model is not None else self._build_transformer("DPO")

    def compute_log_probs(
        self, model: nn.Module, input_ids: torch.Tensor, attention_mask: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        outputs = unwrap_logits(model(input_ids, attention_mask=attention_mask))
        logits = outputs[:, :-1]
        log_probs = F.log_softmax(logits, dim=-1)
        token_log_probs = torch.gather(log_probs, dim=-1, index=input_ids[:, 1:].unsqueeze(-1)).squeeze(-1)
        return token_log_probs, logits

    def compute_loss(self, batch: Dict[str, torch.Tensor], **kwargs) -> Tuple[torch.Tensor, Dict[str, float]]:
        if self.ref_model is None:
            self.ref_model = self._build_ref_model()
        chosen_full = torch.cat([batch["prompt_ids"], batch["chosen_ids"]], dim=-1)
        rejected_full = torch.cat([batch["prompt_ids"], batch["rejected_ids"]], dim=-1)

        chosen_lp, _ = self.compute_log_probs(self.model, chosen_full)
        rejected_lp, _ = self.compute_log_probs(self.model, rejected_full)
        with torch.no_grad():
            ref_chosen_lp, _ = self.compute_log_probs(self.ref_model, chosen_full)
            ref_rejected_lp, _ = self.compute_log_probs(self.ref_model, rejected_full)

        chosen_rewards = self.config.beta * (chosen_lp.sum(dim=-1) - ref_chosen_lp.sum(dim=-1))
        rejected_rewards = self.config.beta * (rejected_lp.sum(dim=-1) - ref_rejected_lp.sum(dim=-1))
        reward_margin = chosen_rewards - rejected_rewards
        loss = -F.logsigmoid(reward_margin).mean()
        with torch.no_grad():
            chosen_acc = (reward_margin > 0).float().mean().item()
        return loss, {
            "loss": loss.item(),
            "chosen_acc": chosen_acc,
            "reward_margin": reward_margin.mean().item(),
            "chosen_reward": chosen_rewards.mean().item(),
            "rejected_reward": rejected_rewards.mean().item(),
        }

    def _get_extra_checkpoint_state(self) -> Dict[str, Any]:
        state: Dict[str, Any] = {"trainer_type": "dpo", "method": "dpo"}
        if self.model is not None:
            attach_mla_metadata(state, self.model)
        return state


class GRPOTrainer(RLTrainer):
    """Group Relative Policy Optimization (GRPO) trainer."""

    def __init__(
        self, config: Optional[RLConfig] = None, model: Optional[nn.Module] = None,
        ref_model: Optional[nn.Module] = None, reward_fn: Optional[Callable] = None,
        train_loader: Optional[DataLoader] = None, eval_loader: Optional[DataLoader] = None,
        accelerator: Optional[Any] = None, tokenizer: Optional[Any] = None,
        device: Optional[torch.device] = None, use_accelerate: bool = True
    ):
        if config is None:
            config = RLConfig(method="grpo")
        config.method = "grpo"
        super().__init__(
            config=config, model=model, ref_model=ref_model, train_loader=train_loader, eval_loader=eval_loader,
            accelerator=accelerator, tokenizer=tokenizer, device=device, use_accelerate=use_accelerate
        )
        self.reward_fn = reward_fn

    def build_model(self) -> nn.Module:
        return self.model if self.model is not None else self._build_transformer("GRPO")

    def _sample_responses(
        self, prompts: List[str], temperature: float = 0.7, top_p: float = 0.9
    ) -> Tuple[List[List[int]], List[List[float]]]:
        if self.model is None or self.tokenizer is None:
            raise RuntimeError("Model and tokenizer required for GRPO")
        self.model.eval()
        all_responses: List[List[List[int]]] = []
        all_rewards: List[List[float]] = []

        with torch.no_grad():
            for prompt in prompts:
                prompt_ids = self.tokenizer.encode(prompt)
                prompt_tensor = torch.tensor([prompt_ids], dtype=torch.long, device=self.device)
                group_responses, group_rewards = [], []
                for _ in range(self.config.grpo_group_size):
                    response_ids = self._generate_response(prompt_tensor, temperature=temperature, top_p=top_p)
                    group_responses.append(response_ids)
                    reward = self.reward_fn(prompt, self.tokenizer.decode(response_ids)) if self.reward_fn else 0.0
                    group_rewards.append(reward)
                all_responses.append(group_responses)
                all_rewards.append(group_rewards)

        self.model.train()
        return all_responses, all_rewards

    def _generate_response(
        self, prompt_tensor: torch.Tensor, temperature: float = 0.7, top_p: float = 0.9
    ) -> List[int]:
        prompt_len = prompt_tensor.size(1)
        generated = prompt_tensor.tolist()[0]
        eos_id = getattr(self.tokenizer, "eos_id", None)

        for _ in range(self.config.max_response_length):
            window = torch.tensor([generated[-self.config.context_length :]], dtype=torch.long, device=self.device)
            logits = unwrap_logits(self.model(window))[0, -1]
            next_token = top_p_sample_next_token(logits, temperature=temperature, top_p=top_p)
            generated.append(next_token)
            if (eos_id is not None and next_token == eos_id) or (next_token == 0 and len(generated) > prompt_len):
                break
        return generated[prompt_len:]

    def compute_advantages(self, rewards: List[List[float]]) -> List[List[float]]:
        advantages = []
        for group_rewards in rewards:
            tensor = torch.tensor(group_rewards, dtype=torch.float32, device=self.device)
            mean_r = tensor.mean()
            if self.config.grpo_advantage_norm:
                std_r = tensor.std(correction=0) + 1e-8
                advantages.append(((tensor - mean_r) / std_r).tolist())
            else:
                advantages.append((tensor - mean_r).tolist())
        return advantages

    def compute_loss(self, batch: Dict[str, Any], **kwargs) -> Tuple[torch.Tensor, Dict[str, float]]:
        prompts = batch.get("prompts", [])
        if not prompts:
            return torch.tensor(0.0, device=self.device), {"loss": 0.0, "reward": 0.0}
        if self.ref_model is None:
            self.ref_model = self._build_ref_model()

        responses, rewards = self._sample_responses(prompts)
        advantages = self.compute_advantages(rewards)
        total_loss = torch.tensor(0.0, device=self.device)
        num_samples = 0

        for prompt, group_responses, group_advantages in zip(prompts, responses, advantages):
            prompt_ids = self.tokenizer.encode(prompt)
            p_len = len(prompt_ids)
            prompt_tensor = torch.tensor([prompt_ids], dtype=torch.long, device=self.device)
            for response_ids, advantage in zip(group_responses, group_advantages):
                if not response_ids:
                    continue
                response_tensor = torch.tensor([response_ids], dtype=torch.long, device=self.device)
                full_tensor = torch.cat([prompt_tensor, response_tensor], dim=-1)
                logits = unwrap_logits(self.model(full_tensor))
                log_probs = F.log_softmax(logits[:, :-1, :], dim=-1)
                resp_slice = log_probs[:, p_len - 1 :, :]
                resp_log_probs = resp_slice.gather(dim=-1, index=response_tensor.unsqueeze(-1)).squeeze(-1)
                policy_loss = -(resp_log_probs.mean() * advantage)

                if self.config.kl_coef > 0:
                    with torch.no_grad():
                        ref_logits = unwrap_logits(self.ref_model(full_tensor))
                        ref_log_probs = F.log_softmax(ref_logits[:, :-1, :], dim=-1).detach()
                    kl_div = F.kl_div(log_probs, ref_log_probs, reduction="batchmean", log_target=True)
                    total_loss = total_loss + policy_loss + self.config.kl_coef * kl_div
                else:
                    total_loss = total_loss + policy_loss
                num_samples += 1

        if num_samples > 0:
            total_loss = total_loss / num_samples
        flat_rewards = [r for group in rewards for r in group]
        avg_reward = sum(flat_rewards) / len(flat_rewards) if flat_rewards else 0.0
        return total_loss, {"loss": total_loss.item(), "reward": avg_reward, "num_samples": num_samples}

    def _get_extra_checkpoint_state(self) -> Dict[str, Any]:
        state: Dict[str, Any] = {"trainer_type": "grpo", "method": "grpo"}
        if self.model is not None:
            attach_mla_metadata(state, self.model)
        return state


def create_rl_trainer(
    method: str = "dpo", preference_data_file: Optional[str] = None, model: Optional[nn.Module] = None,
    pretrained_path: Optional[str] = None, model_save_dir: str = "model_weights/rl",
    tokenizer_path: str = "tokenizer.json", batch_size: int = 4, learning_rate: float = 1e-6,
    epochs: int = 3, beta: float = 0.1, kl_coef: float = 0.1, accelerator: Optional[Any] = None,
    num_workers: int = 0, device: Optional[torch.device] = None, use_accelerate: bool = True, **kwargs
) -> Union[DPOTrainer, GRPOTrainer]:
    field_names = set(RLConfig.__dataclass_fields__)
    extra = {k: v for k, v in kwargs.items() if k in field_names}
    config = RLConfig(
        method=method, preference_data_file=preference_data_file, model_save_dir=model_save_dir,
        tokenizer_path=tokenizer_path, batch_size=batch_size, learning_rate=learning_rate, epochs=epochs,
        beta=beta, kl_coef=kl_coef, **extra
    )
    state_dict = None
    if pretrained_path:
        state_dict, mla_cfg, _ = load_pretrained_checkpoint(
            pretrained_path, current_use_mla=config.use_mla, current_latent_dim=config.mla_latent_dim,
            current_num_latent_heads=config.mla_num_latent_heads, map_location="cpu"
        )
        if mla_cfg is not None:
            config = replace(config, **mla_cfg)

    tok = kwargs.get("tokenizer")
    if tok is None and os.path.exists(tokenizer_path):
        try:
            tok = load_classical_tokenizer(tokenizer_path)
            config.vocab_size = len(tok.token_to_id)
        except Exception as exc:
            logger.warning(f"Failed to load tokenizer from {tokenizer_path}: {exc}")

    method_key = method.lower()
    if method_key == "dpo":
        trainer: Union[DPOTrainer, GRPOTrainer] = DPOTrainer(
            config=config, model=model, accelerator=accelerator, tokenizer=tok, device=device, use_accelerate=use_accelerate
        )
    elif method_key == "grpo":
        trainer = GRPOTrainer(
            config=config, model=model, accelerator=accelerator, tokenizer=tok, device=device, use_accelerate=use_accelerate
        )
    else:
        raise ValueError(f"Unknown RL method: {method}. Use 'dpo' or 'grpo'.")

    if state_dict is not None:
        trainer.model = trainer.build_model()
        trainer.model.load_state_dict(state_dict)
        logger.info(f"Loaded pretrained weights from {pretrained_path}")

    if preference_data_file:
        dataset = PreferenceDataset(
            data_path=preference_data_file, tokenizer=trainer.tokenizer, max_length=config.context_length
        )
        trainer.train_loader = DataLoader(
            dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers,
            pin_memory=trainer.device.type == "cuda"
        )
        logger.info(f"Created RL dataloader with {len(dataset)} samples")
    return trainer
