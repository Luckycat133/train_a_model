"""Experimental supervised fine-tuning on the single-process CPU path."""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass, replace
from functools import partial
import os
from pathlib import Path
import tempfile
from typing import Any, Dict, List, Optional, Tuple, Union

try:
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, Dataset
except Exception:  # pragma: no cover
    torch = None
    nn = None
    DataLoader = object  # type: ignore[assignment,misc]
    Dataset = object  # type: ignore[assignment,misc]

from src.data.records import read_training_samples
from src.logger import get_logger
from src.model import SimpleTransformer
from src.training.runtime import (
    attach_mla_metadata, load_classical_tokenizer, load_pretrained_checkpoint, top_p_sample_next_token
)
from .base_trainer import BaseTrainer, TrainingConfig

logger = get_logger("LingmaoMoyun.SFT")


def _instruction_prompt(template: str, instruction: str, input_text: str) -> str:
    return template.format(instruction=instruction, input=input_text or "N/A")


def _response_prefix(prompt: str, response_template: str) -> str:
    return prompt + response_template


def _special_id(tokenizer: Any, modern: str, legacy: str) -> int:
    vocab = tokenizer.token_to_id
    if modern in vocab:
        return vocab[modern]
    if legacy in vocab:
        return vocab[legacy]
    raise ValueError(f"SFT tokenizer missing {modern} or {legacy}")


CLASSICAL_SFT_TASKS: Tuple[str, ...] = ("chat", "compose_poem", "revise_poem", "classical_writing")

_TASK_LABELS: Dict[str, str] = {
    "chat": "古典對話",
    "compose_poem": "作詩",
    "revise_poem": "改詩",
    "classical_writing": "文言寫作",
}


def format_classical_sft_prompt(
    messages: List[Dict[str, str]],
    task: Optional[str] = None,
    max_prompt_chars: Optional[int] = None,
) -> str:
    """Pure-Python prompt formatter for Classical Chinese SFT.

    Preserves the system message and the latest user turn (including draft poem
    lines for ``revise_poem``) by trimming middle conversation turns first.
    """
    if task is not None and task not in CLASSICAL_SFT_TASKS:
        raise ValueError(f"Unsupported Classical SFT task: {task!r}")

    system_parts: List[str] = []
    turns: List[Tuple[str, str]] = []
    for msg in messages:
        role = msg.get("role", "user")
        content = str(msg.get("content", ""))
        if role == "system":
            if content:
                system_parts.append(content)
        else:
            turns.append((role, content))

    header = ""
    if task is not None:
        header += f"### 任務：{_TASK_LABELS[task]}\n\n"
    if system_parts:
        header += "### 系統：\n" + "\n".join(system_parts) + "\n\n"

    footer = "### 助手：\n"

    if not turns:
        formatted_turns = ""
    else:
        last_role, last_content = turns[-1]
        last_block = f"### {last_role}：{last_content}\n\n"
        middle_turns = turns[:-1]

        if max_prompt_chars is None:
            middle_text = "".join(f"### {r}：{c}\n\n" for r, c in middle_turns)
            formatted_turns = middle_text + last_block
        else:
            budget = max_prompt_chars - len(header) - len(footer)
            if budget <= 0:
                formatted_turns = last_block
            elif len(last_block) >= budget:
                # Keep the tail of the latest user turn (draft poem lines) if over budget.
                formatted_turns = last_block[-budget:]
            else:
                remaining = budget - len(last_block)
                kept_middle: List[str] = []
                for r, c in reversed(middle_turns):
                    block = f"### {r}：{c}\n\n"
                    if len(block) <= remaining:
                        kept_middle.append(block)
                        remaining -= len(block)
                    else:
                        break
                kept_middle.reverse()
                formatted_turns = "".join(kept_middle) + last_block

    prompt = header + formatted_turns + footer
    if max_prompt_chars is not None and max_prompt_chars > 0 and len(prompt) > max_prompt_chars:
        if len(header) + len(footer) < max_prompt_chars:
            # Trim from the start of formatted_turns (middle turns) while preserving footer.
            overflow = len(prompt) - max_prompt_chars
            trimmed_turns = formatted_turns[overflow:]
            prompt = header + trimmed_turns + footer
        else:
            prompt = prompt[-max_prompt_chars:]
    return prompt


def resolve_sft_device(device: Optional[Union[str, Any]] = None) -> Any:
    """Resolve SFT device specification ("cpu", "cuda", "cuda:N", "auto", or torch.device)."""
    if torch is None:
        if device is None or device == "cpu":
            return "cpu"
        if device == "auto":
            return "cpu"
        if isinstance(device, str) and (device == "cuda" or device.startswith("cuda:")):
            return device
        raise ValueError(f"Unsupported SFT device: {device!r}")

    if device is None:
        return torch.device("cpu")
    if isinstance(device, torch.device):
        dev = device
    elif isinstance(device, str):
        normalized = device.strip().lower()
        if normalized == "auto":
            dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        elif normalized == "cpu" or normalized == "cuda" or normalized.startswith("cuda:"):
            dev = torch.device(normalized)
        else:
            raise ValueError(f"Unsupported SFT device: {device!r}")
    else:
        raise ValueError(f"Unsupported SFT device: {device!r}")

    if dev.type not in {"cpu", "cuda"}:
        raise ValueError(f"Unsupported SFT device: {device!r}")
    return dev


@dataclass
class SFTConfig(TrainingConfig):
    """Configuration for Classical Chinese and instruction supervised fine-tuning."""

    accumulation_steps: int = 1
    response_loss_only: bool = True
    mask_prompt_tokens: bool = True
    max_prompt_length: int = 512
    max_response_length: int = 512
    truncate_response: bool = True
    train_file: Optional[str] = None
    test_file: Optional[str] = None
    tokenizer_path: str = "tokenizer.json"
    ignore_token_id: int = -100
    sample_weights: Optional[Dict[str, float]] = None
    response_template: str = "\n\n### Response:\n"
    prompt_template: str = "### Instruction:\n{instruction}\n\n### Input:\n{input}\n\n"
    use_amp: bool = False
    amp_dtype: str = "float16"
    use_gradient_checkpointing: bool = False


class InstructionResponseDataset(Dataset):
    """Instruction-response dataset supporting OpenAI chat, Alpaca instruction, and prompt/completion rows."""

    def __init__(
        self,
        data_path: str,
        tokenizer: Any,
        max_length: int = 1024,
        max_prompt_length: int = 512,
        max_response_length: int = 512,
        truncate_response: bool = True,
        response_template: str = "\n\n### Response:\n",
        prompt_template: str = "### Instruction:\n{instruction}\n\n### Input:\n{input}\n\n",
        ignore_token_id: int = -100,
    ):
        self.tokenizer = tokenizer
        self.pad_id = _special_id(tokenizer, "<pad>", "[PAD]")
        self.eos_id = _special_id(tokenizer, "<eos>", "[SEP]")
        if max_length < 3 or min(max_prompt_length, max_response_length) < 1:
            raise ValueError("SFT needs context for a prompt, an answer and EOS")
        self.max_length = max_length
        self.max_prompt_length = max_prompt_length
        self.max_response_length = max_response_length
        self.truncate_response = truncate_response
        self.response_template = response_template
        self.prompt_template = prompt_template
        self.ignore_token_id = ignore_token_id

        self.samples = read_training_samples(data_path, self._parse_item, logger.warning)
        if not self.samples:
            raise ValueError("SFT dataset has no supported prompt/response samples")
        logger.info(f"Loaded {len(self.samples)} instruction-response samples")

    def _parse_item(self, item: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        if "messages" in item:
            return self._parse_chat_format(item)
        if "instruction" in item and "output" in item:
            prompt = _instruction_prompt(self.prompt_template, item.get("instruction", ""), item.get("input", ""))
            return {"prompt": prompt, "response": item.get("output", ""), "prompt_ids": None, "response_ids": None}
        if "prompt" in item and "completion" in item:
            return {"prompt": item.get("prompt", ""), "response": item.get("completion", ""), "prompt_ids": None, "response_ids": None}
        logger.warning(f"Unknown data format: {list(item.keys())}")
        return None

    @staticmethod
    def _parse_chat_format(item: Dict[str, Any]) -> Dict[str, Any]:
        messages = item["messages"]
        if not messages or messages[-1].get("role") != "assistant":
            raise ValueError("SFT chat must end with the assistant response being supervised")
        if any(
            msg.get("role") not in {"system", "user", "assistant"} or not isinstance(msg.get("content"), str)
            for msg in messages
        ):
            raise ValueError("SFT chat only supports textual system, user and assistant messages")
        prompt = "".join(f"### {msg['role']}: {msg['content']}\n\n" for msg in messages[:-1])
        return {"prompt": prompt, "response": messages[-1]["content"], "prompt_ids": None, "response_ids": None}

    def _tokenize_sample(self, sample: Dict[str, Any]) -> Dict[str, Any]:
        if sample["prompt_ids"] is not None:
            return sample
        prompt = self.tokenizer.encode(_response_prefix(sample["prompt"], self.response_template))
        response = self.tokenizer.encode(sample["response"])
        if not sample["response"].strip() or not prompt or not response:
            raise ValueError("SFT sample must have a prompt and nonempty response")
        answer_limit = min(self.max_response_length, self.max_length - 2)
        if not self.truncate_response and len(response) > answer_limit:
            raise ValueError("SFT response exceeds the available token budget")
        response = response[:answer_limit] + [self.eos_id]
        prompt_budget = min(self.max_prompt_length, self.max_length - len(response))
        sample["prompt_ids"] = prompt[-prompt_budget:]
        sample["response_ids"] = response
        return sample

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        sample = self._tokenize_sample(self.samples[idx])
        prompt_ids, response_ids = sample["prompt_ids"], sample["response_ids"]
        input_ids = prompt_ids + response_ids
        labels = [self.ignore_token_id] * len(prompt_ids) + response_ids
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
            "attention_mask": torch.tensor([1] * len(input_ids), dtype=torch.long),
            "prompt_length": len(prompt_ids),
        }


def _collate_sft(samples, *, pad_id: int, ignore_id: int):
    return {
        key: torch.nn.utils.rnn.pad_sequence(
            [sample[key] for sample in samples], batch_first=True, padding_value=value
        )
        for key, value in (("input_ids", pad_id), ("labels", ignore_id), ("attention_mask", 0))
    }


class SFTTrainer(BaseTrainer):
    """Single-process CPU supervised fine-tuning trainer with explicit pretrained-checkpoint reload."""

    def __init__(
        self, config: Optional[SFTConfig] = None, model: Optional[nn.Module] = None,
        train_loader: Optional[DataLoader] = None, eval_loader: Optional[DataLoader] = None,
        accelerator: Optional[Any] = None, tokenizer: Optional[Any] = None,
        device: Optional[Union[str, Any]] = None
    ):
        if config is None:
            config = SFTConfig()
        if accelerator is not None:
            raise NotImplementedError("Experimental SFT supports only single-process execution without Accelerate")
        if type(config.accumulation_steps) is not int or config.accumulation_steps < 1:
            raise ValueError("accumulation_steps must be a positive integer")
        if not (config.response_loss_only and config.mask_prompt_tokens):
            raise ValueError("Experimental SFT supervises response tokens only")
        if config.mode != "modern" or config.use_sliding_window or config.compile_model:
            raise ValueError("Experimental SFT requires eager modern attention without sliding window or compile")
        resolved_device = resolve_sft_device(device)
        if model is not None:
            self._prepare_model(model)
            if config.use_gradient_checkpointing and hasattr(model, "enable_gradient_checkpointing"):
                model.enable_gradient_checkpointing()
        super().__init__(
            config=config, model=model, train_loader=train_loader, eval_loader=eval_loader, device=resolved_device,
            use_accelerate=False
        )
        self.global_step = 0
        self.tokenizer = tokenizer
        self.ignore_token_id = config.ignore_token_id
        amp_dtype_name = str(getattr(config, "amp_dtype", "float16")).lower()
        if amp_dtype_name not in ("float16", "bfloat16"):
            raise ValueError(f"Unsupported amp_dtype: {config.amp_dtype!r}")
        if amp_dtype_name == "bfloat16":
            self._amp_dtype = torch.bfloat16 if torch is not None else None
        else:
            self._amp_dtype = torch.float16 if torch is not None else None
        is_cuda = torch is not None and getattr(self.device, "type", str(self.device)).startswith("cuda")
        self._amp_enabled = bool(getattr(config, "use_amp", False) and is_cuda)
        if self._amp_enabled and amp_dtype_name == "float16":
            self.scaler = torch.amp.GradScaler("cuda", enabled=True)
        else:
            self.scaler = None

    @staticmethod
    def _prepare_model(model: nn.Module) -> nn.Module:
        if not isinstance(model, SimpleTransformer) or model.mode != "modern":
            raise ValueError("Experimental SFT requires a modern SimpleTransformer")
        for block in model.transformer_blocks:
            if block.attention.use_sliding_window:
                raise ValueError("Sliding-window attention is not validated for SFT")
            if hasattr(block.attention, "use_flash_attention"):
                block.attention.use_flash_attention = False
        return model

    def _ensure_tokenizer(self, *, strict_exists: bool = False) -> Any:
        if self.tokenizer is not None:
            return self.tokenizer
        if strict_exists and not os.path.exists(self.config.tokenizer_path):
            raise RuntimeError("Tokenizer required for SFT")
        try:
            self.tokenizer = load_classical_tokenizer(self.config.tokenizer_path)
        except Exception as exc:
            if strict_exists:
                logger.warning(f"Failed to load tokenizer: {exc}")
                raise RuntimeError("Tokenizer required for SFT") from exc
            raise
        return self.tokenizer

    def build_model(self) -> nn.Module:
        if self.model is not None:
            return self.model
        tok = self._ensure_tokenizer()
        arch = self.config.architecture_config(vocab_size=len(tok.token_to_id), use_sliding_window=False)
        model = SimpleTransformer.from_config(arch)
        logger.info(f"SFT model built with {sum(p.numel() for p in model.parameters()):,} parameters")
        return self._prepare_model(model)

    def fit(self) -> nn.Module:
        if self.model is None:
            raise ValueError("SFT needs an explicitly loaded pretrained model")
        return super().fit()

    def compute_loss(
        self, batch: Dict[str, torch.Tensor], **kwargs
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        input_ids = batch["input_ids"]
        labels = batch["labels"]
        mask = batch["attention_mask"][:, None, None, :] == 0
        additive = torch.zeros(mask.shape, device=input_ids.device, dtype=torch.float32).masked_fill(mask, float("-inf"))
        outputs = self.model(input_ids, attention_mask=additive)
        outputs, labels = outputs[:, :-1], labels[:, 1:]

        if self.criterion is None:
            self.criterion = nn.CrossEntropyLoss(ignore_index=self.ignore_token_id)

        logits_flat = outputs.reshape(-1, outputs.size(-1))
        labels_flat = labels.reshape(-1)
        valid_mask = labels_flat != self.ignore_token_id
        if not valid_mask.any():
            raise ValueError("SFT batch has no supervised next tokens")

        loss = self.criterion(logits_flat, labels_flat)
        with torch.no_grad():
            preds = logits_flat.argmax(dim=-1)
            accuracy = (preds[valid_mask] == labels_flat[valid_mask]).float().mean().item()
            num_tokens = valid_mask.sum().item()
        return loss, {"loss": loss.item(), "accuracy": accuracy, "num_tokens": num_tokens}

    def _get_extra_checkpoint_state(self) -> Dict[str, Any]:
        return attach_mla_metadata(
            {"trainer_type": "sft", "ignore_token_id": self.ignore_token_id}, self.model
        )

    def train_epoch(self, dataloader: Any, epoch: int = 0) -> Dict[str, float]:
        if self.model is None:
            raise RuntimeError("Model not initialized")
        if self.optimizer is None:
            raise RuntimeError("Optimizer not initialized")

        self.model.train()
        accum_steps = max(1, int(getattr(self.config, "accumulation_steps", 1)))
        total_loss = 0.0
        total_acc = 0.0
        total_tokens = 0.0
        step_count = 0
        micro_in_window = 0

        self.optimizer.zero_grad(set_to_none=True)

        batches = list(dataloader) if not hasattr(dataloader, "__len__") else dataloader
        num_batches = len(batches) if hasattr(batches, "__len__") else None

        for idx, batch in enumerate(batches):
            prepared_batch = {
                k: v.to(self.device) if hasattr(v, "to") else v
                for k, v in batch.items()
            }
            autocast_ctx = (
                torch.amp.autocast(self.device.type, dtype=self._amp_dtype, enabled=True)
                if self._amp_enabled and torch is not None
                else nullcontext()
            )
            with autocast_ctx:
                loss, metrics = self.compute_loss(prepared_batch)

            scaled_loss = loss / accum_steps
            if self.scaler is not None:
                self.scaler.scale(scaled_loss).backward()
            else:
                scaled_loss.backward()

            micro_in_window += 1
            is_last = (num_batches is not None and idx + 1 == num_batches)
            if micro_in_window >= accum_steps or is_last:
                if getattr(self.config, "max_grad_norm", 0) and self.config.max_grad_norm > 0:
                    if self.scaler is not None:
                        self.scaler.unscale_(self.optimizer)
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.max_grad_norm)

                if self.scaler is not None:
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                else:
                    self.optimizer.step()

                if self.scheduler is not None:
                    self.scheduler.step()

                self.optimizer.zero_grad(set_to_none=True)
                self.global_step += 1
                micro_in_window = 0

            total_loss += float(metrics.get("loss", loss.item()))
            total_acc += float(metrics.get("accuracy", 0.0))
            total_tokens += float(metrics.get("num_tokens", 0.0))
            step_count += 1

        if micro_in_window > 0:
            if getattr(self.config, "max_grad_norm", 0) and self.config.max_grad_norm > 0:
                if self.scaler is not None:
                    self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.max_grad_norm)
            if self.scaler is not None:
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                self.optimizer.step()
            if self.scheduler is not None:
                self.scheduler.step()
            self.optimizer.zero_grad(set_to_none=True)
            self.global_step += 1

        denom = max(1, step_count)
        avg_loss = total_loss / denom
        return {
            "epoch": float(epoch),
            "loss": avg_loss,
            "train_loss": avg_loss,
            "accuracy": total_acc / denom,
            "num_tokens": total_tokens,
            "step": self.global_step,
        }

    def save_sft_checkpoint(
        self, path: Union[str, Path], step: int, epoch: int, metadata: Optional[Dict[str, Any]] = None,
    ) -> Path:
        if torch is None:
            raise RuntimeError("PyTorch is required to save SFT checkpoints")
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)

        payload: Dict[str, Any] = {
            "step": int(step),
            "epoch": int(epoch),
            "metadata": metadata or {},
            "model_state_dict": self.model.state_dict() if self.model is not None else {},
            "optimizer_state_dict": self.optimizer.state_dict() if self.optimizer is not None else None,
            "scheduler_state_dict": self.scheduler.state_dict() if self.scheduler is not None else None,
            "scaler_state_dict": self.scaler.state_dict() if self.scaler is not None else None,
            "extra": self._get_extra_checkpoint_state(),
        }

        fd, tmp_name = tempfile.mkstemp(prefix=".sft_ckpt_", suffix=".tmp", dir=str(target.parent))
        os.close(fd)
        tmp_path = Path(tmp_name)
        try:
            torch.save(payload, str(tmp_path))
            os.replace(str(tmp_path), str(target))
        except Exception:
            if tmp_path.exists():
                try:
                    tmp_path.unlink()
                except OSError:
                    pass
            raise
        return target

    def load_sft_checkpoint(self, path: Union[str, Path], map_location: Optional[Any] = None) -> Dict[str, Any]:
        if torch is None:
            raise RuntimeError("PyTorch is required to load SFT checkpoints")
        target = Path(path)
        loc = map_location if map_location is not None else self.device
        payload = torch.load(str(target), map_location=loc, weights_only=True)

        if self.model is not None and payload.get("model_state_dict") is not None:
            self.model.load_state_dict(payload["model_state_dict"])
        if self.optimizer is not None and payload.get("optimizer_state_dict") is not None:
            self.optimizer.load_state_dict(payload["optimizer_state_dict"])
        if self.scheduler is not None and payload.get("scheduler_state_dict") is not None:
            self.scheduler.load_state_dict(payload["scheduler_state_dict"])
        if self.scaler is not None and payload.get("scaler_state_dict") is not None:
            self.scaler.load_state_dict(payload["scaler_state_dict"])

        return {
            "step": payload.get("step", 0),
            "epoch": payload.get("epoch", 0),
            "metadata": payload.get("metadata", {}),
        }

    def _make_loader(self, data_path: str, *, batch_size: int, num_workers: int, shuffle: bool) -> Tuple[InstructionResponseDataset, DataLoader]:
        ds = InstructionResponseDataset(
            data_path=data_path, tokenizer=self.tokenizer, max_length=self.config.context_length,
            max_prompt_length=self.config.max_prompt_length,
            max_response_length=self.config.max_response_length,
            truncate_response=self.config.truncate_response,
            response_template=self.config.response_template, prompt_template=self.config.prompt_template,
            ignore_token_id=self.config.ignore_token_id
        )
        loader = DataLoader(
            ds, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers, pin_memory=False,
            collate_fn=partial(_collate_sft, pad_id=ds.pad_id, ignore_id=self.ignore_token_id)
        )
        return ds, loader

    def create_dataloaders(
        self, train_file: str, test_file: Optional[str] = None, batch_size: Optional[int] = None,
        num_workers: int = 0
    ) -> Tuple[DataLoader, Optional[DataLoader]]:
        effective_bs = self.config.batch_size if batch_size is None else batch_size
        self._ensure_tokenizer(strict_exists=True)

        train_ds, train_loader = self._make_loader(
            train_file, batch_size=effective_bs, num_workers=num_workers, shuffle=True
        )
        eval_loader = None
        if test_file:
            eval_ds, eval_loader = self._make_loader(
                test_file, batch_size=effective_bs, num_workers=num_workers, shuffle=False
            )
            logger.info(f"Eval dataloader: {len(eval_ds)} samples")
        logger.info(f"Train dataloader: {len(train_ds)} samples")
        return train_loader, eval_loader

    @classmethod
    def from_pretrained(
        cls, pretrained_path: str, config: Optional[SFTConfig] = None, accelerator: Optional[Any] = None
    ) -> "SFTTrainer":
        if config is None:
            config = SFTConfig()
        state_dict, mla_cfg, _ = load_pretrained_checkpoint(
            pretrained_path, current_use_mla=config.use_mla, current_latent_dim=config.mla_latent_dim,
            current_num_latent_heads=config.mla_num_latent_heads, map_location="cpu"
        )
        if mla_cfg is not None:
            config = replace(config, **mla_cfg)

        trainer = cls(config=config, accelerator=accelerator)
        model = trainer.build_model()
        model.load_state_dict(state_dict)
        trainer.model = model
        logger.info(f"Loaded pretrained model from {pretrained_path}")
        return trainer

    def generate_response(
        self, instruction: str, input_text: Optional[str] = None, max_new_tokens: int = 256,
        temperature: float = 0.7, top_p: float = 0.9
    ) -> str:
        if self.model is None or self.tokenizer is None:
            raise RuntimeError("Model and tokenizer must be initialized")
        if max_new_tokens < 0 or temperature <= 0 or not 0 < top_p <= 1:
            raise ValueError("Invalid generation token budget, temperature, or top_p")
        if max_new_tokens == 0:
            return ""

        context = min(self.config.context_length, self.model.max_len)
        prompt = _response_prefix(
            _instruction_prompt(self.config.prompt_template, instruction, input_text), self.config.response_template
        )
        input_ids = self.tokenizer.encode(prompt)[-min(self.config.max_prompt_length, context) :]
        eos_id = _special_id(self.tokenizer, "<eos>", "[SEP]")
        generated: List[int] = []

        was_training = self.model.training
        self.model.eval()
        try:
            with torch.no_grad():
                for _ in range(max_new_tokens):
                    token_ids = (input_ids + generated)[-context:]
                    batch = torch.tensor([token_ids], dtype=torch.long, device=self.device)
                    token = top_p_sample_next_token(
                        self.model(batch)[0, -1], temperature=temperature, top_p=top_p
                    )
                    if token == eos_id:
                        break
                    generated.append(token)
        finally:
            self.model.train(was_training)
        return self.tokenizer.decode(generated)


def create_sft_trainer(
    train_file: str, pretrained_path: Optional[str] = None, test_file: Optional[str] = None,
    model_save_dir: str = "model_weights/sft", tokenizer_path: str = "tokenizer.json",
    context_length: int = 1024, batch_size: int = 4, learning_rate: float = 1e-5, epochs: int = 3,
    accumulation_steps: int = 1, max_grad_norm: float = 1.0, weight_decay: float = 0.01,
    checkpoint_every: int = 1, response_loss_only: bool = True, accelerator: Optional[Any] = None,
    num_workers: int = 0, **kwargs
) -> SFTTrainer:
    config = SFTConfig(
        train_file=train_file, test_file=test_file, model_save_dir=model_save_dir, tokenizer_path=tokenizer_path,
        context_length=context_length, batch_size=batch_size, learning_rate=learning_rate, epochs=epochs,
        accumulation_steps=accumulation_steps, max_grad_norm=max_grad_norm, weight_decay=weight_decay,
        checkpoint_every=checkpoint_every, response_loss_only=response_loss_only
    )
    for key, value in kwargs.items():
        if hasattr(config, key):
            setattr(config, key, value)

    if pretrained_path:
        trainer = SFTTrainer.from_pretrained(pretrained_path, config=config, accelerator=accelerator)
    else:
        trainer = SFTTrainer(config=config, accelerator=accelerator)

    if train_file:
        trainer.train_loader, trainer.eval_loader = trainer.create_dataloaders(
            train_file=train_file, test_file=test_file, num_workers=num_workers
        )
    return trainer
