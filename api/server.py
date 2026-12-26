import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from contextlib import asynccontextmanager
from pathlib import Path
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from typing import List, Optional, Union
import logging
import torch
import uvicorn
import json
import threading
import asyncio
from typing import Iterator

logger = logging.getLogger(__name__)

model = None
tokenizer = None
device = "cpu"
_state_lock = threading.Lock()


class GenerateRequest(BaseModel):
    """生成请求模型"""
    prompt: Union[str, List[str]] = Field(..., description="输入提示文本或文本列表")
    max_length: Optional[int] = Field(100, description="最大生成长度")
    max_new_tokens: Optional[int] = Field(None, description="最大新生成 token 数")
    temperature: Optional[float] = Field(0.7, description="温度参数，控制随机性")
    top_k: Optional[int] = Field(50, description="Top-K 采样参数")
    top_p: Optional[float] = Field(0.9, description="Top-P (nucleus) 采样参数")
    repetition_penalty: Optional[float] = Field(1.0, description="重复惩罚参数")
    stream: Optional[bool] = Field(False, description="是否使用流式输出")


class GenerateResponse(BaseModel):
    """生成响应模型"""
    prompt: Union[str, List[str]]
    text: str
    success: bool = True


class BatchGenerateResponse(BaseModel):
    """批量生成响应模型"""
    results: List[GenerateResponse]

MAX_PROMPT_CHARS = 16384
MAX_BATCH_PROMPTS = 32


def _is_bool(val: object) -> bool:
    return isinstance(val, bool)


def validate_generation_params(
    prompt: Union[str, List[str]],
    max_length: Optional[int] = 100,
    max_new_tokens: Optional[int] = None,
    temperature: Optional[float] = 0.7,
    top_k: Optional[int] = 50,
    top_p: Optional[float] = 0.9,
    repetition_penalty: Optional[float] = 1.0,
) -> None:
    """Validate generation request bounds without requiring FastAPI runtime."""
    if isinstance(prompt, str):
        if not prompt.strip():
            raise ValueError("prompt must be non-empty")
        if len(prompt) > MAX_PROMPT_CHARS:
            raise ValueError(f"prompt exceeds maximum length of {MAX_PROMPT_CHARS} characters")
    elif isinstance(prompt, list):
        if not (1 <= len(prompt) <= MAX_BATCH_PROMPTS):
            raise ValueError(f"prompt batch size must be between 1 and {MAX_BATCH_PROMPTS}")
        for item in prompt:
            if not isinstance(item, str) or not item.strip():
                raise ValueError("each prompt in batch must be a non-empty string")
            if len(item) > MAX_PROMPT_CHARS:
                raise ValueError(f"prompt item exceeds maximum length of {MAX_PROMPT_CHARS} characters")
    else:
        raise ValueError("prompt must be a string or list of strings")

    if max_length is not None:
        if _is_bool(max_length) or not (1 <= max_length <= 4096):
            raise ValueError("max_length must be between 1 and 4096")
    if max_new_tokens is not None:
        if _is_bool(max_new_tokens) or not (1 <= max_new_tokens <= 2048):
            raise ValueError("max_new_tokens must be between 1 and 2048")
    if temperature is None or _is_bool(temperature) or not (0.0 < temperature <= 5.0):
        raise ValueError("temperature must be greater than 0.0 and at most 5.0")
    if top_k is None or _is_bool(top_k) or not (0 <= top_k <= 1000):
        raise ValueError("top_k must be between 0 and 1000")
    if top_p is None or _is_bool(top_p) or not (0.0 < top_p <= 1.0):
        raise ValueError("top_p must be greater than 0.0 and at most 1.0")
    if repetition_penalty is None or _is_bool(repetition_penalty) or not (0.0 < repetition_penalty <= 10.0):
        raise ValueError("repetition_penalty must be greater than 0.0 and at most 10.0")


def _get_runtime_state():
    """Return a consistent snapshot of loaded model, tokenizer, and device."""
    with _state_lock:
        return model, tokenizer, device


def _parse_port(raw_port: Optional[str], default: int = 8000) -> int:
    """Validate PORT env var within 1..65535; raise ValueError on invalid values."""
    if raw_port is None or not str(raw_port).strip():
        return default
    text = str(raw_port).strip()
    try:
        port = int(text)
    except ValueError as exc:
        raise ValueError(f"Invalid PORT value {raw_port!r}: must be an integer between 1 and 65535") from exc
    if isinstance(raw_port, bool) or not (1 <= port <= 65535):
        raise ValueError(f"Invalid PORT value {raw_port!r}: must be between 1 and 65535")
    return port


def iter_sse_events(text_stream: Iterator[str]) -> Iterator[str]:
    """Wrap an inference text stream into sanitized SSE frames."""
    try:
        for text in text_stream:
            yield f"data: {json.dumps({'text': text}, ensure_ascii=False)}\n\n"
    except Exception:
        logger.exception("Inference failed in /generate/stream")
        yield (
            "event: error\n"
            f"data: {json.dumps({'error': 'Internal inference error', 'done': True}, ensure_ascii=False)}\n\n"
        )

from scripts.generate import (
    load_model,
    load_tokenizer,
    GenerationConfig,
    generate_text,
    generate_stream,
    setup_logger
)

@asynccontextmanager
async def lifespan(app: FastAPI):
    """应用生命周期管理：启动时加载模型"""
    global model, tokenizer, device

    setup_logger()

    target_device = "cuda" if torch.cuda.is_available() else "cpu"

    repo_root = Path(__file__).resolve().parent.parent
    tokenizer_env = os.getenv("TOKENIZER_PATH")
    if tokenizer_env:
        tokenizer_candidate = Path(tokenizer_env)
        if not tokenizer_candidate.is_absolute():
            tokenizer_path = str((repo_root / tokenizer_candidate) if not tokenizer_candidate.exists() and (repo_root / tokenizer_candidate).exists() else tokenizer_candidate)
        else:
            tokenizer_path = str(tokenizer_candidate)
    else:
        default_tokenizer = repo_root / "tokenizer.json"
        tokenizer_path = str(default_tokenizer if default_tokenizer.exists() else Path("tokenizer.json"))

    if not os.path.exists(tokenizer_path):
        raise FileNotFoundError(f"分词器文件不存在: {tokenizer_path}")

    model_path_env = os.getenv("MODEL_PATH")
    if model_path_env:
        model_candidate = Path(model_path_env)
        if model_candidate.is_absolute():
            model_path = str(model_candidate)
        elif model_candidate.exists():
            model_path = str(model_candidate.resolve())
        else:
            model_path = str((repo_root / model_candidate).resolve())
    else:
        default_model = repo_root / "model_weights/lingmao_moyun_best.pt"
        model_path = str(default_model if default_model.exists() else Path("model_weights/lingmao_moyun_best.pt"))

    loaded_tokenizer = load_tokenizer(tokenizer_path)
    if loaded_tokenizer is None:
        raise RuntimeError("无法加载分词器")

    loaded_model = load_model(model_path, device=target_device)
    if loaded_model is None:
        raise RuntimeError("无法加载模型")

    with _state_lock:
        tokenizer = loaded_tokenizer
        model = loaded_model
        device = target_device

    print(f"模型已加载到设备: {target_device}")
    try:
        yield
    finally:
        with _state_lock:
            model = None
            tokenizer = None


app = FastAPI(
    title="Lingmao Moyun Inference API",
    description="灵猫模型推理 API - 支持文本生成和流式输出",
    version="1.0.0",
    lifespan=lifespan,
)


async def startup_event() -> None:
    """FastAPI startup hook compatibility wrapper for lifespan model loading."""
    async with lifespan(app):
        return


@app.get("/")
async def root():
    """根路径"""
    with _state_lock:
        current_device = device
    return {
        "message": "Lingmao Moyun Inference API",
        "version": "1.0.0",
        "device": current_device,
        "status": "running"
    }


@app.get("/health")
async def health_check():
    """健康检查"""
    with _state_lock:
        model_loaded = model is not None
        tokenizer_loaded = tokenizer is not None
    return {
        "status": "healthy",
        "model_loaded": model_loaded,
        "tokenizer_loaded": tokenizer_loaded
    }


@app.post("/generate", response_model=Union[GenerateResponse, BatchGenerateResponse])
async def generate(request: GenerateRequest):
    """生成文本接口

    支持单条和批量生成，不使用流式输出时使用此接口。
    """
    current_model, current_tokenizer, current_device = _get_runtime_state()
    if current_model is None or current_tokenizer is None:
        raise HTTPException(status_code=500, detail="模型未加载")

    if request.stream:
        raise HTTPException(status_code=400, detail="流式输出请使用 /generate/stream 接口")

    try:
        validate_generation_params(
            prompt=request.prompt,
            max_length=request.max_length,
            max_new_tokens=request.max_new_tokens,
            temperature=request.temperature,
            top_k=request.top_k,
            top_p=request.top_p,
            repetition_penalty=request.repetition_penalty,
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    try:
        config = GenerationConfig(
            max_length=request.max_length,
            max_new_tokens=request.max_new_tokens,
            temperature=request.temperature,
            top_k=request.top_k,
            top_p=request.top_p,
            repetition_penalty=request.repetition_penalty,
            eos_token_id=current_tokenizer.eos_token_id
        )

        result = await asyncio.to_thread(
            generate_text,
            current_model,
            current_tokenizer,
            request.prompt,
            config,
            current_device,
        )

        if isinstance(result, str):
            return GenerateResponse(prompt=request.prompt, text=result)
        else:
            results = []
            for p, t in zip(request.prompt, result):
                results.append(GenerateResponse(prompt=p, text=t))
            return BatchGenerateResponse(results=results)

    except HTTPException:
        raise
    except Exception:
        logger.exception("Inference failed in /generate")
        raise HTTPException(status_code=500, detail="Internal inference error")


@app.post("/generate/stream")
async def generate_stream_endpoint(request: GenerateRequest):
    """流式生成文本接口
    
    使用 Server-Sent Events (SSE) 格式返回逐步生成的文本。
    """
    current_model, current_tokenizer, current_device = _get_runtime_state()
    if current_model is None or current_tokenizer is None:
        raise HTTPException(status_code=500, detail="模型未加载")

    if isinstance(request.prompt, list):
        raise HTTPException(status_code=400, detail="流式生成不支持批量输入")

    try:
        validate_generation_params(
            prompt=request.prompt,
            max_length=request.max_length,
            max_new_tokens=request.max_new_tokens,
            temperature=request.temperature,
            top_k=request.top_k,
            top_p=request.top_p,
            repetition_penalty=request.repetition_penalty,
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    try:
        config = GenerationConfig(
            max_length=request.max_length,
            max_new_tokens=request.max_new_tokens,
            temperature=request.temperature,
            top_k=request.top_k,
            top_p=request.top_p,
            repetition_penalty=request.repetition_penalty,
            eos_token_id=current_tokenizer.eos_token_id
        )

        async def stream_generator():
            yield f"data: {json.dumps({'prompt': request.prompt}, ensure_ascii=False)}\n\n"
            loop = asyncio.get_running_loop()
            queue: asyncio.Queue = asyncio.Queue()
            sentinel = object()

            def _worker() -> None:
                try:
                    for frame in iter_sse_events(
                        generate_stream(current_model, current_tokenizer, request.prompt, config, current_device)
                    ):
                        loop.call_soon_threadsafe(queue.put_nowait, frame)
                except Exception:
                    logger.exception("Stream worker failed in /generate/stream")
                    err_frame = (
                        "event: error\n"
                        f"data: {json.dumps({'error': 'Internal inference error', 'done': True}, ensure_ascii=False)}\n\n"
                    )
                    loop.call_soon_threadsafe(queue.put_nowait, err_frame)
                finally:
                    loop.call_soon_threadsafe(queue.put_nowait, sentinel)

            worker = threading.Thread(target=_worker, name="sse-generate-stream", daemon=True)
            worker.start()

            def _has_done_frame(frame: str) -> bool:
                for line in frame.splitlines():
                    if line.startswith("event:") and line.split(":", 1)[1].strip() == "done":
                        return True
                    if line.startswith("data:"):
                        payload = line.split(":", 1)[1].strip()
                        try:
                            parsed = json.loads(payload)
                            if isinstance(parsed, dict) and parsed.get("done") is True:
                                return True
                        except Exception:
                            continue
                return False

            saw_done = False
            try:
                while True:
                    item = await queue.get()
                    if item is sentinel:
                        break
                    if _has_done_frame(item):
                        saw_done = True
                    yield item
                if not saw_done:
                    yield f"event: done\ndata: {json.dumps({'done': True}, ensure_ascii=False)}\n\n"
            finally:
                worker.join(timeout=1.0)
        
        return StreamingResponse(
            stream_generator(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no"
            }
        )
    
    except HTTPException:
        raise
    except Exception:
        logger.exception("Inference failed in /generate/stream")
        raise HTTPException(status_code=500, detail="Internal inference error")


@app.get("/model/info")
async def model_info():
    """获取模型信息"""
    with _state_lock:
        current_tokenizer = tokenizer
        current_device = device
    if current_tokenizer is None:
        raise HTTPException(status_code=500, detail="分词器未加载")

    return {
        "vocab_size": len(current_tokenizer.token_to_id) if hasattr(current_tokenizer, 'token_to_id') else None,
        "unk_token": current_tokenizer.unk_token if hasattr(current_tokenizer, 'unk_token') else None,
        "eos_token": current_tokenizer.eos_token if hasattr(current_tokenizer, 'eos_token') else None,
        "device": current_device
    }


if __name__ == "__main__":
    uvicorn.run(
        "server:app",
        host=os.getenv("HOST", "127.0.0.1"),
        port=_parse_port(os.getenv("PORT")),
        log_level="info"
    )
