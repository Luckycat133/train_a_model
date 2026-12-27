from scripts.cleanup import PROJECT_ROOT, format_size, logger, organize_logs, validate_path
"""
灵猫墨韵系统清理脚本
用于定期清理大型临时文件、日志文件和不必要的数据文件，保持项目体积合理
同时提供日志管理、文件整理和空间分析功能
"""

import os
import shutil
from pathlib import Path
from datetime import datetime
import logging

# 项目根目录（绝对路径）

# 日志记录器（延迟初始化文件处理器，避免导入时创建目录或文件）
_logging_configured = False


def _ensure_logging_configured(log_dir_override=None) -> None:
    """按需配置日志目录、文件处理器与控制台处理器。"""
    global _logging_configured
    if _logging_configured:
        return
    log_dir = Path(log_dir_override) if log_dir_override is not None else (PROJECT_ROOT / "logs")
    log_dir.mkdir(exist_ok=True, parents=True)
    log_file = log_dir / f"cleanup_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"

    logger.setLevel(logging.INFO)
    file_handler = logging.FileHandler(log_file, encoding="utf-8")
    file_handler.setLevel(logging.INFO)
    file_handler.setFormatter(logging.Formatter("%(asctime)s - %(levelname)s - %(message)s", datefmt="%Y-%m-%d %H:%M:%S"))
    logger.addHandler(file_handler)

    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(console_handler)
    _logging_configured = True

# 共享排除目录集合
EXCLUDED_DIRS = {".git", "__pycache__", ".pytest_cache", ".mypy_cache", ".tox", "venv", ".venv", "node_modules"}

# 安全文件列表 - 这些文件/目录不会被删除
PROTECTED_FILES = {
    # 核心Python文件
    "train_model.py", "generate.py", "processor.py", "tokenizer.py", 
    # 核心配置和文档
    "config/config.yaml", "README.md", "DOCS.md", ".gitignore",
    # 关键目录（不会删除目录本身，但可能删除其中的文件）
    "docs", "changelog", "config", "processors", "scripts"
}

# 核心数据文件 - 默认不会删除，除非明确指定
CORE_DATA_FILES = {
    # 训练相关数据文件
    "dataset/train_data_train.jsonl", 
    "dataset/train_data_test.jsonl",
    "dataset/train_data_gen.jsonl",
    "tokenizer.json",
    # 其他重要数据文件
    "dataset/chapters.jsonl",  
    "dataset/poems.jsonl",
    "dataset/data.json",
    "dataset/metadata.json"
}

def is_safe_path(path: Path) -> bool:
    """验证路径是否安全，确保在项目根目录内"""
    try:
        # 解析为绝对路径
        abs_path = path.resolve()
        # 检查是否在项目根目录内
        return abs_path.is_relative_to(PROJECT_ROOT)
    except Exception:
        return False

def _is_protected_by_substring(path_str: str) -> bool:
    """Return True if any PROTECTED_FILES entry appears as a path component.

    Unlike a naive ``in`` check, this verifies that the protected name appears
    as a complete path segment (between slashes or at the start/end), which
    prevents e.g. ``mydocs`` from being falsely matched by ``docs``.
    """
    for protected in PROTECTED_FILES:
        # Exact match (e.g. "train_model.py")
        if path_str == protected:
            return True
        # Protected name preceded by "/" and followed by "/" or end (e.g. "/docs/")
        if f"/{protected}/" in path_str or path_str.endswith(f"/{protected}"):
            return True
        # Windows-style separators
        if f"\\{protected}\\" in path_str or path_str.endswith(f"\\{protected}"):
            return True
    return False


def is_safe_to_delete(file_path):
    """检查文件是否可以安全删除"""
    path = Path(file_path)
    # 首先检查路径是否安全
    if not is_safe_path(path):
        logger.warning(f"不安全的路径，拒绝删除: {file_path}")
        return False
    
    path_str = str(path.relative_to(PROJECT_ROOT))
    
    # 检查是否在保护列表中（安全的路径组件检查）
    if _is_protected_by_substring(path_str):
        return False
    
    # 检查是否为核心数据文件
    if path_str in CORE_DATA_FILES:
        return False
        
    # 安全检查：不删除python源文件，除非在__pycache__目录中
    if path_str.endswith('.py') and '__pycache__' not in path_str:
        return False
        
    # 不删除LICENSE文件
    if 'LICENSE' in path_str:
        return False
        
    return True

def safe_unlink(path: Path) -> None:
    """安全删除文件"""
    validated_path = validate_path(path)
    if is_safe_to_delete(validated_path):
        validated_path.unlink()
    else:
        raise ValueError(f"文件受保护或不安全，无法删除: {path}")

def safe_rmtree(path: Path) -> None:
    """安全删除目录树"""
    validated_path = validate_path(path)
    # 检查是否是受保护的目录
    path_str = str(validated_path.relative_to(PROJECT_ROOT))
    if _is_protected_by_substring(path_str):
        raise ValueError(f"目录受保护，无法删除: {path}")
    shutil.rmtree(validated_path)

def safe_rename(src: Path, dst: Path) -> None:
    """安全重命名/移动文件（防 TOCTOU 与目标覆盖）"""
    validated_src = validate_path(src)
    validated_dst = validate_path(dst)
    if validated_src.is_symlink() or not validated_src.is_file():
        raise ValueError(f"源文件不是常规文件或为符号链接: {src}")
    if validated_dst.exists() or validated_dst.is_symlink():
        raise FileExistsError(f"目标文件已存在，拒绝覆盖: {dst}")
    os.replace(validated_src, validated_dst)

def cleanup_temp_files(min_size_mb=100, dry_run=False, force=False):
    """清理临时文件"""
    temp_patterns = [
        "temp_corpus.txt",
        "**/temp_*.*",
        "**/*.tmp",
        "**/*.bak",
        "**/~*",
        "**/*_backup_*"
    ]
    
    cleaned_size = 0
    count = 0
    
    for pattern in temp_patterns:
        pattern_path = PROJECT_ROOT  # 从项目根目录开始
        # 将glob模式拆分成路径和文件模式
        if "/" in pattern:
            path_parts = pattern.split("/")
            pattern_str = path_parts[-1]
            pattern_path = PROJECT_ROOT / "/".join(path_parts[:-1])
        else:
            pattern_str = pattern
            
        for file in pattern_path.glob(pattern_str):
            if not file.is_file():
                continue
                
            # 安全检查
            if not is_safe_path(file):
                logger.warning(f"跳过不安全路径的文件: {file}")
                continue
                
            if not is_safe_to_delete(file) and not force:
                logger.warning(f"跳过保护文件: {file}")
                continue
                
            size = file.stat().st_size
            if size > min_size_mb * 1024 * 1024:  # 转换为字节
                logger.info(f"找到大型临时文件: {file} ({format_size(size)})")
                if not dry_run:
                    try:
                        safe_unlink(file)
                        logger.info(f"已删除: {file}")
                        cleaned_size += size
                        count += 1
                    except Exception as e:
                        logger.error(f"删除 {file} 时出错: {e}")
    
    return count, cleaned_size

def cleanup_large_logs(max_log_size_mb=50, log_keep_count=5, dry_run=False):
    """清理大型日志文件，只保留最近的几个"""
    logs_dir = validate_path(PROJECT_ROOT / "logs")
    if not logs_dir.exists():
        logger.info("日志目录不存在")
        return 0, 0
    
    cleaned_size = 0
    count = 0
    
    # 先整理日志文件
    organize_logs(dry_run)
    
    # 按子目录分组处理日志
    for subdir in logs_dir.glob("**/"):
        if not subdir.is_dir() or subdir.is_symlink():
            continue

        log_files = [p for p in subdir.glob("*.log") if not p.is_symlink() and p.is_file()]
        # 先处理大型日志
        for log_file in log_files:
            if not is_safe_path(log_file):
                continue
            try:
                st = log_file.lstat()
                if not os.path.isfile(log_file) or st.st_nlink != 1:
                    continue
                size = st.st_size
            except OSError:
                continue
            if size > max_log_size_mb * 1024 * 1024:
                logger.info(f"找到大型日志文件: {log_file} ({format_size(size)})")
                if not dry_run:
                    try:
                        safe_unlink(log_file)
                        logger.info(f"已删除: {log_file}")
                        cleaned_size += size
                        count += 1
                    except Exception as e:
                        logger.error(f"删除 {log_file} 时出错: {e}")

        # 然后只保留最近的几个日志文件
        remaining = [p for p in subdir.glob("*.log") if not p.is_symlink() and p.is_file()]
        if len(remaining) > log_keep_count:
            def _safe_mtime(p: Path) -> float:
                try:
                    return p.lstat().st_mtime
                except OSError:
                    return 0.0
            remaining.sort(key=_safe_mtime, reverse=True)
            for log_file in remaining[log_keep_count:]:
                if not is_safe_path(log_file):
                    continue
                try:
                    st = log_file.lstat()
                    size = st.st_size
                except OSError:
                    continue
                logger.info(f"删除旧日志文件: {log_file} ({format_size(size)})")
                if not dry_run:
                    try:
                        safe_unlink(log_file)
                        logger.info(f"已删除: {log_file}")
                        cleaned_size += size
                        count += 1
                    except Exception as e:
                        logger.error(f"删除 {log_file} 时出错: {e}")
    
    return count, cleaned_size

def cleanup_merged_data(dry_run=False, force=False):
    """清理已合并的数据文件（这些文件可以从原始文件重新生成）
    
    主要作用：
    - 保留必要的训练文件：train_data_train.jsonl, train_data_test.jsonl, train_data_gen.jsonl
    - 删除可重新生成的合并文件：train_data.jsonl
    - 保证模型训练、验证和评估所需的数据完整性
    """
    dataset_dir = validate_path(PROJECT_ROOT / "dataset")
    if not dataset_dir.exists():
        logger.info("数据集目录不存在")
        return 0, 0
    
    # 需要保留的核心数据文件
    core_files = [
        "train_data_train.jsonl",  # 训练数据
        "train_data_test.jsonl",   # 测试/验证数据
        "train_data_gen.jsonl"     # 生成测试数据
    ]
    
    # 可以删除的合并文件
    merged_files = [
        "train_data.jsonl"         # 合并文件，可以从上述三个文件重新生成
    ]
    
    # 检查核心文件是否存在
    missing_files = []
    for core_file in core_files:
        if not (dataset_dir / core_file).exists():
            missing_files.append(core_file)
    
    if missing_files and not force:
        logger.warning(f"警告：以下核心数据文件不存在: {', '.join(missing_files)}")
        logger.warning("为确保数据完整性，不会删除合并文件。使用--force选项可强制删除。")
        return 0, 0
    
    cleaned_size = 0
    count = 0
    
    for file_name in merged_files:
        file_path = dataset_dir / file_name
        if file_path.exists():
            if not is_safe_path(file_path):
                continue
                
            size = file_path.stat().st_size
            
            if not missing_files or force:
                logger.info(f"找到合并数据文件: {file_path} ({format_size(size)})")
                if not dry_run:
                    try:
                        safe_unlink(file_path)
                        logger.info(f"已删除: {file_path} - 此文件可从核心训练文件重新生成")
                        cleaned_size += size
                        count += 1
                    except Exception as e:
                        logger.error(f"删除 {file_path} 时出错: {e}")
            else:
                logger.warning(f"跳过删除合并文件 {file_path}，因为需要保留完整的训练数据")
    
    # 显示保留的核心文件信息
    if count > 0 or not missing_files:
        logger.info("已保留以下核心训练数据文件:")
        for core_file in core_files:
            core_path = dataset_dir / core_file
            if core_path.exists():
                size = core_path.stat().st_size
                logger.info(f"  - {core_file} ({format_size(size)})")
    
    return count, cleaned_size
