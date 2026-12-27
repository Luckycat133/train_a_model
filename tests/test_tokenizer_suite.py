def plot_performance_results(*args, **kwargs): return None
from tests.test_tokenizer import check_basic_functionality, check_edge_case_files, check_jsonl_processing, check_performance
"""
分词器(tokenizer.py)测试脚本
用于测试分词器的功能、性能和边界条件。
train() 是兼容 no-op，性能数据不代表词表学习；整数 ID 的 roundtrip
使用 build_tokenizer_from_data 构建字表并通过 save/load 加载。
"""


import sys

import time

import json

import logging

import tempfile

import shutil

import random


try:
    import matplotlib.pyplot as plt
except ImportError:
    plt = None

from pathlib import Path


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)

logger = logging.getLogger("分词器测试")

sys.path.append(str(Path(__file__).resolve().parent.parent))


try:
    from tokenizers import Tokenizer
    from tokenizers.models import BPE
    from tokenizers.pre_tokenizers import Whitespace
except ImportError:
    Tokenizer = None
    BPE = None
    Whitespace = None

def setup_test_environment(dry_run=False):
    """设置测试环境，创建必要的目录和文件
    
    Args:
        dry_run: 如果为True，使用轻量级测试模式，减少资源消耗
    """
    logger.info("设置测试环境...")
    
    # 如果是dry_run模式，记录到日志
    if dry_run:
        logger.info("使用轻量级测试模式(dry_run)，将减少资源消耗")
    
    # 创建临时测试目录
    test_dir = Path(tempfile.mkdtemp(prefix="tokenizer_test_"))
    logger.info(f"创建临时测试目录: {test_dir}")
    
    # 创建必要的子目录
    dataset_dir = test_dir / "dataset"
    dictionaries_dir = dataset_dir / "dictionaries"
    logs_dir = test_dir / "logs"
    
    for d in [dataset_dir, dictionaries_dir, logs_dir]:
        d.mkdir(exist_ok=True)
    
    # 创建测试词典 - dry_run模式下使用更小的词典
    dict_path = dictionaries_dir / "test_dict.txt"
    with open(dict_path, "w", encoding="utf-8") as f:
        f.write("# 测试词典\n")
        f.write("春风 n\n")
        f.write("杨柳 n\n")
        f.write("千里 n\n")
        f.write("江山 n\n")
        f.write("如画 v\n")
        # 在非dry_run模式下添加更多词条
        if not dry_run:
            f.write("明月 n\n")
            f.write("长天 n\n")
            f.write("秋水 n\n")
            f.write("落霞 n\n")
            f.write("孤鹜 n\n")
    
    # 创建小型测试语料
    small_corpus_path = dataset_dir / "small_corpus.txt"
    with open(small_corpus_path, "w", encoding="utf-8") as f:
        f.write("春风又绿江南岸，明月何时照我还。\n")
        f.write("千里江山如画，风景独好。\n")
        # 在dry_run模式下减少语料数量
        if not dry_run:
            f.write("落霞与孤鹜齐飞，秋水共长天一色。\n")
    
    # 创建中型测试语料 - dry_run模式下大幅减少语料量
    medium_corpus_path = dataset_dir / "medium_corpus.txt"
    with open(medium_corpus_path, "w", encoding="utf-8") as f:
        poems = [
            "春风又绿江南岸，明月何时照我还。",
            "千里江山如画，风景独好。"
        ]
        
        # 在非dry_run模式下添加更多诗句
        if not dry_run:
            poems.extend([
                "落霞与孤鹜齐飞，秋水共长天一色。",
                "人闲桂花落，夜静春山空。",
                "欲穷千里目，更上一层楼。",
                "会当凌绝顶，一览众山小。",
                "白日依山尽，黄河入海流。",
                "两岸猿声啼不住，轻舟已过万重山。",
                "孤帆远影碧空尽，唯见长江天际流。",
                "飞流直下三千尺，疑是银河落九天。"
            ])
        
        # dry_run模式下只重复少量次数
        repeat_times = 2 if dry_run else 20
        for _ in range(repeat_times):
            for poem in poems:
                f.write(poem + "\n")
    
    # 创建JSONL格式测试数据 - dry_run模式下减少数据量
    jsonl_path = dataset_dir / "test_data.jsonl"
    with open(jsonl_path, "w", encoding="utf-8") as f:
        poems = [
            "春风又绿江南岸，明月何时照我还。",
            "千里江山如画，风景独好。"
        ]
        
        # 在非dry_run模式下添加更多诗句
        if not dry_run:
            poems.extend([
                "落霞与孤鹜齐飞，秋水共长天一色。",
                "人闲桂花落，夜静春山空。",
                "欲穷千里目，更上一层楼。"
            ])
        
        # dry_run模式下减少样本数量
        sample_count = 10 if dry_run else 100
        for i in range(sample_count):
            sample = {
                "id": i,
                "title": f"测试诗词{i}",
                "content": random.choice(poems),
                "author": "测试"
            }
            f.write(json.dumps(sample, ensure_ascii=False) + "\n")
    
    return test_dir, {
        "dict_path": dict_path,
        "small_corpus_path": small_corpus_path,
        "medium_corpus_path": medium_corpus_path,
        "jsonl_path": jsonl_path
    }

def cleanup_test_environment(test_dir):
    """清理测试环境"""
    logger.info(f"清理测试环境: {test_dir}")
    try:
        shutil.rmtree(test_dir)
    except Exception as e:
        logger.error(f"清理测试环境时出错: {e}")

def test_basic_functionality(test_files):
    assert check_basic_functionality(test_files) is True

def test_performance(test_files):
    passed, measurements = check_performance(test_files)
    assert passed is True
    assert measurements is not None

def test_edge_case_files(test_files):
    assert check_edge_case_files(test_files) is True

def test_jsonl_processing(test_files):
    assert check_jsonl_processing(test_files) is True

def run_all_tests(dry_run=False):
    """运行所有测试
    
    Args:
        dry_run: 如果为True，使用轻量级测试模式，减少资源消耗
    """
    logger.info("开始运行所有分词器测试...")
    if dry_run:
        logger.info("使用轻量级测试模式(dry_run)，将减少资源消耗")
    
    # 设置测试环境
    test_dir, test_files = setup_test_environment(dry_run=dry_run)
    
    tests = [
        ("基本功能", lambda: check_basic_functionality(test_files, dry_run=dry_run)),
        ("性能测试", lambda: check_performance(test_files, dry_run=dry_run)),
        ("边界条件", lambda: check_edge_case_files(test_files, dry_run=dry_run)),
        ("JSONL处理", lambda: check_jsonl_processing(test_files, dry_run=dry_run))
    ]
    
    results = {}
    all_passed = True
    performance_data = None
    
    for name, test_func in tests:
        logger.info(f"\n{'=' * 50}\n测试 {name}\n{'=' * 50}")
        start_time = time.time()
        try:
            if name == "性能测试":
                passed, perf_data = test_func()
                if passed and perf_data:
                    performance_data = perf_data
            else:
                passed = test_func()
                
            duration = time.time() - start_time
            status = "通过" if passed else "失败"
            results[name] = {
                "status": status,
                "duration": duration
            }
            logger.info(f"{name} 测试{status}，耗时: {duration:.4f} 秒")
            if not passed:
                all_passed = False
        except Exception as e:
            logger.error(f"{name} 测试出错: {e}")
            results[name] = {
                "status": "错误",
                "error": str(e)
            }
            all_passed = False
    
    # 绘制性能测试结果图表
    if performance_data:
        plot_performance_results(performance_data, test_dir / "logs")
    
    # 汇总测试结果
    logger.info("\n" + "=" * 50)
    logger.info("分词器测试汇总:")
    for name, result in results.items():
        status = result["status"]
        if status == "通过":
            logger.info(f"✅ {name}: {status}, 耗时: {result['duration']:.4f} 秒")
        else:
            error_msg = result.get("error", "未知错误")
            logger.info(f"❌ {name}: {status}, 错误: {error_msg}")
    
    overall = "全部通过" if all_passed else "部分失败"
    logger.info(f"测试结果: {overall}")
    logger.info("=" * 50)
    
    # 清理测试环境
    cleanup_test_environment(test_dir)
    
    return all_passed
