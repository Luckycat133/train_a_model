"""
分词器(tokenizer.py)测试脚本
用于测试分词器的功能、性能和边界条件。
train() 是兼容 no-op，性能数据不代表词表学习；整数 ID 的 roundtrip
使用 build_tokenizer_from_data 构建字表并通过 save/load 加载。
"""

import pytest

import sys



import logging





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

from scripts.tokenizer import ClassicalTokenizer

try:
    from tokenizers import Tokenizer
    from tokenizers.models import BPE
    from tokenizers.pre_tokenizers import Whitespace
except ImportError:
    Tokenizer = None
    BPE = None
    Whitespace = None


@pytest.fixture
def test_files():
    test_dir, files = setup_test_environment(dry_run=True)
    try:
        yield files
    finally:
        cleanup_test_environment(test_dir)

@pytest.mark.parametrize("text_input, expected_tokens", [
    ("你好世界", ["你好", "世界"]),
    ("床前明月光", ["床前", "明月光"]),
    ("Hello world!", ["Hello", "world", "!"]),
])
def test_basic_tokenization(text_input, expected_tokens):
    """测试基础分词功能"""
    tokenizer = ClassicalTokenizer()
    assert tokenizer.tokenize(text_input) == expected_tokens

@pytest.mark.parametrize("method, text_input, expected_tokens", [
    ("max_match", "春风又绿江南岸", ["春风", "又", "绿", "江南", "岸"]),
    ("bpe", "Hello world!", ["Hello", "world", "!"]),
    ("auto", "落霞与孤鹜齐飞", ["落霞", "与", "孤鹜", "齐飞"]),
])
def test_different_methods(method, text_input, expected_tokens):
    """测试不同分词方法"""
    tokenizer = ClassicalTokenizer()
    assert tokenizer.tokenize(text_input, method=method) == expected_tokens

@pytest.mark.parametrize("text_type, text_input, expected_tokens", [
    ("poem", "关关雎鸠，在河之洲。", ["关关雎鸠", "，", "在河之洲", "。"]),
    ("chu_ci", "帝高阳之苗裔兮，朕皇考曰伯庸。", ["帝高阳之苗裔", "兮", "，", "朕皇考曰伯庸", "。"]),
    ("prose", "落霞与孤鹜齐飞，秋水共长天一色。", ["落霞", "与", "孤鹜", "齐飞", "，", "秋水", "共", "长天", "一色", "。"]),
])
def test_text_type_processing(text_type, text_input, expected_tokens):
    """测试不同文本类型处理"""
    tokenizer = ClassicalTokenizer()
    assert tokenizer.tokenize(text_input, text_type=text_type) == expected_tokens

@pytest.mark.parametrize("text_input, expected_tokens", [
    ("", []),
    ("   \n\t", []),
    ("123456", ["123456"]),
    ("@#$%^", ["@", "#", "$", "%", "^"]),
    ("Hello, 世界!", ["Hello", ",", " ", "世界", "!"]),
    ("Mixed 中文 and English 123!", ["Mixed", " ", "中文", " ", "and", " ", "English", " ", "123", "!"]),
    ("特殊字符测试：\"'\\`~!@#$%^&*()_+-=[]{}|;:,./<>?", ["特殊字符测试", "：", "\"", "'", "\\", "`", "~", "!", "@", "#", "$", "%", "^", "&", "*", "(", ")", "_", "+", "-", "=", "[", "]", "{", "}", "|", ";", ":", ",", ".", "/", "<", ">", "?"]),
    ("Emoji测试 😊👍🚀", ["Emoji测试", " ", "😊", "👍", "🚀"]),
    ("VeryLongStringWithoutSpaces"*100, ["VeryLongStringWithoutSpaces"*100]),
    ("   LeadingAndTrailingSpaces   ", ["LeadingAndTrailingSpaces"]),
])
def test_edge_cases(text_input, expected_tokens, tmp_path):
    """Known phrases come from an explicit dictionary, not an implicit default."""
    dictionary_path = tmp_path / "phrases.txt"
    dictionary_path.write_text("\n".join([
        *ClassicalTokenizer._DEFAULT_DICT, "中文", "特殊字符测试",
    ]), encoding="utf-8")
    # dictionary_path is a compatibility attribute; dictionary= is the real input.
    tokenizer = ClassicalTokenizer(dictionary=dictionary_path.read_text(encoding="utf-8").splitlines())
    assert tokenizer.tokenize(text_input) == expected_tokens

def test_unknown_chinese_phrases_fall_back_to_characters():
    tokenizer = ClassicalTokenizer(dictionary=["已知词"])
    assert tokenizer.tokenize("已知词中文") == ["已知词", "中", "文"]

from tests.test_tokenizer_suite import (
    check_basic_functionality,
    check_edge_case_files,
    check_jsonl_processing,
    check_performance,
    cleanup_test_environment,
    collect_performance_data,
    run_all_tests,
    setup_test_environment,
    simple_test,
)

def main():
    """主函数"""
    import argparse
    
    parser = argparse.ArgumentParser(description="分词器测试脚本")
    parser.add_argument("--simple", action="store_true", help="运行简单测试（原始test_tokenizer.py功能）")
    parser.add_argument("--all", action="store_true", help="运行所有测试")
    parser.add_argument("--basic", action="store_true", help="测试基本功能")
    parser.add_argument("--perf", action="store_true", help="测试性能")
    parser.add_argument("--edge", action="store_true", help="测试边界条件")
    parser.add_argument("--jsonl", action="store_true", help="测试JSONL处理")
    parser.add_argument("--collect", action="store_true", help="收集性能数据")
    parser.add_argument("--dry-run", action="store_true", default=True, help="使用轻量级测试模式，减少资源消耗（默认启用）")
    parser.add_argument("--full", action="store_false", dest="dry_run", help="使用完整测试模式，消耗更多资源")
    
    args = parser.parse_args()
    
    # 如果没有指定任何参数，则运行简单测试
    if not any([args.simple, args.all, args.basic, args.perf, args.edge, args.jsonl, args.collect]):
        args.simple = True
    
    # 获取dry_run参数
    dry_run = args.dry_run
    
    if args.simple:
        return simple_test(dry_run=dry_run)
    elif args.all:
        return run_all_tests(dry_run=dry_run)
    else:
        test_dir, test_files = setup_test_environment(dry_run=dry_run)
        results = []
        try:
            if args.basic:
                results.append(bool(check_basic_functionality(test_files, dry_run=dry_run)))
            if args.perf:
                result = check_performance(test_files, dry_run=dry_run)
                results.append(bool(result[0] if isinstance(result, tuple) else result))
            if args.edge:
                results.append(bool(check_edge_case_files(test_files, dry_run=dry_run)))
            if args.jsonl:
                results.append(bool(check_jsonl_processing(test_files, dry_run=dry_run)))
            if args.collect:
                results.append(bool(collect_performance_data(dry_run=dry_run)))
        finally:
            cleanup_test_environment(test_dir)
        return all(results)