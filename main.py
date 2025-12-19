# エントリーポイント
#!/usr/bin/env python3
"""
日本語LLMベンチマーク評価システム
"""

import argparse
from pathlib import Path

from src.evaluator import Evaluator


def main():
    parser = argparse.ArgumentParser(description="日本語LLMのベンチマーク評価を実行")
    parser.add_argument(
        "--config",
        type=str,
        default="config/benchmarks.yaml",
        help="設定ファイルのパス (default: config/benchmarks.yaml)",
    )

    args = parser.parse_args()

    # 設定ファイルの存在確認
    config_path = Path(args.config)
    if not config_path.exists():
        print(f"Error: Config file not found: {config_path}")
        return

    print("=" * 60)
    print("日本語LLMベンチマーク評価システム")
    print("=" * 60)

    # Evaluatorを初期化
    evaluator = Evaluator(str(config_path))

    # 評価を実行
    results = evaluator.run_all()

    # 結果を保存
    summary_path = evaluator.save_results(results)

    print("\n" + "=" * 60)
    print("評価完了!")
    print("=" * 60)
    print(f"サマリーファイル: {summary_path}")


if __name__ == "__main__":
    main()
