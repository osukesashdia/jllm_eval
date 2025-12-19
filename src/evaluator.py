# 評価実行エンジン
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
import yaml
from tqdm import tqdm

from .benchmarks.ja_gsm8k import JAGSM8KBenchmark
from .benchmarks.japanese_truthfulqa import JapaneseTruthfulQABenchmark
from .benchmarks.jcommonsenseqa import JCommonsenseQABenchmark
from .benchmarks.jmmlu import JMMLUBenchmark
from .benchmarks.jnli import JNLIBenchmark
from .benchmarks.jsquad import JSQuADBenchmark
from .benchmarks.jsts import JSTSBenchmark
from .benchmarks.marc_ja import MARCJaBenchmark
from .models.dummy_model import DummyModel


class Evaluator:
    """ベンチマーク評価を実行するメインクラス"""

    def __init__(self, config_path: str):
        """
        Args:
            config_path: 設定ファイルのパス
        """
        self.config_path = config_path
        self.config = self._load_config()
        self.model = self._init_model()
        self.benchmarks = self._init_benchmarks()

    def _load_config(self) -> Dict[str, Any]:
        """設定ファイルを読み込む"""
        with open(self.config_path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f)

    def _init_model(self):
        """モデルを初期化"""
        model_config = self.config["model"]
        model_type = model_config.get("type", "dummy")

        if model_type == "dummy":
            return DummyModel(model_config)
        else:
            raise NotImplementedError(
                f"Model type '{model_type}' is not implemented yet"
            )

    def _init_benchmarks(self) -> Dict[str, Any]:
        """有効なベンチマークを初期化"""
        benchmarks = {}

        for bench_config in self.config["benchmarks"]:
            if not bench_config.get("enabled", True):
                continue

            name = bench_config["name"]

            if name == "marc_ja":
                benchmarks[name] = MARCJaBenchmark(bench_config)
            elif name == "jsts":
                benchmarks[name] = JSTSBenchmark(bench_config)
            elif name == "jnli":
                benchmarks[name] = JNLIBenchmark(bench_config)
            elif name == "jsquad":
                benchmarks[name] = JSQuADBenchmark(bench_config)
            elif name == "jcommonsenseqa":
                benchmarks[name] = JCommonsenseQABenchmark(bench_config)
            elif name == "jmmlu":
                benchmarks[name] = JMMLUBenchmark(bench_config)
            elif name == "ja_gsm8k":
                benchmarks[name] = JAGSM8KBenchmark(bench_config)
            elif name == "japanese_truthfulqa":
                benchmarks[name] = JapaneseTruthfulQABenchmark(bench_config)
            else:
                print(f"Warning: Unknown benchmark '{name}'")

        return benchmarks

    def run_benchmark(self, benchmark_name: str, benchmark) -> Dict[str, Any]:
        """単一のベンチマークを実行"""
        print(f"\n{'=' * 60}")
        print(f"Running benchmark: {benchmark_name}")
        print(f"{'=' * 60}")

        # データを読み込む
        samples = benchmark.load_data()
        print(f"Loaded {len(samples)} samples")

        # 各サンプルを評価
        predictions = []
        labels = []
        details = []

        for i, sample in enumerate(tqdm(samples, desc=f"Evaluating {benchmark_name}")):
            # プロンプトを生成
            prompt = benchmark.create_prompt(sample)

            # モデルで予測
            response = self.model.generate(prompt, benchmark_type=benchmark_name)

            # 応答をパース
            prediction = benchmark.parse_response(response)
            label = benchmark.get_label(sample)

            predictions.append(prediction)
            labels.append(label)

            # 詳細を記録
            detail = {
                "sample_id": i,
                "prediction": prediction,
                "label": label,
                "correct": prediction == label
                if benchmark.type == "classification"
                else None,
            }

            # サンプルの内容も記録（最初の数件のみ表示用）
            if i < 3:
                detail["sample"] = sample

            details.append(detail)

        # 評価指標を計算
        metrics = benchmark.evaluate(predictions, labels)

        print(f"\nResults for {benchmark_name}:")
        for metric_name, value in metrics.items():
            print(f"  {metric_name}: {value:.4f}")

        return {
            "benchmark_name": benchmark_name,
            "benchmark_type": benchmark.type,
            "num_samples": len(samples),
            "metrics": metrics,
            "details": details,
        }

    def run_all(self) -> Dict[str, Any]:
        """すべての有効なベンチマークを実行"""
        print(f"Model: {self.model}")
        print(f"Number of benchmarks to run: {len(self.benchmarks)}")

        results = {}

        for benchmark_name, benchmark in self.benchmarks.items():
            result = self.run_benchmark(benchmark_name, benchmark)
            results[benchmark_name] = result

        return results

    def save_results(self, results: Dict[str, Any]):
        """結果を保存"""
        output_dir = Path(self.config["output"]["directory"])
        output_dir.mkdir(exist_ok=True)

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        # 各ベンチマークの詳細結果をCSVで保存
        for benchmark_name, result in results.items():
            details = result["details"]

            # データフレームに変換
            rows = []
            for detail in details:
                row = {
                    "sample_id": detail["sample_id"],
                    "prediction": detail["prediction"],
                    "label": detail["label"],
                }
                if detail["correct"] is not None:
                    row["correct"] = detail["correct"]
                rows.append(row)

            df = pd.DataFrame(rows)

            # CSVファイルに保存
            csv_path = output_dir / f"{benchmark_name}_{timestamp}.csv"
            df.to_csv(csv_path, index=False, encoding="utf-8-sig")
            print(f"\nSaved detailed results to: {csv_path}")

        # サマリーをCSVで保存
        summary_rows = []
        for benchmark_name, result in results.items():
            row = {
                "benchmark": benchmark_name,
                "type": result["benchmark_type"],
                "num_samples": result["num_samples"],
            }
            # メトリクスを追加
            for metric_name, value in result["metrics"].items():
                row[metric_name] = value
            summary_rows.append(row)

        summary_df = pd.DataFrame(summary_rows)
        summary_path = output_dir / f"summary_{timestamp}.csv"
        summary_df.to_csv(summary_path, index=False, encoding="utf-8-sig")
        print(f"Saved summary to: {summary_path}")

        return summary_path
