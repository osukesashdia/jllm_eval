import json
import random
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
from scipy.stats import spearmanr

from .base import BaseBenchmark


class JSTSBenchmark(BaseBenchmark):
    """JSTS (Japanese Semantic Textual Similarity)
    文類似度タスク: 2つの文の意味的類似度を0-5のスコアで判定
    """

    def load_data(self) -> List[Dict[str, Any]]:
        """JSONまたはJSONLファイルからデータを読み込む、なければダミーデータを生成"""
        # データファイルパスを取得
        data_path = self.config.get("data_path", "data/jglue/jsts.json")
        data_file = Path(data_path)

        # JSONまたはJSONLファイルが存在し、データがある場合はそれを使用
        if data_file.exists():
            try:
                data = []
                with open(data_file, "r", encoding="utf-8") as f:
                    # JSONLフォーマット（各行がJSON）をサポート
                    if data_file.suffix == ".jsonl":
                        for line in f:
                            if line.strip():
                                data.append(json.loads(line))
                    else:
                        # 通常のJSONフォーマット
                        data = json.load(f)

                if data and len(data) > 0:
                    # データの正規化（labelを必ずfloatに変換）
                    normalized_data = []
                    for item in data:
                        try:
                            label_value = float(item.get("label", 0.0))
                        except (ValueError, TypeError):
                            label_value = 0.0

                        normalized = {
                            "sentence1": item.get("sentence1", ""),
                            "sentence2": item.get("sentence2", ""),
                            "label": label_value,
                        }
                        normalized_data.append(normalized)

                    print(f"Loaded {len(normalized_data)} samples from {data_path}")
                    random.seed(42)
                    samples = random.sample(
                        normalized_data, min(self.num_samples, len(normalized_data))
                    )
                    return samples
            except Exception as e:
                print(f"Error loading data from {data_path}: {e}")

        # 2. Hugging Faceからの読み込みを試みる
        hf_dataset = self.config.get("huggingface_dataset")
        hf_split = self.config.get("huggingface_split", "validation")
        hf_subset = self.config.get("huggingface_subset")
        if hf_dataset:
            hf_data = self.load_from_huggingface(hf_dataset, hf_split, hf_subset)
            if hf_data:
                # データの正規化（labelを必ずfloatに変換）
                normalized_data = []
                for item in hf_data:
                    try:
                        label_value = float(item.get("label", 0.0))
                    except (ValueError, TypeError):
                        label_value = 0.0

                    normalized = {
                        "sentence1": item.get("sentence1", ""),
                        "sentence2": item.get("sentence2", ""),
                        "label": label_value,
                    }
                    normalized_data.append(normalized)

                random.seed(42)
                samples = random.sample(
                    normalized_data, min(self.num_samples, len(normalized_data))
                )
                return samples

        # データが取得できない場合はエラー
        raise FileNotFoundError(
            f"Failed to load data for JSTS benchmark. "
            f"Please check if the data file exists at {data_path} or "
            f"if the Hugging Face dataset '{self.config.get('huggingface_dataset')}' is accessible."
        )
        dummy_pairs = [
            {
                "sentence1": "猫が魚を食べている",
                "sentence2": "ネコが魚を食べている",
                "label": 5.0,
            },
            {
                "sentence1": "男性が走っている",
                "sentence2": "女性が歩いている",
                "label": 1.5,
            },
            {
                "sentence1": "東京は日本の首都です",
                "sentence2": "東京は日本の首都である",
                "label": 5.0,
            },
            {
                "sentence1": "犬が公園で遊んでいる",
                "sentence2": "猫が家で寝ている",
                "label": 1.0,
            },
            {
                "sentence1": "雨が降っています",
                "sentence2": "天気が悪いです",
                "label": 3.5,
            },
            {"sentence1": "彼は医者です", "sentence2": "彼女は教師です", "label": 1.0},
            {
                "sentence1": "富士山は美しい",
                "sentence2": "富士山はきれいだ",
                "label": 4.5,
            },
            {"sentence1": "本を読む", "sentence2": "読書をする", "label": 4.8},
            {"sentence1": "車を運転する", "sentence2": "自転車に乗る", "label": 2.0},
            {"sentence1": "春になった", "sentence2": "桜が咲いた", "label": 3.0},
            {"sentence1": "コーヒーを飲む", "sentence2": "紅茶を飲む", "label": 3.5},
            {
                "sentence1": "昨日映画を見た",
                "sentence2": "昨日映画館に行った",
                "label": 4.0,
            },
            {"sentence1": "暑い夏の日", "sentence2": "寒い冬の夜", "label": 0.5},
            {"sentence1": "勉強する", "sentence2": "学習する", "label": 5.0},
            {"sentence1": "サッカーをする", "sentence2": "野球をする", "label": 2.5},
        ]

        random.seed(42)
        samples = random.sample(dummy_pairs, min(self.num_samples, len(dummy_pairs)))
        return samples

    def create_prompt(self, sample: Dict[str, Any]) -> str:
        """プロンプトを生成"""
        prompt = f"""以下の2つの日本語文の意味的類似度を評価してください。

文1: {sample["sentence1"]}
文2: {sample["sentence2"]}

これらの文の意味がどれくらい似ているかを、0から5の数値で評価してください。
- 0: 全く意味が異なる
- 5: 完全に同じ意味

数値のみで答えてください（例: 3.5）

回答:"""
        return prompt

    def parse_response(self, response: str) -> float:
        """応答をパース"""
        try:
            # 数値を抽出
            score = float(response.strip().split()[0])
            # 0-5の範囲にクリップ
            return max(0.0, min(5.0, score))
        except (ValueError, IndexError):
            # パースに失敗した場合は中間値を返す
            return 2.5

    def evaluate(
        self, predictions: List[float], labels: List[float]
    ) -> Dict[str, float]:
        """評価指標を計算"""
        # Spearman相関係数
        correlation, p_value = spearmanr(predictions, labels)

        # MSE (Mean Squared Error)
        mse = np.mean([(p - l) ** 2 for p, l in zip(predictions, labels)])

        return {"spearman_correlation": correlation, "mse": mse}
