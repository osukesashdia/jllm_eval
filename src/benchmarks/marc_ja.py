import json
import random
from pathlib import Path
from typing import Any, Dict, List

from sklearn.metrics import accuracy_score, f1_score

from .base import BaseBenchmark


class MARCJaBenchmark(BaseBenchmark):
    """MARC-ja (Multilingual Amazon Reviews Corpus - Japanese)
    感情分析タスク: レビューテキストからpositive/negativeを判定
    """

    def load_data(self) -> List[Dict[str, Any]]:
        """JSONファイルからデータを読み込む、なければダミーデータを生成"""
        # データファイルパスを取得
        data_path = self.config.get("data_path", "data/jglue/marc_ja.json")
        data_file = Path(data_path)

        # JSONファイルが存在し、データがある場合はそれを使用
        if data_file.exists():
            try:
                with open(data_file, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    if data and len(data) > 0:
                        print(f"Loaded data from {data_path}")
                        random.seed(42)
                        samples = random.sample(data, min(self.num_samples, len(data)))
                        return samples
            except Exception as e:
                print(f"Error loading data from {data_path}: {e}")

        # データファイルがない場合はダミーデータを使用
        print(
            f"Using dummy data for MARC-ja (data file not found or empty: {data_path})"
        )
        dummy_reviews = [
            {
                "text": "この商品は本当に素晴らしいです。買ってよかった！",
                "label": "positive",
            },
            {"text": "最悪の商品でした。お金の無駄です。", "label": "negative"},
            {"text": "期待以上の品質で大満足しています。", "label": "positive"},
            {"text": "壊れやすくて使い物になりません。", "label": "negative"},
            {"text": "値段の割には良い商品だと思います。", "label": "positive"},
            {"text": "説明と全く違う商品が届きました。", "label": "negative"},
            {
                "text": "家族全員で気に入っています。リピート確定です。",
                "label": "positive",
            },
            {"text": "品質が悪すぎて返品しました。", "label": "negative"},
            {"text": "デザインも機能も完璧です。おすすめ！", "label": "positive"},
            {"text": "すぐに故障してしまい困っています。", "label": "negative"},
            {"text": "コストパフォーマンスが最高です。", "label": "positive"},
            {"text": "写真と実物が全然違いました。", "label": "negative"},
            {"text": "想像以上に良い商品でした。", "label": "positive"},
            {"text": "二度と買いたくないです。", "label": "negative"},
            {"text": "使いやすくて毎日愛用しています。", "label": "positive"},
            {"text": "梱包が雑で商品に傷がついていました。", "label": "negative"},
            {"text": "友人にもすすめたい良い商品です。", "label": "positive"},
            {"text": "サポートの対応も最悪でした。", "label": "negative"},
            {"text": "長く使えそうで満足しています。", "label": "positive"},
            {"text": "期待外れで残念でした。", "label": "negative"},
        ]

        # num_samplesに合わせてサンプリング
        random.seed(42)
        samples = random.sample(
            dummy_reviews, min(self.num_samples, len(dummy_reviews))
        )
        return samples

    def create_prompt(self, sample: Dict[str, Any]) -> str:
        """プロンプトを生成"""
        prompt = f"""以下の日本語レビューの感情を分析してください。
レビュー: {sample["text"]}

このレビューは肯定的(positive)ですか、否定的(negative)ですか?
回答は「positive」または「negative」のいずれかで答えてください。

回答:"""
        return prompt

    def parse_response(self, response: str) -> str:
        """応答をパース"""
        response = response.strip().lower()
        if "positive" in response:
            return "positive"
        elif "negative" in response:
            return "negative"
        else:
            # デフォルト値（パースに失敗した場合）
            return "positive"

    def evaluate(self, predictions: List[str], labels: List[str]) -> Dict[str, float]:
        """評価指標を計算"""
        accuracy = accuracy_score(labels, predictions)
        f1 = f1_score(labels, predictions, average="binary", pos_label="positive")

        return {"accuracy": accuracy, "f1_score": f1}
