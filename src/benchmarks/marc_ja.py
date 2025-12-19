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

        # 2. Hugging Faceからの読み込みを試みる
        hf_dataset = self.config.get("huggingface_dataset")
        hf_split = self.config.get("huggingface_split", "validation")
        hf_subset = self.config.get("huggingface_subset")
        if hf_dataset:
            hf_data = self.load_from_huggingface(hf_dataset, hf_split, hf_subset)
            if hf_data:
                # ラベルマッピング（数値から文字列へ、または適切な変換）
                # multilingual-sentiments データセットは label フィールドに 0/1 を持つ可能性がある
                label_map = {0: "negative", 1: "positive"}

                # データの正規化
                normalized_data = []
                for item in hf_data:
                    raw_label = item.get("label", "positive")
                    # 数値ラベルを文字列に変換
                    if isinstance(raw_label, int):
                        label = label_map.get(raw_label, "positive")
                    else:
                        label = raw_label

                    normalized = {
                        "text": item.get("text", item.get("review_text", "")),
                        "label": label,
                    }
                    normalized_data.append(normalized)

                random.seed(42)
                samples = random.sample(
                    normalized_data, min(self.num_samples, len(normalized_data))
                )
                return samples

        # データが取得できない場合はエラー
        raise FileNotFoundError(
            f"Failed to load data for MARC-ja benchmark. "
            f"Please check if the data file exists at {data_path} or "
            f"if the Hugging Face dataset '{self.config.get('huggingface_dataset')}' is accessible."
        )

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
