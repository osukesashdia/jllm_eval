import json
import random
from pathlib import Path
from typing import Any, Dict, List

from sklearn.metrics import accuracy_score, f1_score

from .base import BaseBenchmark


class JNLIBenchmark(BaseBenchmark):
    """JNLI (Japanese Natural Language Inference)
    自然言語推論タスク: 前提文から仮説文が導けるかを判定
    - entailment: 前提から仮説が導ける
    - contradiction: 前提と仮説が矛盾する
    - neutral: どちらでもない
    """

    def load_data(self) -> List[Dict[str, Any]]:
        """JSONまたはJSONLファイル、またはHugging Faceからデータを読み込む、なければダミーデータを生成"""
        # 1. ローカルファイルからの読み込みを試みる
        data_path = self.config.get("data_path", "data/jglue/jnli.json")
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
                    # データの正規化（sentence1/sentence2形式にも対応）
                    normalized_data = []
                    for item in data:
                        normalized = {
                            "premise": item.get("premise") or item.get("sentence1", ""),
                            "hypothesis": item.get("hypothesis")
                            or item.get("sentence2", ""),
                            "label": item.get("label", "neutral"),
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
                # ラベルマッピング（数値から文字列へ）
                label_map = {0: "entailment", 1: "contradiction", 2: "neutral"}

                # データの正規化
                normalized_data = []
                for item in hf_data:
                    raw_label = item.get("label", "neutral")
                    # 数値ラベルを文字列に変換
                    if isinstance(raw_label, int):
                        label = label_map.get(raw_label, "neutral")
                    else:
                        label = raw_label

                    normalized = {
                        "premise": item.get("premise") or item.get("sentence1", ""),
                        "hypothesis": item.get("hypothesis")
                        or item.get("sentence2", ""),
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
            f"Failed to load data for JNLI benchmark. "
            f"Please check if the data file exists at {data_path} or "
            f"if the Hugging Face dataset '{self.config.get('huggingface_dataset')}' is accessible."
        )

    def create_prompt(self, sample: Dict[str, Any]) -> str:
        """プロンプトを生成"""
        prompt = f"""以下の日本語の前提文から、仮説文との関係を判定してください。

前提: {sample["premise"]}
仮説: {sample["hypothesis"]}

前提から仮説がどのような関係にあるか、以下の3つから選んでください:
- entailment: 前提から仮説が導ける（含意関係）
- contradiction: 前提と仮説が矛盾する
- neutral: どちらでもない（判断できない）

「entailment」「contradiction」「neutral」のいずれかで答えてください。

回答:"""
        return prompt

    def parse_response(self, response: str) -> str:
        """応答をパース"""
        response = response.strip().lower()
        if "entailment" in response:
            return "entailment"
        elif "contradiction" in response:
            return "contradiction"
        elif "neutral" in response:
            return "neutral"
        else:
            # デフォルト値
            return "neutral"

    def evaluate(self, predictions: List[str], labels: List[str]) -> Dict[str, float]:
        """評価指標を計算"""
        accuracy = accuracy_score(labels, predictions)
        f1_macro = f1_score(labels, predictions, average="macro")
        f1_weighted = f1_score(labels, predictions, average="weighted")

        return {"accuracy": accuracy, "f1_macro": f1_macro, "f1_weighted": f1_weighted}
