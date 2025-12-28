import json
import random
from pathlib import Path
from typing import Any, Dict, List

from sklearn.metrics import accuracy_score

from .base import BaseBenchmark


class JCommonsenseQABenchmark(BaseBenchmark):
    """JCommonsenseQA (Japanese Commonsense Question Answering)
    常識推論タスク: 常識的な知識を使って選択肢から正解を選ぶ
    評価指標: Accuracy
    """

    def load_data(self) -> List[Dict[str, Any]]:
        """JSONまたはJSONLファイルからデータを読み込む、なければダミーデータを生成"""
        data_path = self.config.get("data_path", "data/jglue/jcommonsenseqa.json")
        data_file = Path(data_path)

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
                    # データの正規化
                    normalized_data = []
                    for item in data:
                        # choicesの正規化（dict形式の場合も対応）
                        choices = item.get("choices", [])
                        if choices and isinstance(choices[0], dict):
                            choices = [c.get("text") or c.get("label") for c in choices]

                        # labelの正規化（インデックス、テキスト、数値に対応）
                        label = item.get("label", item.get("answer", 0))
                        if isinstance(label, str) and label in choices:
                            label = choices.index(label)
                        elif not isinstance(label, int):
                            try:
                                label = int(label)
                            except (ValueError, TypeError):
                                label = 0

                        normalized = {
                            "question": item.get("question", item.get("q_text", "")),
                            "choices": choices,
                            "label": label,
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
                # データの正規化
                normalized_data = []
                for item in hf_data:
                    # choicesの正規化（dict形式の場合も対応）
                    choices = item.get("choices", [])
                    if choices and isinstance(choices[0], dict):
                        choices = [c.get("text") or c.get("label") for c in choices]

                    # labelの正規化（インデックス、テキスト、数値に対応）
                    label = item.get("label", item.get("answer", 0))
                    if isinstance(label, str) and label in choices:
                        label = choices.index(label)
                    elif not isinstance(label, int):
                        try:
                            label = int(label)
                        except (ValueError, TypeError):
                            label = 0

                    normalized = {
                        "question": item.get("question", item.get("q_text", "")),
                        "choices": choices,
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
            f"Failed to load data for JCommonsenseQA benchmark. "
            f"Please check if the data file exists at {data_path} or "
            f"if the Hugging Face dataset '{self.config.get('huggingface_dataset')}' is accessible."
        )

    def create_prompt(self, sample: Dict[str, Any]) -> str:
        """プロンプトを生成"""
        choices_text = "\n".join(
            [f"{i}. {choice}" for i, choice in enumerate(sample["choices"])]
        )

        prompt = f"""以下の質問に対して、最も適切な選択肢を選んでください。

質問: {sample["question"]}

選択肢:
{choices_text}

回答は選択肢の番号（0-{len(sample["choices"]) - 1}）のみで答えてください。

回答:"""
        return prompt

    def parse_response(self, response: str) -> int:
        """応答をパース"""
        import re

        # 数字を抽出
        match = re.search(r"\d+", response.strip())
        if match:
            return int(match.group())
        # パースに失敗した場合はランダム
        return 0

    def evaluate(self, predictions: List[int], labels: List[int]) -> Dict[str, float]:
        """評価指標を計算"""
        accuracy = accuracy_score(labels, predictions)
        return {"accuracy": accuracy}

    def get_label(self, sample: Dict[str, Any]) -> int:
        """サンプルから正解ラベルを取得"""
        return sample["label"]
