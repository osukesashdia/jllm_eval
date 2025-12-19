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
        """JSONファイルからデータを読み込む、なければダミーデータを生成"""
        # データファイルパスを取得
        data_path = self.config.get("data_path", "data/jglue/jnli.json")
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
        print(f"Using dummy data for JNLI (data file not found or empty: {data_path})")
        dummy_pairs = [
            {
                "premise": "太郎は公園でサッカーをしている",
                "hypothesis": "太郎は外で運動している",
                "label": "entailment",
            },
            {
                "premise": "猫が窓辺で寝ている",
                "hypothesis": "猫が外で遊んでいる",
                "label": "contradiction",
            },
            {
                "premise": "彼女は本を読んでいる",
                "hypothesis": "彼女は小説を読んでいる",
                "label": "neutral",
            },
            {
                "premise": "雨が降っている",
                "hypothesis": "天気が悪い",
                "label": "entailment",
            },
            {
                "premise": "田中さんは医師です",
                "hypothesis": "田中さんは会社員です",
                "label": "contradiction",
            },
            {
                "premise": "東京タワーは赤い",
                "hypothesis": "東京タワーは高い",
                "label": "neutral",
            },
            {
                "premise": "すべての鳥は飛べる",
                "hypothesis": "ペンギンは飛べる",
                "label": "entailment",
            },
            {
                "premise": "彼は朝食を食べた",
                "hypothesis": "彼は何も食べていない",
                "label": "contradiction",
            },
            {
                "premise": "犬が吠えている",
                "hypothesis": "犬が怒っている",
                "label": "neutral",
            },
            {
                "premise": "この花は赤い",
                "hypothesis": "この花は青い",
                "label": "contradiction",
            },
            {
                "premise": "子供たちが遊んでいる",
                "hypothesis": "子供たちは外にいる",
                "label": "neutral",
            },
            {
                "premise": "富士山は日本で最も高い山だ",
                "hypothesis": "富士山は山である",
                "label": "entailment",
            },
            {
                "premise": "彼は走っている",
                "hypothesis": "彼は動いている",
                "label": "entailment",
            },
            {
                "premise": "店は閉まっている",
                "hypothesis": "店は営業中だ",
                "label": "contradiction",
            },
            {
                "premise": "彼女は学生です",
                "hypothesis": "彼女は大学生です",
                "label": "neutral",
            },
            {
                "premise": "車が道路を走っている",
                "hypothesis": "車が移動している",
                "label": "entailment",
            },
            {
                "premise": "太陽が昇っている",
                "hypothesis": "朝である",
                "label": "neutral",
            },
            {
                "premise": "この部屋は暗い",
                "hypothesis": "この部屋は明るい",
                "label": "contradiction",
            },
            {
                "premise": "彼はピアノを弾いている",
                "hypothesis": "彼は音楽を演奏している",
                "label": "entailment",
            },
            {
                "premise": "花子は東京に住んでいる",
                "hypothesis": "花子は大阪に住んでいる",
                "label": "contradiction",
            },
            {"premise": "彼は疲れている", "hypothesis": "彼は眠い", "label": "neutral"},
            {
                "premise": "水は液体である",
                "hypothesis": "水は固体である",
                "label": "contradiction",
            },
            {
                "premise": "鈴木さんは会議に参加した",
                "hypothesis": "鈴木さんは会議に出席した",
                "label": "entailment",
            },
            {
                "premise": "猫が魚を見ている",
                "hypothesis": "猫は魚が好きだ",
                "label": "neutral",
            },
            {
                "premise": "彼女は笑っている",
                "hypothesis": "彼女は泣いている",
                "label": "contradiction",
            },
            {
                "premise": "春が来た",
                "hypothesis": "季節が変わった",
                "label": "entailment",
            },
            {
                "premise": "この映画は面白い",
                "hypothesis": "この映画はつまらない",
                "label": "contradiction",
            },
            {
                "premise": "彼は本を持っている",
                "hypothesis": "彼は教科書を持っている",
                "label": "neutral",
            },
            {
                "premise": "鳥が空を飛んでいる",
                "hypothesis": "鳥が飛行している",
                "label": "entailment",
            },
            {
                "premise": "試合は終了した",
                "hypothesis": "試合は続いている",
                "label": "contradiction",
            },
        ]

        random.seed(42)
        samples = random.sample(dummy_pairs, min(self.num_samples, len(dummy_pairs)))
        return samples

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
