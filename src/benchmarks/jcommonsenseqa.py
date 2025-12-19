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
        """JSONファイルからデータを読み込む、なければダミーデータを生成"""
        data_path = self.config.get("data_path", "data/jglue/jcommonsenseqa.json")
        data_file = Path(data_path)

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

        print(
            f"Using dummy data for JCommonsenseQA (data file not found or empty: {data_path})"
        )
        dummy_data = [
            {
                "question": "雨が降っているとき、外出する際に持っていくものは？",
                "choices": ["傘", "サングラス", "扇風機", "スキー板", "水着"],
                "label": 0,
            },
            {
                "question": "喉が渇いたときに飲むものとして最も適切なのは？",
                "choices": ["石", "水", "木", "紙", "鉄"],
                "label": 1,
            },
            {
                "question": "夜になると空に現れるものは？",
                "choices": ["太陽", "虹", "月", "雲", "雷"],
                "label": 2,
            },
            {
                "question": "字を書くときに使う道具は？",
                "choices": ["ハサミ", "定規", "消しゴム", "ペン", "ホチキス"],
                "label": 3,
            },
            {
                "question": "寒い冬に着るものとして適切なのは？",
                "choices": ["水着", "半袖", "コート", "サンダル", "短パン"],
                "label": 2,
            },
            {
                "question": "本を読む場所として最も適切なのは？",
                "choices": ["プール", "図書館", "スキー場", "海", "山"],
                "label": 1,
            },
            {
                "question": "料理をするときに使う場所は？",
                "choices": ["寝室", "トイレ", "キッチン", "玄関", "廊下"],
                "label": 2,
            },
            {
                "question": "お金を貯める場所として一般的なのは？",
                "choices": ["ゴミ箱", "銀行", "公園", "道路", "電車"],
                "label": 1,
            },
            {
                "question": "病気になったときに行く場所は？",
                "choices": ["映画館", "レストラン", "病院", "遊園地", "ホテル"],
                "label": 2,
            },
            {
                "question": "手紙を送るときに使うものは？",
                "choices": ["テレビ", "冷蔵庫", "郵便ポスト", "洗濯機", "電子レンジ"],
                "label": 2,
            },
            {
                "question": "目が悪い人が使うものは？",
                "choices": ["耳栓", "手袋", "メガネ", "靴", "帽子"],
                "label": 2,
            },
            {
                "question": "時間を確認するために使うものは？",
                "choices": ["体温計", "時計", "温度計", "血圧計", "万歩計"],
                "label": 1,
            },
            {
                "question": "食べ物を冷やして保存する家電は？",
                "choices": ["エアコン", "冷蔵庫", "扇風機", "ストーブ", "テレビ"],
                "label": 1,
            },
            {
                "question": "髪を切る職業の人は？",
                "choices": ["医者", "弁護士", "美容師", "警察官", "教師"],
                "label": 2,
            },
            {
                "question": "電車に乗るときに必要なものは？",
                "choices": ["運転免許証", "切符", "パスポート", "学生証", "名刺"],
                "label": 1,
            },
        ]

        random.seed(42)
        samples = random.sample(dummy_data, min(self.num_samples, len(dummy_data)))
        return samples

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
