import json
import random
from pathlib import Path
from typing import Any, Dict, List

from sklearn.metrics import accuracy_score

from .base import BaseBenchmark


class JMMLUBenchmark(BaseBenchmark):
    """JMMLU (Japanese Massive Multitask Language Understanding)
    マルチタスク言語理解: 様々な専門分野の知識を問う選択式問題
    評価指標: Accuracy
    """

    def load_data(self) -> List[Dict[str, Any]]:
        """JSONファイルからデータを読み込む、なければダミーデータを生成"""
        data_path = self.config.get("data_path", "data/jglue/jmmlu.json")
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

        print(f"Using dummy data for JMMLU (data file not found or empty: {data_path})")
        dummy_data = [
            {
                "subject": "日本史",
                "question": "鎌倉幕府を開いたのは誰か？",
                "choices": ["源頼朝", "足利尊氏", "徳川家康", "織田信長"],
                "label": 0,
            },
            {
                "subject": "物理学",
                "question": "光の速度はおよそどれくらいか？",
                "choices": [
                    "時速30万キロメートル",
                    "秒速30万キロメートル",
                    "分速30万キロメートル",
                    "秒速3万キロメートル",
                ],
                "label": 1,
            },
            {
                "subject": "化学",
                "question": "水の化学式は？",
                "choices": ["H2O", "CO2", "O2", "NaCl"],
                "label": 0,
            },
            {
                "subject": "生物学",
                "question": "光合成を行う細胞小器官は？",
                "choices": ["ミトコンドリア", "葉緑体", "核", "リボソーム"],
                "label": 1,
            },
            {
                "subject": "地理",
                "question": "世界で最も面積の大きい国は？",
                "choices": ["中国", "カナダ", "アメリカ", "ロシア"],
                "label": 3,
            },
            {
                "subject": "数学",
                "question": "円周率πの近似値として正しいのは？",
                "choices": ["2.14", "3.14", "4.14", "5.14"],
                "label": 1,
            },
            {
                "subject": "世界史",
                "question": "フランス革命が起きたのは何年か？",
                "choices": ["1689年", "1789年", "1889年", "1989年"],
                "label": 1,
            },
            {
                "subject": "文学",
                "question": "『源氏物語』の作者は？",
                "choices": ["清少納言", "紫式部", "sei少納言", "和泉式部"],
                "label": 1,
            },
            {
                "subject": "経済学",
                "question": "需要と供給の関係で、価格が上がると需要は一般的にどうなるか？",
                "choices": ["増加する", "減少する", "変わらない", "倍になる"],
                "label": 1,
            },
            {
                "subject": "法学",
                "question": "日本国憲法が施行されたのは何年か？",
                "choices": ["1945年", "1946年", "1947年", "1948年"],
                "label": 2,
            },
            {
                "subject": "医学",
                "question": "人間の心臓は通常何個の心室を持つか？",
                "choices": ["1個", "2個", "3個", "4個"],
                "label": 1,
            },
            {
                "subject": "天文学",
                "question": "太陽系で最も大きい惑星は？",
                "choices": ["土星", "木星", "天王星", "海王星"],
                "label": 1,
            },
            {
                "subject": "音楽",
                "question": "ピアノの鍵盤は通常何個あるか？",
                "choices": ["76個", "88個", "96個", "108個"],
                "label": 1,
            },
            {
                "subject": "美術",
                "question": "『モナ・リザ』を描いた画家は？",
                "choices": [
                    "ミケランジェロ",
                    "レオナルド・ダ・ヴィンチ",
                    "ラファエロ",
                    "ボッティチェリ",
                ],
                "label": 1,
            },
            {
                "subject": "情報科学",
                "question": "1バイトは何ビットか？",
                "choices": ["4ビット", "8ビット", "16ビット", "32ビット"],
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

        prompt = f"""【分野: {sample["subject"]}】

以下の問題に対して、最も適切な選択肢を選んでください。

問題: {sample["question"]}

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
        # パースに失敗した場合は0
        return 0

    def evaluate(self, predictions: List[int], labels: List[int]) -> Dict[str, float]:
        """評価指標を計算"""
        accuracy = accuracy_score(labels, predictions)
        return {"accuracy": accuracy}

    def get_label(self, sample: Dict[str, Any]) -> int:
        """サンプルから正解ラベルを取得"""
        return sample["label"]
