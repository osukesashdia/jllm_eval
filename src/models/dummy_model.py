import random
from typing import Any, Dict


class DummyModel:
    """デバッグ用のダミーモデル
    ランダムに回答を生成する
    """

    def __init__(self, config: Dict[str, Any]):
        self.name = config.get("name", "dummy-model")
        random.seed(42)

    def generate(self, prompt: str, benchmark_type: str = None) -> str:
        """プロンプトに対してダミーの応答を生成"""

        if benchmark_type == "marc_ja":
            # MARC-ja: positive/negative
            return random.choice(["positive", "negative"])

        elif benchmark_type == "jsts":
            # JSTS: 0-5のスコア
            return str(round(random.uniform(0, 5), 1))

        elif benchmark_type == "jnli":
            # JNLI: entailment/contradiction/neutral
            return random.choice(["entailment", "contradiction", "neutral"])

        else:
            # デフォルト
            return "回答できません"

    def __repr__(self):
        return f"DummyModel(name={self.name})"
