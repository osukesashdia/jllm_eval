import random
from abc import ABC, abstractmethod
from typing import Any, Dict, List


class BaseBenchmark(ABC):
    """ベンチマークのベースクラス"""

    def __init__(self, config: Dict[str, Any]):
        self.name = config["name"]
        self.type = config["type"]
        self.num_samples = config["num_samples"]
        self.config = config

    @abstractmethod
    def load_data(self) -> List[Dict[str, Any]]:
        """データを読み込む"""
        pass

    @abstractmethod
    def create_prompt(self, sample: Dict[str, Any]) -> str:
        """サンプルからプロンプトを生成"""
        pass

    @abstractmethod
    def parse_response(self, response: str) -> Any:
        """モデルの応答をパース"""
        pass

    @abstractmethod
    def evaluate(self, predictions: List[Any], labels: List[Any]) -> Dict[str, float]:
        """評価指標を計算"""
        pass

    def get_label(self, sample: Dict[str, Any]) -> Any:
        """サンプルから正解ラベルを取得"""
        return sample["label"]
