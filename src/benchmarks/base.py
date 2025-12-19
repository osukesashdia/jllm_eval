import random
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional


class BaseBenchmark(ABC):
    """ベンチマークのベースクラス"""

    def __init__(self, config: Dict[str, Any]):
        self.name = config["name"]
        self.type = config["type"]
        self.num_samples = config["num_samples"]
        self.config = config

    def load_from_huggingface(
        self, dataset_name: str, split: str = "validation", subset: Optional[str] = None
    ) -> Optional[List[Dict[str, Any]]]:
        """Hugging Faceからデータセットをロード"""
        try:
            from datasets import load_dataset

            if subset:
                print(
                    f"Loading from Hugging Face: {dataset_name} (subset: {subset}, split: {split})"
                )
                dataset = load_dataset(dataset_name, subset, split=split)
            else:
                print(f"Loading from Hugging Face: {dataset_name} (split: {split})")
                dataset = load_dataset(dataset_name, split=split)

            # データセットをリストに変換
            data = [dict(item) for item in dataset]
            print(f"Loaded {len(data)} samples from Hugging Face")
            return data

        except ImportError:
            print(
                "Warning: 'datasets' package not installed. Run: pip install datasets"
            )
            return None
        except Exception as e:
            print(f"Error loading from Hugging Face: {e}")
            return None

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
