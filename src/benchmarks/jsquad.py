import json
import random
from pathlib import Path
from typing import Any, Dict, List

from .base import BaseBenchmark


class JSQuADBenchmark(BaseBenchmark):
    """JSQuAD (Japanese Stanford Question Answering Dataset)
    質問応答タスク: 文章を読んで質問に答える
    評価指標: Exact Match (完全一致), F1スコア
    """

    def load_data(self) -> List[Dict[str, Any]]:
        """JSONファイルからデータを読み込む、なければダミーデータを生成"""
        data_path = self.config.get("data_path", "data/jglue/jsquad.json")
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
            f"Using dummy data for JSQuAD (data file not found or empty: {data_path})"
        )
        dummy_data = [
            {
                "context": "東京タワーは、東京都港区芝公園に立つ総合電波塔である。高さは333メートルで、完成当時は世界で最も高い自立鉄塔だった。1958年に完成し、東京のシンボルとなっている。",
                "question": "東京タワーの高さは何メートルですか？",
                "answer": "333メートル",
            },
            {
                "context": "富士山は日本最高峰の標高3776.12メートルの活火山である。山梨県と静岡県に跨る火山で、日本の象徴として古くから親しまれている。2013年には世界文化遺産に登録された。",
                "question": "富士山の標高は何メートルですか？",
                "answer": "3776.12メートル",
            },
            {
                "context": "桜は日本を代表する花で、春になると全国各地で開花する。開花時期は地域によって異なり、沖縄では1月下旬から、北海道では5月上旬に見頃を迎える。",
                "question": "北海道で桜の見頃はいつですか？",
                "answer": "5月上旬",
            },
            {
                "context": "新幹線は日本の高速鉄道システムである。1964年に東海道新幹線が開業し、東京-大阪間を約3時間で結んだ。現在では最高速度320km/hで運行されている路線もある。",
                "question": "東海道新幹線はいつ開業しましたか？",
                "answer": "1964年",
            },
            {
                "context": "夏目漱石は明治時代の小説家で、代表作に『吾輩は猫である』『坊っちゃん』『こころ』などがある。1916年に49歳で亡くなるまで、数多くの名作を残した。",
                "question": "夏目漱石の代表作を一つ挙げてください。",
                "answer": "吾輩は猫である",
            },
            {
                "context": "寿司は日本を代表する料理の一つで、酢飯の上に魚介類などを乗せたものである。江戸時代に江戸（現在の東京）で誕生し、ファストフードとして人気を博した。",
                "question": "寿司はどこで誕生しましたか？",
                "answer": "江戸",
            },
            {
                "context": "日本の首都は東京で、人口は約1400万人である。23区と多摩地域、島嶼部から構成されている。政治、経済、文化の中心地として機能している。",
                "question": "東京の人口は約何人ですか？",
                "answer": "約1400万人",
            },
            {
                "context": "相撲は日本の国技とされる格闘技である。土俵と呼ばれる円形の場所で、力士が相手を倒すか土俵の外に出すことで勝敗が決まる。年に6回、本場所と呼ばれる公式大会が開催される。",
                "question": "相撲の本場所は年に何回開催されますか？",
                "answer": "6回",
            },
            {
                "context": "お茶は日本文化において重要な位置を占めている。茶道は室町時代に確立され、千利休によって完成された。現在でも多くの人々が茶道を学んでいる。",
                "question": "茶道を完成させたのは誰ですか？",
                "answer": "千利休",
            },
            {
                "context": "日本の国旗は白地に赤い円を配したデザインで、日章旗または日の丸と呼ばれる。赤い円は太陽を表しており、シンプルながら印象的なデザインである。",
                "question": "日本の国旗の赤い円は何を表していますか？",
                "answer": "太陽",
            },
        ]

        random.seed(42)
        samples = random.sample(dummy_data, min(self.num_samples, len(dummy_data)))
        return samples

    def create_prompt(self, sample: Dict[str, Any]) -> str:
        """プロンプトを生成"""
        prompt = f"""以下の文章を読んで、質問に答えてください。

【文章】
{sample["context"]}

【質問】
{sample["question"]}

【回答】
簡潔に答えてください。

回答:"""
        return prompt

    def parse_response(self, response: str) -> str:
        """応答をパース"""
        # 改行や余分な空白を削除
        return response.strip().split("\n")[0].strip()

    def evaluate(self, predictions: List[str], labels: List[str]) -> Dict[str, float]:
        """評価指標を計算"""
        exact_matches = 0
        f1_scores = []

        for pred, label in zip(predictions, labels):
            # Exact Match
            if self._normalize_answer(pred) == self._normalize_answer(label):
                exact_matches += 1

            # F1スコア（文字ベース）
            f1 = self._compute_f1(pred, label)
            f1_scores.append(f1)

        exact_match = exact_matches / len(predictions)
        f1_avg = sum(f1_scores) / len(f1_scores)

        return {"exact_match": exact_match, "f1_score": f1_avg}

    def _normalize_answer(self, text: str) -> str:
        """回答を正規化"""
        import re

        # 空白を削除
        text = re.sub(r"\s+", "", text)
        # 句読点を削除
        text = re.sub(r"[、。，．,.]", "", text)
        # 小文字化
        text = text.lower()
        return text

    def _compute_f1(self, prediction: str, ground_truth: str) -> float:
        """文字ベースのF1スコアを計算"""
        pred_chars = set(self._normalize_answer(prediction))
        truth_chars = set(self._normalize_answer(ground_truth))

        if len(pred_chars) == 0 or len(truth_chars) == 0:
            return 0.0

        common = pred_chars & truth_chars
        if len(common) == 0:
            return 0.0

        precision = len(common) / len(pred_chars)
        recall = len(common) / len(truth_chars)
        f1 = 2 * (precision * recall) / (precision + recall)

        return f1

    def get_label(self, sample: Dict[str, Any]) -> str:
        """サンプルから正解ラベルを取得"""
        return sample["answer"]
