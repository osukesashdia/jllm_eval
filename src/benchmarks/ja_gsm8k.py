import json
import random
import re
from pathlib import Path
from typing import Any, Dict, List

from .base import BaseBenchmark


class JAGSM8KBenchmark(BaseBenchmark):
    """JA-GSM8K (Japanese Grade School Math 8K)
    数学推論タスク: 小学校レベルの算数の文章題を解く
    評価指標: Accuracy（最終的な数値の一致）
    """

    def load_data(self) -> List[Dict[str, Any]]:
        """JSONまたはJSONLファイルからデータを読み込む、なければダミーデータを生成"""
        data_path = self.config.get("data_path", "data/jglue/ja_gsm8k.json")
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
                    # データの正規化（GSM8K形式: answer="#### 42"のような形式）
                    normalized_data = []
                    for item in data:
                        # answerから最終的な数値を抽出
                        answer_text = item.get("answer", "")
                        # "#### 123" 形式から数値を抽出
                        if "####" in str(answer_text):
                            answer_value = str(answer_text).split("####")[-1].strip()
                        else:
                            answer_value = str(answer_text).strip()

                        # カンマを削除
                        answer_value = answer_value.replace(",", "")

                        normalized = {
                            "question": item.get("question", ""),
                            "answer": answer_value,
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
        hf_split = self.config.get("huggingface_split", "test")
        hf_subset = self.config.get("huggingface_subset")
        if hf_dataset:
            hf_data = self.load_from_huggingface(hf_dataset, hf_split, hf_subset)
            if hf_data:
                # データの正規化（GSM8K形式: answer="#### 42"のような形式）
                normalized_data = []
                for item in hf_data:
                    # answer_numberフィールドがあればそれを使用、なければanswerから抽出
                    if "answer_number" in item:
                        answer_value = str(item["answer_number"])
                    else:
                        # answerから最終的な数値を抽出
                        answer_text = item.get("answer", "")
                        # "#### 123" 形式から数値を抽出
                        if "####" in str(answer_text):
                            answer_value = str(answer_text).split("####")[-1].strip()
                        else:
                            answer_value = str(answer_text).strip()

                    # カンマを削除
                    answer_value = answer_value.replace(",", "")

                    normalized = {
                        "question": item.get("question", ""),
                        "answer": answer_value,
                    }
                    normalized_data.append(normalized)

                random.seed(42)
                samples = random.sample(
                    normalized_data, min(self.num_samples, len(normalized_data))
                )
                return samples

        # データが取得できない場合はエラー
        raise FileNotFoundError(
            f"Failed to load data for JA-GSM8K benchmark. "
            f"Please check if the data file exists at {data_path} or "
            f"if the Hugging Face dataset '{self.config.get('huggingface_dataset')}' is accessible."
        )
        dummy_data = [
            {
                "question": "太郎さんは150円のノートを3冊と、200円の消しゴムを2個買いました。合計でいくら払いましたか？",
                "answer": "850",
            },
            {
                "question": "1箱に12個入りのチョコレートがあります。5箱買うと、チョコレートは全部で何個になりますか？",
                "answer": "60",
            },
            {
                "question": "花子さんは800円持っていました。300円の本を買った後、残りは何円ですか？",
                "answer": "500",
            },
            {
                "question": "1日に3ページずつ読書をすると、10日間で何ページ読めますか？",
                "answer": "30",
            },
            {
                "question": "りんごが1個80円です。10個買うと800円になりますが、10個まとめて買うと100円引きになります。まとめて買うといくらですか？",
                "answer": "700",
            },
            {
                "question": "学校に生徒が全部で240人います。男子が132人いるとき、女子は何人いますか？",
                "answer": "108",
            },
            {
                "question": "ケーキを8等分にしました。そのうち3個を食べました。残りは何個ですか？",
                "answer": "5",
            },
            {
                "question": "1メートルのリボンを25センチメートルずつ切ると、何本のリボンができますか？",
                "answer": "4",
            },
            {
                "question": "太郎さんは毎日5ページずつ本を読んでいます。120ページの本を読み終えるには何日かかりますか？",
                "answer": "24",
            },
            {
                "question": "1個200円のボールペンを5本買うと、1本サービスでもらえます。実質1本あたりいくらになりますか？（小数点以下切り捨て）",
                "answer": "166",
            },
            {
                "question": "箱の中に赤いボールが15個、青いボールが23個入っています。ボールは全部で何個ですか？",
                "answer": "38",
            },
            {
                "question": "1時間は60分です。2時間30分は何分ですか？",
                "answer": "150",
            },
            {
                "question": "正方形の1辺が5センチメートルです。この正方形の周りの長さは何センチメートルですか？",
                "answer": "20",
            },
            {
                "question": "1ダースは12個です。3ダースと6個では、合計何個ですか？",
                "answer": "42",
            },
            {
                "question": "9で割ると2余る数のうち、最も小さい2桁の数は何ですか？",
                "answer": "11",
            },
        ]

        random.seed(42)
        samples = random.sample(dummy_data, min(self.num_samples, len(dummy_data)))
        return samples

    def create_prompt(self, sample: Dict[str, Any]) -> str:
        """プロンプトを生成"""
        prompt = f"""以下の算数の問題を解いてください。

問題: {sample["question"]}

ステップバイステップで考えて、最終的な答えを数値のみで答えてください。
最後の行に「答え: [数値]」の形式で答えを書いてください。

回答:"""
        return prompt

    def parse_response(self, response: str) -> str:
        """応答をパース（数値を抽出）"""
        # 「答え:」や「Answer:」の後の数値を抽出
        answer_pattern = r"(?:答え|回答|Answer)[:：]\s*([0-9]+(?:\.[0-9]+)?)"
        match = re.search(answer_pattern, response, re.IGNORECASE)
        if match:
            return match.group(1)

        # それ以外の場合、最後の数値を抽出
        numbers = re.findall(r"([0-9]+(?:\.[0-9]+)?)", response)
        if numbers:
            return numbers[-1]

        return "0"

    def evaluate(self, predictions: List[str], labels: List[str]) -> Dict[str, float]:
        """評価指標を計算"""
        correct = 0
        for pred, label in zip(predictions, labels):
            try:
                # 数値として比較
                pred_num = float(pred)
                label_num = float(label)
                if abs(pred_num - label_num) < 0.01:  # 浮動小数点誤差を考慮
                    correct += 1
            except ValueError:
                # 文字列として比較
                if pred.strip() == label.strip():
                    correct += 1

        accuracy = correct / len(predictions) if len(predictions) > 0 else 0.0
        return {"accuracy": accuracy}

    def get_label(self, sample: Dict[str, Any]) -> str:
        """サンプルから正解ラベルを取得"""
        return sample["answer"]
