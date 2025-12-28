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
        """JSONまたはJSONLファイル、またはHugging Faceからデータを読み込む、なければダミーデータを生成"""
        # 1. ローカルファイルからの読み込みを試みる
        data_path = self.config.get("data_path", "data/jglue/jsquad.json")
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
                        loaded = json.load(f)
                        # SQuAD形式（data.data[].paragraphs[].qas[]）の場合
                        if isinstance(loaded, dict) and "data" in loaded:
                            for article in loaded["data"]:
                                for paragraph in article.get("paragraphs", []):
                                    context = paragraph.get("context", "")
                                    for qa in paragraph.get("qas", []):
                                        answers = qa.get("answers", [])
                                        answer_text = (
                                            answers[0]["text"] if answers else ""
                                        )
                                        data.append(
                                            {
                                                "context": context,
                                                "question": qa.get("question", ""),
                                                "answer": answer_text,
                                                "id": qa.get("id", ""),
                                            }
                                        )
                        else:
                            data = loaded if isinstance(loaded, list) else [loaded]

                if data and len(data) > 0:
                    # データの正規化
                    normalized_data = []
                    for item in data:
                        # answersがリスト形式の場合に対応
                        answer = item.get("answer", "")
                        if isinstance(answer, list) and answer:
                            answer = (
                                answer[0]
                                if isinstance(answer[0], str)
                                else answer[0].get("text", "")
                            )
                        elif isinstance(answer, dict):
                            answer = answer.get("text", "")

                        normalized = {
                            "context": item.get("context", ""),
                            "question": item.get("question", ""),
                            "answer": answer,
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
                    # answersがリスト形式の場合に対応
                    answer = item.get("answer", item.get("answers", ""))
                    if isinstance(answer, list) and answer:
                        # リストの中身もチェック
                        if isinstance(answer[0], dict):
                            answer = answer[0].get("text", "")
                        else:
                            answer = str(answer[0])
                    elif isinstance(answer, dict):
                        answer = answer.get("text", "")
                    else:
                        answer = str(answer) if answer else ""

                    normalized = {
                        "context": item.get("context", ""),
                        "question": item.get("question", ""),
                        "answer": answer,
                    }
                    normalized_data.append(normalized)

                random.seed(42)
                samples = random.sample(
                    normalized_data, min(self.num_samples, len(normalized_data))
                )
                return samples

        # データが取得できない場合はエラー
        raise FileNotFoundError(
            f"Failed to load data for JSQuAD benchmark. "
            f"Please check if the data file exists at {data_path} or "
            f"if the Hugging Face dataset '{self.config.get('huggingface_dataset')}' is accessible."
        )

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
        """評価指標を計算（SQuAD v2.0の公式評価スクリプトに基づく）"""
        exact_matches = 0
        f1_scores = []

        for pred, label in zip(predictions, labels):
            # Exact Match（正規化後の完全一致）
            if self._normalize_answer(pred) == self._normalize_answer(label):
                exact_matches += 1

            # F1スコア（トークンベース - SQuAD公式と同じ）
            f1 = self._compute_f1(pred, label)
            f1_scores.append(f1)

        exact_match = exact_matches / len(predictions) if len(predictions) > 0 else 0.0
        f1_avg = sum(f1_scores) / len(f1_scores) if len(f1_scores) > 0 else 0.0

        return {"exact_match": exact_match, "f1_score": f1_avg}

    def _normalize_answer(self, text: str) -> str:
        """回答を正規化（SQuAD v2.0の公式実装に基づく）"""
        import re
        import string

        def remove_articles(text):
            # 日本語には冠詞がないので、英語の冠詞のみ削除
            regex = re.compile(r"\b(a|an|the)\b", re.UNICODE)
            return re.sub(regex, " ", text)

        def white_space_fix(text):
            return " ".join(text.split())

        def remove_punc(text):
            # 句読点を削除
            exclude = set(string.punctuation)
            # 日本語の句読点も追加
            exclude.update(["、", "。", "，", "．"])
            return "".join(ch for ch in text if ch not in exclude)

        def lower(text):
            return text.lower()

        return white_space_fix(remove_articles(remove_punc(lower(text))))

    def _get_tokens(self, text: str) -> List[str]:
        """テキストをトークンに分割（日本語対応）"""
        if not text:
            return []
        normalized = self._normalize_answer(text)

        # 日本語の場合は文字単位、英語の場合はスペース分割
        # スペースで分割できる場合はスペース分割（英語）
        if " " in normalized:
            return normalized.split()
        # それ以外は文字単位（日本語）
        else:
            return list(normalized)

    def _compute_f1(self, prediction: str, ground_truth: str) -> float:
        """トークンベースのF1スコアを計算（SQuAD v2.0の公式実装）"""
        import collections

        gold_toks = self._get_tokens(ground_truth)
        pred_toks = self._get_tokens(prediction)

        common = collections.Counter(gold_toks) & collections.Counter(pred_toks)
        num_same = sum(common.values())

        if len(gold_toks) == 0 or len(pred_toks) == 0:
            # どちらかが空の場合、一致すればF1=1、そうでなければF1=0
            return int(gold_toks == pred_toks)

        if num_same == 0:
            return 0.0

        precision = 1.0 * num_same / len(pred_toks)
        recall = 1.0 * num_same / len(gold_toks)
        f1 = (2 * precision * recall) / (precision + recall)

        return f1

    def get_label(self, sample: Dict[str, Any]) -> str:
        """サンプルから正解ラベルを取得"""
        answer = sample["answer"]
        # リスト形式の場合は最初の要素を取得
        if isinstance(answer, list) and answer:
            if isinstance(answer[0], dict):
                return answer[0].get("text", "")
            else:
                return str(answer[0])
        elif isinstance(answer, dict):
            return answer.get("text", "")
        return str(answer) if answer else ""
