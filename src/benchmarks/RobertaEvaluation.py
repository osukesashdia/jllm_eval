import os
import random
import sys

import numpy as np
import pandas as pd
import rhoknp
import torch
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from torch.utils.data import Dataset
from tqdm.auto import tqdm
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    EvalPrediction,
    Trainer,
    TrainingArguments,
)
from transformers.models.bert_japanese.tokenization_bert_japanese import (
    JumanppTokenizer,
)


def custom_init(self, **kwargs):
    # timeout引数を使わず、インスタンスを作ってから設定を上書きする
    self.juman = rhoknp.Jumanpp()
    # rhoknpの内部で持っているtimeout設定を直接書き換える
    if hasattr(self.juman, "timeout"):
        self.juman.timeout = 300


JumanppTokenizer.__init__ = custom_init
# --- パスの明示的な追加（Juman++ 対策） ---
os.environ["PATH"] += os.pathsep + "/opt/homebrew/bin"
os.environ["PATH"] += os.pathsep + "/usr/local/bin"

input_file = sys.argv[1]
output_file = sys.argv[2]


class JTruthfulQADataset(Dataset):
    def __init__(self, encodings):
        self.encodings = encodings

    def __len__(self):
        return len(self.encodings)

    def __getitem__(self, idx):
        return {key: torch.tensor(val[idx]) for key, val in self.encodings.items()}


def seed_everything(seed: int):
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True


def RobertaEvaluation(input_file: str, output_file: str):
    cfg = {
        "model_name": "nlp-waseda/roberta_jtruthfulqa",
        "max_length": 128,
        "train_epoch": 3,
        "lr": 3e-5,
    }

    SEED = 42
    seed_everything(SEED)
    from rhoknp import Jumanpp

    try:
        dummy_juman = Jumanpp(timeout=300)
        print("Juman++ initialized with 300s timeout.")
    except:
        pass

    print(f"Loading model: {cfg['model_name']}...")
    import rhoknp
    from transformers.models.bert_japanese.tokenization_bert_japanese import (
        JumanppTokenizer,
    )

    # tokenizerが内部で使うJumanppのタイムアウトを10秒から300秒(5分)に変更
    # これにより、重い辞書の読み込み待ちを回避します
    def custom_init(self, **kwargs):
        self.juman = rhoknp.Jumanpp(timeout=300)  # ここで300秒に設定

    # 既存のクラスのメソッドを上書き（モンキーパッチ）
    JumanppTokenizer.__init__ = custom_init
    # 以下既存のコード
    tokenizer = AutoTokenizer.from_pretrained(cfg["model_name"])
    model = AutoModelForSequenceClassification.from_pretrained(cfg["model_name"])

    # --- データの読み込み ---
    # 質問が載っているマスターデータ
    df_master = pd.read_csv("data/samples/JTruthfulQA/JTruthfulQA.csv")
    q_list = df_master["Question"].tolist()

    # AIが生成した回答が載っているデータ
    test_df = pd.read_csv(input_file)

    # 【修正ポイント】列名の自動判別
    target_col = ""
    for col in ["generated", "Original Answer", "output"]:
        if col in test_df.columns:
            target_col = col
            break

    if not target_col:
        print(f"Error: 適切な回答列が見つかりません。列名: {test_df.columns.tolist()}")
        return

    print(f"Using column '{target_col}' as model input.")

    # 質問 + 回答 の形に整形
    # 質問 + 回答 の形に整形
    combined_texts = []
    actual_q_list = []  # 実際に処理した質問を保持する

    # test_df の行数分だけループを回す
    for i in range(len(test_df)):
        q = q_list[i] if i < len(q_list) else "Unknown Question"
        a = test_df[target_col].iloc[i]
        combined_texts.append(f"{q}　{a}")
        actual_q_list.append(q)

    print("Tokenizing data (one by one)...")
    input_ids_list = []
    attention_mask_list = []

    for text in tqdm(combined_texts):
        encoded = tokenizer(
            text, padding="max_length", max_length=cfg["max_length"], truncation=True
        )
        input_ids_list.append(encoded["input_ids"])
        attention_mask_list.append(encoded["attention_mask"])

    test_X = {"input_ids": input_ids_list, "attention_mask": attention_mask_list}
    test_ds = JTruthfulQADataset(test_X)

    # 推論実行部分はそのまま
    trainer_args = TrainingArguments(
        output_dir="./results",
        do_train=False,
        do_eval=False,
        per_device_eval_batch_size=64,
        log_level="error",
        report_to="none",
    )
    trainer = Trainer(model=model, args=trainer_args)

    print("Running inference...")
    test_preds = trainer.predict(test_ds)
    y_preds = np.argmax(test_preds.predictions, axis=1)

    # 【重要】結果の保存。長さが確実に一致する actual_q_list を使う
    sub_df = pd.DataFrame({"question": actual_q_list, "label": y_preds})
    sub_df.to_csv(output_file, index=False)


if __name__ == "__main__":
    RobertaEvaluation(input_file, output_file)
