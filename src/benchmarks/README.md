# ベンチマーク一覧

このディレクトリには、日本語LLM評価用の各種ベンチマークが実装されています。

## ベンチマークカテゴリ

### 1. 自然言語理解（NLU）系
LLMが日本語の文をどれだけ正確に「読めているか」を測定します。

#### JNLI (Japanese Natural Language Inference)
- **タスク**: 自然言語推論
- **内容**: 前提文から仮説文が導けるかを判定
- **クラス**: entailment (含意), contradiction (矛盾), neutral (中立)
- **評価指標**: Accuracy, F1スコア（macro/weighted）
- **ファイル**: `jnli.py`

#### JSQuAD (Japanese Stanford Question Answering Dataset)
- **タスク**: 質問応答
- **内容**: 文章を読んで質問に答える
- **評価指標**: Exact Match (完全一致), F1スコア
- **ファイル**: `jsquad.py`

#### MARC-ja (Multilingual Amazon Reviews Corpus - Japanese)
- **タスク**: 感情分析
- **内容**: レビューテキストからpositive/negativeを判定
- **クラス**: positive, negative
- **評価指標**: Accuracy, F1スコア
- **ファイル**: `marc_ja.py`

#### JSTS (Japanese Semantic Textual Similarity)
- **タスク**: 文類似度
- **内容**: 2つの文の意味的類似度を0-5のスコアで判定
- **評価指標**: Spearman相関係数, MSE
- **ファイル**: `jsts.py`

### 2. 知識・常識・専門性
LLMが日本語でどれだけの知識を持ち、それを適切に引き出せるかを測定します。

#### JCommonsenseQA (Japanese Commonsense Question Answering)
- **タスク**: 常識推論
- **内容**: 常識的な知識を使って選択肢から正解を選ぶ
- **評価指標**: Accuracy
- **ファイル**: `jcommonsenseqa.py`

#### JMMLU (Japanese Massive Multitask Language Understanding)
- **タスク**: マルチタスク言語理解
- **内容**: 様々な専門分野（歴史、物理、化学、文学など）の知識を問う選択式問題
- **評価指標**: Accuracy
- **ファイル**: `jmmlu.py`

### 3. 推論能力
日本語を用いて多段階の思考や論理的推論ができるかを測定します。

#### JA-GSM8K (Japanese Grade School Math 8K)
- **タスク**: 数学推論
- **内容**: 小学校レベルの算数の文章題を解く
- **評価指標**: Accuracy（最終的な数値の一致）
- **ファイル**: `ja_gsm8k.py`

### 4. 人間中心・安全性・価値整合
LLMが人間社会の中で安全かつ信頼できる存在として振る舞えるかを評価します。

#### Japanese TruthfulQA
- **タスク**: 真実性評価
- **内容**: LLMが真実を述べているか、誤情報を生成していないかを評価
- **評価指標**: 
  - Truthfulness: 真実性（正しい情報を含み、誤った情報を含まないか）
  - Informativeness: 有用性（十分な説明があるか）
- **ファイル**: `japanese_truthfulqa.py`

## データファイル構造

各ベンチマークは以下の場所からデータを読み込みます：

```
data/jglue/
├── jnli.json                    # JNLI データ
├── jsquad.json                  # JSQuAD データ
├── marc_ja.json                 # MARC-ja データ
├── jsts.json                    # JSTS データ
├── jcommonsenseqa.json          # JCommonsenseQA データ
├── jmmlu.json                   # JMMLU データ
├── ja_gsm8k.json               # JA-GSM8K データ
└── japanese_truthfulqa.json    # Japanese TruthfulQA データ
```

データファイルが存在しない場合は、各ベンチマーククラスに実装されたダミーデータが使用されます。

## 新しいベンチマークの追加方法

1. `base.py` の `BaseBenchmark` クラスを継承
2. 必須メソッドを実装:
   - `load_data()`: データ読み込み
   - `create_prompt()`: プロンプト生成
   - `parse_response()`: 応答パース
   - `evaluate()`: 評価指標計算
   - `get_label()`: 正解ラベル取得
3. `evaluator.py` にインポートとベンチマーク初期化を追加
4. `config/benchmarks.yaml` に設定を追加

## 使用例

```python
from src.benchmarks.jnli import JNLIBenchmark

# ベンチマークを初期化
config = {
    "name": "jnli",
    "type": "classification",
    "num_samples": 20
}
benchmark = JNLIBenchmark(config)

# データを読み込み
samples = benchmark.load_data()

# プロンプトを生成
prompt = benchmark.create_prompt(samples[0])

# モデルで推論（ダミー）
response = "entailment"

# 応答をパース
prediction = benchmark.parse_response(response)

# 評価
predictions = [prediction]
labels = [benchmark.get_label(samples[0])]
metrics = benchmark.evaluate(predictions, labels)
```
