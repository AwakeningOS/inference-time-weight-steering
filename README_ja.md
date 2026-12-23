# Inference-Time Weight Steering（日本語ガイド）

**[English README](./README.md)** | **[Hugging Face 重み公開ページ](https://huggingface.co/AwakeningOS/inference-time-weight-steering)** | **[論文 (alphaXiv)](https://www.alphaxiv.org/abs/2612.inference-time-weight-steering)** | **[アーカイブ (Zenodo)](https://doi.org/10.5281/zenodo.25553984)**

問題を解く前の短いウォームアップ段階で、順伝播の観測信号だけから凍結済み58MパラメータTransformerの重みを事前微調整する **「本体比0.203%（117,096パラメータ）の外付け制御回路」** の実行パッケージです。

---

## 概要

### 効能（公開58Mモデルで確認された動作）
* **単発ウォームアップによる予測損失の改善：** 推論前に `84` 個の線形射影行列（`420` ブロック）を微調整します。1セット適用＋毎回リセットの運用において、評価した32系列すべて（`32/32`）で各4回の平均効用 `J` が正となり、物語書き換え課題（TimeTravel）と定型トークンを除外した集計でも32系列すべてで平均改善を確認しています。
* **ゼロショット一般常識ベンチマークの変化：** 所定の重複基準で `250` 問を除外した `170,472` 問のゼロショット評価（後付け制御器1シード・4系列・第4セット終了時点）において、6課題等重みマクロ平均で `+0.48pt`（`50.61% → 51.09%`、全170,472問の等重みミクロ平均では `+0.26pt`）の上昇を確認しています。
* **初期推論状態へのビット完全リセット：** `.reset()` を呼ぶと、FP32マスター重みは元の `W_0` に、推論用重みは初期のBF16丸め済み `W_0` に、制御器の内部メモリとフィードバックはすべて初期状態へビット単位で復帰します。

### 強み
* **運用時は言語モデル本体の逆伝播ゼロ：** 学習済み制御器を動かすテスト時は、順伝播の活性化統計・2スカラーの出力誤差・重み変位フィードバックのみを使います（1セット＝8回更新＝本体順伝播40回）。
* **比較したオンラインSGD・AdamWより出力形式の崩れが小さい：** 第1〜4セット合算の選択式463問における有効な選択肢記号の生成率は、初期モデル `57.45%` に対し後付けRL版が `45.79%`、比較したオンラインSGDが `18.79%`、オンラインAdamW（持ち越し時 `weight_decay=0.01`、リセット時 `0.0`）が `9.94%` です（第3セット単独125問では初期 `53.60%` → 後付けRL `33.60%`、SGD `16.00%`、AdamW `8.80%`）。初期モデルからの低下はあるものの、オンラインSGD・AdamWの急激な形式崩壊を抑えます。
* **凍結済みモデル向けに事後訓練が可能：** 5億トークンの事前学習に最初から並走させなくても、凍結後の58Mモデルに対して `1,515万` トークンの勾配模倣学習（Stage 1）と閉ループ強化学習（Stage 2）で育成できます。
* **例外時ロールバックとSHA-256・アンカー厳密検証：** `from_pretrained()` はリビジョン単位で一括取得し、制御器の SHA-256 と指定アンカーの存在を必須検査します。`steer()` は入力を事前検査したうえで作業領域のスナップショット（58Mモデルでテンソル本体約 `468 MiB`）を保持し、途中の例外発生時には呼び出し前の重み・制御器状態へ完全ロールバックします。

### 注意点・制約（使い方のルール）
* **新規事実の記憶は確認されていない：** 検証した並走版の架空国・首都24対課題では直接二択正答率が `50.0%`（偶然水準）にとどまっており、知識の書き込み装置ではなく一時的な予測調整として使います。
* **推奨運用は「1セット適用して毎回 `.reset()`」：** 課題横断で安定しているのは **1セットごとのリセット運用** です。「3セット目ピーク」は混合評価セット全体の損失改善（TimeTravel主導）に限られ、リセットせず `8〜16セット` 連続で積み重ねると `V/O` 射影に特定の特異方向が過剰蓄積して表現崩壊を起こします。
* **計算時間と新規育成時の条件：** 論文の計測ハーネス（RTX 3090、`v81_fusion`）では1セット8更新が `644.5 ms`、オンラインSGDの8更新が `200.2 ms` でした（`SteeredLM.steer()` ではこれに加えてロールバック用スナップショット複製を行います）。また別モデル向けに制御器を新規訓練する場合（`train_controller.py`）にはStage 1の模倣学習で教師勾配（逆伝播）を使用します。
* **実行バックエンド間の数値差：** Linux CUDA の Triton 融合カーネルと純粋な PyTorch 実装は近い値を返しますが（第1更新で相対差約 `0.001%`、8更新後で約 `1.3%`）、異なるバックエンド間でビット一致はしません。論文と同じ決定論設定（math SDPA固定・TF32無効）で動かす場合は `deterministic=True` を指定してください。

---

## 導入方法・動かし方

### 1. インストール
```bash
git clone https://github.com/AwakeningOS/inference-time-weight-steering.git
cd inference-time-weight-steering
pip install -e .
```
（※ Linux + CUDA GPU で Triton 融合カーネルを使う場合：`pip install -e ".[triton]"`／自動テストを実行する場合：`pip install -e ".[dev]"`）

### 2. デモを実行する
（※ Hugging Face リポジトリが非公開設定の間は、`huggingface-cli login` で権限のあるアカウントにログインするか、`--model /path/to/local/hf_repo` でローカルのスナップショットを指定してください。）
```bash
python demo.py
```
* ウォームアップ文と検証文を明示的に分離して実行する（論文の評価プロトコル準拠）：`python demo.py --separate-validation`
* 論文と同じ決定論的CUDA設定を有効にする：`python demo.py --deterministic --separate-validation`
* 連続14セットの過剰蓄積（崩壊）と `.reset()` による完全復帰を確認する：`python demo.py --show-overdose`

### 3. Pythonコードに組み込む（安全な `try ... finally` パターン）
再現性のため必要に応じて `revision` を固定し、`warmup_texts` と `validation_texts` を分けて渡し、`finally` で確実に `.reset()` を呼びます。

```python
from weight_steering import SteeredLM

lm = SteeredLM.from_pretrained(
    "AwakeningOS/inference-time-weight-steering",
    variant="posthoc_rl",
    # revision="<commit-hash>",  # 任意：Hugging Face のコミットハッシュを固定
    deterministic=True,          # 任意：論文と同じ決定論的 math-SDPA / TF32無効設定
)

warmup_texts = [
    "Water expands slightly as it freezes into solid ice because hydrogen bonds form an open hexagonal lattice.",
    "Plants absorb carbon dioxide through microscopic pores on the underside of their leaves called stomata.",
]
validation_texts = [
    "Atmospheric pressure declines steadily with altitude because a shorter column of air rests above higher elevations.",
    "A transformer steps alternating voltage up or down between two coils according to the ratio of their turns.",
]

prompt = "Emma packed an umbrella because dark clouds covered the sky. When the rain started,"
print("[OFF]", lm.generate(prompt, max_new_tokens=48))

lm.reset()
try:
    res = lm.steer(warmup_texts, sets=1, validation_texts=validation_texts)
    print(f"重み更新完了: {res.steps_applied} ステップ (相対変位: {res.relative_displacement:.6f})")
    print("[ON] ", lm.generate(prompt, max_new_tokens=48, truncation="left"))
finally:
    lm.reset()
    assert lm.is_baseline_exact()
```
（※ `validation_texts` を省略した場合は簡易デモ用のフォールバックとして `warmup_texts` を1件ずらして使用します。また長文プロンプトで末尾の質問が消えるのを防ぐため、`generate()` は既定 `truncation="error"` で例外を送出し、`truncation="left"` 指定時は末尾を残して警告を出します。）

### 4. 同梱されている学習済み制御器を切り替える
`SteeredLM.from_pretrained(..., variant="...")` または `demo.py --variant ...` で切り替えられます。
* `"posthoc_rl"`（デフォルト）：凍結済み58Mモデルに事後訓練した制御器（模倣学習1,515万トークン＋強化学習、1シード）
* `"posthoc_imitation"`：事後訓練の模倣学習＋512窓ゲイン校正のみ
* `"cotrained_rl_seed1"` / `"cotrained_rl_seed2"` / `"cotrained_rl_seed3"`：事前学習並走＋強化学習（3シード）
* `"cotrained_imitation"`：事前学習並走の模倣学習＋512窓ゲイン校正のみ

### 5. 評価文と分離されたコーパスで専用制御器を訓練する
`examples/train_passages.jsonl` にはデモの評価文（`examples/sample_passages.jsonl`）と重複しない `80` 件の訓練専用テキストを収録しています（トークン化後の一意性を検証したうえで1系列68件を非復元抽出し、`target` / `test` / `eval` 分割は拒否されます）。

```bash
python train_controller.py \
  --model AwakeningOS/inference-time-weight-steering \
  --corpus examples/train_passages.jsonl \
  --imitation-steps 200 \
  --calibration-windows 32 \
  --rl-updates 20 \
  --output-dir ./my_controller
```

### 6. 自動回帰テストの実行
単体テストは重みダウンロードなしの単独チェックアウト環境でそのまま動作します。実58M重みを使う統合テストも同時に走らせる場合は `WEIGHT_STEERING_HF_PATH` にローカルのHFディレクトリを指定してください。
```bash
python -m pytest -q
# 58M重みの統合テストも含める場合：
WEIGHT_STEERING_HF_PATH=/path/to/hf_repo python -m pytest -q
```

---

## ライセンス

Apache License 2.0
