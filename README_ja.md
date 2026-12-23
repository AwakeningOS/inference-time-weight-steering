# Inference-Time Weight Steering（日本語ガイド）

**[English README](./README.md)** | **[Hugging Face 重み公開ページ](https://huggingface.co/AwakeningOS/inference-time-weight-steering)** | **[論文 (alphaXiv)](https://www.alphaxiv.org/abs/2612.inference-time-weight-steering)** | **[アーカイブ (Zenodo)](https://doi.org/10.5281/zenodo.25553984)**

問題を解く前の短いウォームアップ段階で、順伝播の反応だけから凍結済みTransformerの重みを事前微調整する **「本体比0.2%の外付け制御回路（LLM用のカフェイン・スイッチ）」** の実行パッケージです。

---

## 概要

### 効能（何が起きるか）
* **手持ち知識の引き出し力を底上げ：** もともとモデルが持っている知識を引き出しやすい状態に整え、初見文章の予測損失と一般常識テストの正答率を底上げします（公開58Mモデル・17万問ゼロショット評価で `+0.48pt`）。
* **推論前のウォームアップ覚醒：** 本番の推論を回す前に、ウォームアップ用の文章で `1〜3セット`（1セット＝順伝播8ステップの重み微調整）効かせてから推論します。
* **一瞬で100%元に戻るリセット：** `.reset()` を呼ぶだけで、全84個の重み行列が初期の凍結重み `W_0` へビット単位で100%厳密に復帰します。

### 強み
* **運用時は言語モデル本体の逆伝播ゼロ：** 一度育てた外付け回路を使うとき（ウォームアップ操縦＋推論）には、言語モデル本体の逆伝播を一切使いません。
* **回答フォーマットが壊れない：** その場で通常の追加逆伝播（オンラインSGD等）をかけると直前の文体に引っ張られて出力形式が崩れやすいのに対し、出力の型を保ったまま基礎集中力だけを底上げします。
* **完成済みモデル向けに後から育成可能：** 事前学習に最初から並走させなくても、凍結後のモデルに対して少量のテキストで専用回路を事後訓練（後付け育成）できます。
* **GPU / CPU 両対応：** Linux + NVIDIA GPU 環境では高速な Triton 融合カーネルを自動使用し、Triton 未導入環境や CPU / macOS / Windows ではそのまま純粋な PyTorch 実装で動作します。

### 注意点（使い方のルール）
* **記憶装置ではなくカフェイン：** 新しい事実や知識を重みに暗記させる効果はありません。知識の書き込みではなく一時的なブースターとして使います。
* **1〜3セットで止めて使い終わったらリセットする：** 効き目のピークは `3セット目`（計24ステップ）です。リセットせずに `8〜16セット` 連続で積み重ねると、同じ重み方向が過剰蓄積して出力が崩れる（「カフェイン中毒」状態になる）ため、使い終わったら `.reset()` で元の重みに戻してください。
* **育成時と運用時の違い：** 学習済み回路を動かす運用時はLM逆伝播ゼロですが、新しいモデル向けに専用回路を新しく育てる場合（`train_controller.py`）には、第1段階の模倣学習で教師勾配（逆伝播）を使い、続けて第2段階の強化学習を行います。
* **対応モデル：** Hugging Face で公開している学習済み重みは論文の `58M` パラメータ（12層・8ヘッド）Llama型モデル用です。別モデル向けに新規訓練する場合は標準マルチヘッド注意（`num_key_value_heads == num_attention_heads`）の `LlamaForCausalLM` に対応しています。

---

## 導入方法・動かし方

### 1. インストール
```bash
git clone https://github.com/AwakeningOS/inference-time-weight-steering.git
cd inference-time-weight-steering
pip install -e .
```
（※ Linux + CUDA GPU で Triton 高速カーネルも使う場合：`pip install -e ".[triton]"`）

### 2. デモを1コマンドで動かす
Hugging Face から 58M ベースモデルと学習済み外付け回路を自動ダウンロードし、`通常時（OFF）` → `ウォームアップ操縦後（ON・2セット）` → `リセット復帰（reset）` までを順番に実行します。
```bash
python demo.py
```
* セット数を変えて試す（1〜3セット推奨）：`python demo.py --sets 3`
* 連続14セットの効かせすぎ（崩壊）と `.reset()` による100%即復帰を確認する：`python demo.py --show-overdose`

### 3. Pythonコード／推論ハーネスに組み込む
普段はそのまま動かし、必要な場面の前だけ `.steer()` → 推論 → `.reset()` で挟みます。

```python
from weight_steering import SteeredLM

# 1. Hugging Face から凍結ベースモデル＋外付け制御回路をロード
lm = SteeredLM.from_pretrained("AwakeningOS/inference-time-weight-steering")

# 2. 通常時（OFF）：無改造の重みのまま生成
prompt = "Emma packed an umbrella because dark clouds covered the sky. When the rain started,"
print("[OFF]", lm.generate(prompt))

# 3. ブースターON：本番推論の前にウォームアップ文で 1〜3 セット重みを微調整
warmup_passages = [
    "Water expands slightly as it freezes into solid ice because hydrogen bonds form an open hexagonal lattice.",
    "Plants absorb carbon dioxide through microscopic pores on the underside of their leaves called stomata.",
]
res = lm.steer(warmup_passages, sets=2)
print(f"重み更新完了: {res.steps_applied} ステップ (相対変位: {res.relative_displacement:.5f})")

# 4. 微調整された重みで推論・損失評価
print("[ON] ", lm.generate(prompt))

# 5. 使い終わったら元の重み W_0 へ 100% ビット一致でリセット
lm.reset()
assert lm.is_baseline_exact()
```

### 4. 同梱されている学習済み回路を切り替える
`SteeredLM.from_pretrained(..., variant="...")` または `demo.py --variant ...` で切り替えられます。
* `"posthoc_rl"`（デフォルト）：凍結済み58Mモデルに後から外付け育成した回路（模倣学習＋強化学習）
* `"posthoc_imitation"`：後付け育成の模倣学習＋ゲイン校正のみ
* `"cotrained_rl_seed1"` / `"cotrained_rl_seed2"` / `"cotrained_rl_seed3"`：事前学習並走＋強化学習（3シード）
* `"cotrained_imitation"`：事前学習並走の模倣学習＋ゲイン校正のみ

### 5. 手元のテキストから専用回路を新しく育てる
`.txt` または `.jsonl`（`{"text": "..."}`）を用意して、模倣学習 → ゲイン・歩幅校正 → 強化学習を一括実行できます。

```bash
python train_controller.py \
  --model AwakeningOS/inference-time-weight-steering \
  --corpus examples/sample_passages.jsonl \
  --imitation-steps 1000 \
  --calibration-windows 128 \
  --rl-updates 100 \
  --output-dir ./my_controller
```

---

## ライセンス

Apache License 2.0
