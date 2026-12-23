# 凍結Transformerに対する順伝播のみの重み変調（日本語ガイド）

**[English README](./README.md)** | **[Hugging Face 重み公開ページ](https://huggingface.co/AwakeningOS/inference-time-weight-steering)** | **[論文 (alphaXiv)](https://www.alphaxiv.org/abs/2612.inference-time-weight-steering)** | **[アーカイブ (Zenodo)](https://doi.org/10.5281/zenodo.25553984)**

論文 **Forward-Only Weight Modulation of a Frozen Transformer: Short-Horizon Utility, Static Distillation, and Spectral Collapse**（*Yusuke Maeda, 2026*）の公式リファレンス実装および学習済み重みパッケージです。

5億トークンで事前学習した凍結済み `57.68M` パラメータ標準MHA Llamaモデル、`6` 種類の外付け重み制御器（`117,096` パラメータ、本体比 `0.203%`）、および適用後の毎クエリ追加コスト `0 ms` で動作する **校正済み固定差分パッチ** を同梱しています。

> **対応モデルの範囲：** 同梱の学習済み制御器と固定差分は、付属の `58M` 標準MHA Llamaモデル専用です（Qwen-9B・Llama-3・MoE・MLA・Mamba等の別モデルにそのまま挿すことはできません）。別モデルへ構造を移植したい場合は、設計引き継ぎ書 **[`PORTING_GUIDE_ja.md`](./PORTING_GUIDE_ja.md)**（英語版：**[`PORTING_GUIDE.md`](./PORTING_GUIDE.md)**）をそのままお使いのコーディングAIに渡してください。

---

## できること・強み・注意点（同梱58Mモデルでの実測）

### できること（効能）
* **追加適応コスト `0 ms` の固定差分パッチ（`lm.apply_static_shift()`・推奨）：** 制御器が獲得した重みの調整方向を一度だけ本体に合成（公開API実測 `120.5 ms`、GPU配列合成単体 `1.41 ms`）すれば、以後は毎クエリの追加計算ゼロで全32評価系列の予測損失を改善します（`J = +0.01126`、公式ゼロショット6課題平均 `+0.37 pt`）。
* **推論前の閉ループ・ウォームアップ（`lm.steer(warmup_texts, sets=1)`）：** 回答生成前に順伝播のみで8回重みを更新し（1セット `634.4 ms`・順伝播40回、回答生成中は固定）、単発リセット運用で全32系列の予測損失を改善します（`J = +0.01085`、ゼロショット6課題平均 `+0.51 pt`）。
* **連続更新による崩壊の診断と回復：** リセットせずに更新を持ち越した際に起きる `V/O` 射影の主成分集中を特定します。第4セットの `V/O` 第1特異成分を除去（ノルム復元）すると、低下した選択式記号の出力率が `37.74% → 70.84%` に回復し、第16セットの交差エントロピー悪化量が `95.2%` 縮小します。

### 強み（安全設計）
* **運用時は言語モデルの逆伝播ゼロ：** 固定パッチの適用も閉ループ更新も、推論運用時は言語モデルの勾配計算を行いません（※`train_controller.py` で新規制御器を訓練する Stage 1 模倣時のみ教師勾配を使用）。
* **ビット完全リセットと自動ロールバック：** `.reset()` を呼ぶだけで、操作対象の84行列（FP32マスター重みとBF16推論重み）・履歴・制御器状態が初期重み `W_0` にビット単位で完全復帰します。読込時の SHA-256 検証を強制し、更新途中で例外が起きても自動で元の状態へ戻ります。

### 注意点・限界
* **入力ごとの個別適応の優位は未立証（実用上は固定パッチを推奨）：** 全文主評価では、毎回ウォームアップするより固定パッチを事前合成する方がわずかに上回ります（`+0.01126` vs. `+0.01085`, `p = 0.0358`）。回答区間のみでは閉ループが高くなりますが、無関係な別系列の重みを移植しても同等の値（`+0.02596`）が出るため、問題ごとの個別適応効果は確認されていません。
* **新しい知識（事実）は記憶できない：** 架空の国と首都24対を読ませる記憶試験では、想起正答率は二択の偶然レベル（`50.0%`、割当反転での変化 `0/48`）のままです。
* **連続持ち越しは出力形式が崩れる：** リセットせず4セット持ち越すと、選択式463問の有効記号出力率が `57.45% → 37.74%`（自由生成正答率 `15.33% → 11.23%`、固定パッチは有効記号率 `55.51%`）へ低下します。閉ループを使う場合は1セットごとに `.reset()` してください。
* **逆伝播が使える環境なら微小学習率SGDの方が高効率：** 歩幅を校正した `効用一致SGD` は、閉ループ制御より短い計算時間（`200.2 ms`）と約 `1/24.5` の重み変化で高い損失改善（単発 `+0.01277`、4セット `+0.01781`）を達成します。

---

## 導入方法・動かし方

1. **インストール**
   ```bash
   git clone https://github.com/AwakeningOS/inference-time-weight-steering.git
   cd inference-time-weight-steering
   pip install -e .
   ```
   （※ Linux + CUDA GPU で Triton 融合カーネルを使う場合：`pip install -e ".[triton]"` ／ 自動テストを実行する場合：`pip install -e ".[dev]"`）

2. **クイックデモを実行する**
   （※ 非公開ミラーから読み込む場合は先に `huggingface-cli login` を行うか、`--model /path/to/local/hf_repo` を指定してください。）
   ```bash
   # [1] 原本 → [2] 0 ms 固定差分パッチ → [3] 閉ループ更新 → [4] 完全リセット を一括比較
   python demo.py

   # 0 ms 校正済み固定差分モードのみ実行
   python demo.py --mode static

   # 論文準拠の決定論設定＋分離検証文での閉ループ実行
   python demo.py --mode closed-loop --deterministic --separate-validation

   # 連続14セットの V/O 過剰蓄積（崩壊）と .reset() での完全復帰を確認
   python demo.py --show-overdose
   ```

3. **Pythonコードから使う（`0 ms` 固定差分 ＆ 閉ループ）**
   ```python
   from weight_steering import SteeredLM

   lm = SteeredLM.from_pretrained(
       "AwakeningOS/inference-time-weight-steering",
       variant="posthoc_rl",
       deterministic=True,
   )

   prompt = "Emma packed an umbrella because dark clouds covered the sky. When the rain started,"
   print("[OFF]   ", lm.generate(prompt, max_new_tokens=48))

   # 方法A（推奨）：初回のみ検証付き合成（API実測 ~120.5 ms）、以後は毎クエリ追加コスト 0 ms
   try:
       sres = lm.apply_static_shift()  # posthoc_rl_ep1 (校正倍率 1.25) を適用
       print(f"[STATIC] D={sres.relative_displacement:.6f} |", lm.generate(prompt, max_new_tokens=48))
   finally:
       lm.reset()
       assert lm.is_baseline_exact()

   # 方法B：単発リセットの閉ループ・ウォームアップ（順伝播のみ8回更新 / 本体順伝播40回）
   warmup_texts = [
       "Water expands slightly as it freezes into solid ice because hydrogen bonds form an open hexagonal lattice.",
       "Plants absorb carbon dioxide through microscopic pores on the underside of their leaves called stomata.",
   ]
   validation_texts = [
       "Atmospheric pressure declines steadily with altitude because a shorter column of air rests above higher elevations.",
       "A transformer steps alternating voltage up or down between two coils according to the ratio of their turns.",
   ]
   try:
       res = lm.steer(warmup_texts, sets=1, validation_texts=validation_texts)
       print(f"[STEER]  D={res.relative_displacement:.6f} |", lm.generate(prompt, max_new_tokens=48, truncation="left"))
   finally:
       lm.reset()
       assert lm.is_baseline_exact()
   ```

4. **制御器バリアントの切り替え・カスタム固定差分の抽出**
   * `variant` には `"posthoc_rl"`（既定・固定差分同梱）、`"posthoc_imitation"`、`"cotrained_rl_seed1..3"`、`"cotrained_imitation"` を指定できます。
   * 校正用データから新しく固定差分を抽出する場合は、`lm.distill_static_shift(warmup_chains, sets=1, validation_chains=val_chains)` を使用します。

5. **新規制御器の訓練と自動テスト**
   ```bash
   python train_controller.py \
     --model AwakeningOS/inference-time-weight-steering \
     --corpus examples/train_passages.jsonl \
     --imitation-steps 200 --calibration-windows 32 --rl-updates 20 \
     --output-dir ./my_controller

   # 重みダウンロード不要の単体テスト
   python -m pytest -q
   # 58M重みと固定差分の統合テスト（全11項目）
   WEIGHT_STEERING_HF_PATH=/path/to/hf_repo python -m pytest -q
   ```

---

## 別モデルへ移植したい場合（コーディングAIへの設計引き継ぎ書）

**7B〜70B級の Dense GQA（Qwen・Llama-3等）、MoE、MLA、Mamba / SSM、4bit/8bit量子化モデル** へ構造を移植したい場合は、1枚に統合した設計書 **[`PORTING_GUIDE_ja.md`](./PORTING_GUIDE_ja.md)**（英語版：**[`PORTING_GUIDE.md`](./PORTING_GUIDE.md)**）をお使いのAIに渡してください。

1. **`ArchitectureAdapter` と `BlockSpec` による構造分離**（GQAヘッド対応、束ねられた `F.linear` Expert を持つ MoE、MLA、融合射影、SSM、重み共有）
2. **MoE 未発火 Expert の誤更新防止**（発火ゼロでも重み特徴とバイアスから生じる非ゼロ更新候補 `RMS 0.00117〜0.00419` の完全マスクと Router 初期凍結）
3. **ホスト VRAM（100 GB超）と制御器内 Attention（$O(U^2)$）の爆発回避**（ブロック逐次計算、差分のみの保持、階層型集約）
4. **重み更新・リセット時のキャッシュ無効化、量子化 `W_0 + 高精度DeltaW` 構成、`0 ms` 固定差分との比較、全11項目の合格チェックリスト**

---

## 検証データ・対照条件サマリー（論文 v4 対応）

| 条件 | 全文 `J`（32系列） | 厳格非物語 `J` | 探索・回答区間 `J` | RTX 3090 適応時間 | 固定463問 有効記号率 / 正答率 | 公式ゼロショット 170,472問（6種 / ミクロ / 4種） |
|---|---:|---:|---:|---|---:|---:|
| 無操作原本（`W_0`） | `+0.00000` | `+0.00000` | `+0.00000` | `0 ms/query` | `57.45%` / `15.33%` | `50.61%` / `61.44%` / `51.23%` |
| **校正済み固定差分 Ep.1（`1.25x`）** | **`+0.01126`** | `+0.00528` | `+0.02151` | 合成後 **`0 ms/query`** | **`55.51%`** / `14.69%` | `+0.37` / `+0.12` / `+0.07 pt` |
| 閉ループ `posthoc_rl`（単発リセット） | `+0.01085` | **`+0.00544`** | **`+0.02616`** | `634.4 ms`（順伝播40回） | `52.59%` / `14.85%` | **`+0.51`** / `+0.11` / **`+0.10 pt`** |
| 閉ループ `posthoc_rl`（4セット持ち越し） | `+0.01520` | `+0.00034` | `+0.04612` | `629.4 ms/set` | `37.74%` / `11.23%` | `+0.48` / **`+0.26`** / `-0.26 pt` |
| 効用一致 SGD（4セット, `lr=1.43e-3`） | `+0.01781` | `+0.00933` | — | `200.2 ms`（順/逆8回） | `52.38%` / `13.17%` | `+0.21` / `+0.05` / `+0.00 pt` |

* **パラメータ数と計測時間の内訳：** 制御器は総計 `117,096` パラメータ（共有288パラメータ局所更新網を含む；非ゲート決定論書き込み経路の有効係数は `116,226`）。固定差分はRL訓練分割の16系列（評価32系列と非重複、後付け1シード）から校正（等倍 `1.0x` は `J = +0.00937`、`V/O` 限定は等倍で約20%・`D = 0.01095` 揃えで約14.4%低下）。RTX 3090での初回適用はGPU常駐FP32合成単体 `1.41 ms`（`+72.0 MiB`）、GPU辞書渡し `12.5 ms`（`+924.1 MiB`）、SHA-256検証付き公開API実測平均 `120.5 ms`（一時最大 `+960.1 MiB`）、閉ループ公開API平均は `681.8 ms`（一時 `+965.6 MiB`）です。
* **回答区間の探索対照：** 厳格非物語マスクでは閉ループと第1セット固定差分に有意差は検出されません（`p_Holm = 0.665`）。`Answer:` 以降の回答区間のみでは閉ループ単発が上回りますが（`+0.02616` vs. `+0.02151`、30/32系列；非物語 `+0.02269` vs. `+0.01903`；項目等重み `B-L` は `+0.02571` vs. `+0.02720`）、隣接別系列の重み移植でも `+0.02596`（29/32系列）が残り、第3セット等倍固定では `+0.03793`（変位2.44倍）となり、回答先頭1トークンでは第1セット固定が上回り（`+0.03388` vs. `+0.02539`）、設問との4トークン連続一致箇所を除くと閉ループ単発の優位は検出されません（`+0.01607` vs. `+0.01744`）。
* **逆伝播対照とスペクトル詳細：** `効用一致SGD` は単発リセット `lr=0.00253`（`0.00252548`, `J = +0.01277`, `D = 0.00100`）、4セット持ち越し `lr=0.00143`（`0.00143301`, `D = 0.00160`, 有効記号率 第1セット `54.75%` → 第4セット `52.38%`）で別校正しています。高学習率の通常SGD（`lr=0.1`）・通常AdamW（`lr=1.78e-4`、持ち越し `weight_decay=0.01`）は第1セット有効記号率が `5.67%` / `1.62%` へ急落します。制御器の1歩目変位は336行列中195行列が数値ランク `512`（全体 `506〜512`、ブロック単位 `64`）のほぼフルランクであり、持ち越しで `V/O` 第1成分比が `60.0%`（第1セット）→ `67.3%`（第4セット、非物語 `-0.01009`）→ `78.6%`（第16セット）へ集中します。第4セット主方向のノルム復元除去により、第16セットの超過交差エントロピーは48件で `95.24%`、全1,024件で `95.17%` 縮小します（第4セット自由生成正答率は `11.23% → 14.31%` で原本 `15.33%` 未満）。

---

## 引用・ライセンス

```bibtex
@article{maeda2026weightsteering,
  title   = {Forward-Only Weight Modulation of a Frozen Transformer: Short-Horizon Utility, Static Distillation, and Spectral Collapse},
  author  = {Maeda, Yusuke},
  year    = {2026},
  url     = {https://www.alphaxiv.org/abs/2612.inference-time-weight-steering},
  doi     = {10.5281/zenodo.25553984}
}
```

Apache License 2.0
