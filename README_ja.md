# 凍結Transformerに対する順伝播のみの重み変調（日本語ガイド）

**[English README](./README.md)** | **[Hugging Face 重み公開ページ](https://huggingface.co/AwakeningOS/inference-time-weight-steering)** | **[論文 (alphaXiv)](https://www.alphaxiv.org/abs/2612.inference-time-weight-steering)** | **[アーカイブ (Zenodo)](https://doi.org/10.5281/zenodo.25553984)**

論文 **Forward-Only Weight Modulation of a Frozen Transformer: Short-Horizon Utility, Static Distillation, and Spectral Collapse**（*Yusuke Maeda, 2026*）の公式リファレンス実装および学習済み重みパッケージです。

凍結済み `57.68M` パラメータ標準MHA Llamaモデル、`6` 種類の外付け重み制御器（`117,096` パラメータ、うち共有局所更新網 `288` パラメータを含む；本体比 `0.203%`、非ゲート決定論書き込み経路では `116,226` パラメータが関与）、および制御器が獲得した変調方向を事前合成して **適用後の毎クエリ追加適応コスト `0 ms` で使える校正済み固定差分** を同梱しています。

> **対応モデルの範囲：** 同梱の学習済み制御器と固定差分は、付属の `58M` 標準MHA Llamaモデル専用です（Qwen-9B・Llama-3・MoE・MLA・Mamba等の別モデルにそのまま挿して使うことはできません）。別モデルへ構造を移植・改造したい場合は、統合設計書 **[`PORTING_GUIDE_ja.md`](./PORTING_GUIDE_ja.md)**（英語版：**[`PORTING_GUIDE.md`](./PORTING_GUIDE.md)**）をそのままお使いのコーディングAIに渡してください。

---

## 概要（同梱58Mモデルでの実測結果）

### 2つの動作モード
1. **校正済み固定差分モード（`lm.apply_static_shift()`・追加適応ゼロ運用に推奨 / 適用後の毎クエリ適応コスト `0 ms`）：**
   * RL訓練分割から取った16系列（評価32系列とは厳密に非重複、後付け学習1シード）の第1セット終了時変位を平均し、校正倍率 `1.25` を掛けた重み差分を事前マージします。一度適用した後は毎クエリの適応順伝播が **`0` 回（`0 ms`）** になります。初回の適用時間（RTX 3090実測）は、GPU常駐FP32配列の合成単体で平均 `1.41 ms`（追加割当 `+72.0 MiB`）、GPU上の差分辞書渡しで `12.5 ms`（`+924.1 MiB`）、SHA-256検証・ディスク読込・有限値検査・BF16反映まで行うローカル `lm.apply_static_shift()` API全体で平均 `120.5 ms`（一時スナップショット込み最大 `+960.1 MiB`）です。
   * 評価32系列の**全文平均効用 `J = +0.01126`**（対ベース `32/32` 系列で正；物語書き換え `TimeTravel` 除外で `+0.00680`、さらに定型トークン除外で `+0.00528`）を達成し、主評価である全文比較では毎話ウォームアップを行う閉ループ単発リセットをわずかに上回ります（`20/32` 系列で勝利、両側 Wilcoxon `p = 0.0358`；等倍 `1.0x` 平均差分では `J = +0.00937`）。
   * 固定 `463` 問の選択式パネルで有効記号生成率 **`55.51%`**（原本 `57.45%`、自由生成正答率 `14.69%` vs. 原本 `15.33%`）を維持し、重複除外後の公式ゼロショット `170,472` 問でも6課題マクロ **`+0.37pt`**（全問ミクロ `+0.12pt`、`EWoK`・`GlobalPIQA` 除外の4課題マクロ `+0.07pt`）と全集計でプラスを維持します。
2. **閉ループ・ウォームアップモード（`lm.steer(warmup_texts, sets=1)`）：**
   * 推論前のウォームアップ段階で順伝播の活性統計・2スカラー出力誤差・変位フィードバックのみを使い、`8` 回の重み更新を実行します（RTX 3090で内部計測 `634.4 ms` / 公開API平均 `681.8 ms`、本体順伝播 `40` 回・逆伝播 `0` 回、一時メモリ `+965.6 MiB`）。
   * 単発リセット運用で全文 **`J = +0.01085`**（全集計マスクで対ベース `32/32` 系列が正；`TimeTravel` 除外 `+0.00635`、両方除外 `+0.00544`）、固定 `463` 問の第1セット有効記号率 `52.59%`（自由生成正答率 `14.85%`）、公式ゼロショット `170,472` 問で6課題マクロ `+0.51pt`（ミクロ `+0.11pt`、4課題マクロ `+0.10pt`）。
   * **探索的な回答区間対照（入力固有適応ではなく再利用可能な変調方向）：** 事前指定のBF16全文主評価では第1セット校正済み固定差分がわずかに上回り（`+0.01126` vs. `+0.01085`）、厳格非物語マスクでは有意差が検出されません（`+0.00528` vs. `+0.00544`、Holm `p = 0.665`）。事後探索として正解続きを与えた **`Answer:` 以降の回答区間のみ** を同じ倍率で採点すると、第1セット固定差分に対しては閉ループ単発が上回りますが（全1,024件で `+0.02616` vs. `+0.02151`、`30/32` 系列；非物語704件で `+0.02269` vs. `+0.01903`、`23/32` 系列；項目等重みの `B-L` は `+0.02571` vs. `+0.02720`）、隣接する別系列の更新を移植しても `+0.02596`（`29/32` 系列）が残り、第3セット固定差分では `+0.03793`（変位量2.44倍）となり、回答先頭1トークンでは第1セット固定差分が上回り（`+0.03388` vs. `+0.02539`）、設問との4トークン連続一致箇所を除くと優位が確認できなくなる（`+0.01607` vs. `+0.01744`）ため、個別入力への閉ループ適応利得は未確定です。

### 強みと安全設計
* **運用時は言語モデルの逆伝播ゼロ：** 固定差分・閉ループともに推論運用時は言語モデルの勾配計算を行いません（`train_controller.py` による新規制御器の Stage 1 模倣訓練時のみ教師勾配を使用）。
* **ビット完全リセットと例外ロールバック：** `.reset()` で対象84射影行列のFP32マスター重み・BF16丸め推論重み（FP32容器保持）・変位履歴バッファ・制御器状態を初期状態へビット単位で復元します（埋め込み層やRMSNormなど非対象パラメータは操作しません）。登録済み制御器と固定差分の SHA-256 およびアンカー存在検証を強制し、`steer()` / `apply_static_shift()` 途中の例外発生時も呼び出し前の状態へ完全ロールバックします。

### 注意点・限界（実験で判明した事実）
* **再利用可能な変調方向と固定差分蒸留：** 第1セット固定差分を `V/O` の24行列に限定すると等倍で約20%（`+0.00937 -> +0.00748`、変位量 `D = 0.01095` 揃えでも約14.4%）効用が低下します。全文平均効用を追加適応ゼロで得る用途には `apply_static_shift()` が適しており、回答区間の第1セット固定差分に対する探索的な優位も別系列移植で維持され、設問一致部を除くと検出されません。
* **オンライン逆伝播との比較：** 微小学習率の `効用一致SGD` は条件ごとに別校正した学習率を用い、単発リセット（`lr=0.00253`［`0.00252548`］）で `J = +0.01277`（対RLで Holm `p = 0.00154`, `D = 0.00100`）、4セット持ち越し（`lr=0.00143`［`0.00143301`］）では後付けRLの約 `1/24.5` の重み変位（`D = 0.00160` vs. `0.03909`）で `J = +0.01781`（対RL `+0.01520`、Holm `p = 0.0740`）・有効記号率 第1セット `54.75%` / 第4セット `52.38%` を達成します（旧基準計測で8更新 `200.2 ms`）。一方、大学習率の `通常SGD`（`lr=0.1`）や `通常AdamW`（`lr=1.78e-4`、持ち越し `weight_decay=0.01`）は損失を大きく下げる（`J = +0.25` / `+0.30`）代償として、第1セット時点で有効記号率が `5.67%` / `1.62%` まで急落します。
* **継続持ち越しの課題依存性とスペクトル崩壊：** `288` パラメータ要素別局所更新網の1歩目の変位行列は**ほぼフルランク**（336行列中195行列が数値ランク `512`、全体 `506〜512`・中央値 `512`、ヘッドブロック単位 `64`）でありつつ初手から `V/O` 第1成分比 `60.8%` の集中を持ち、第1セット終了以降もリセットせず持ち越すと `V/O` 第1特異成分への集中が進みます（第1セット `60.0%`・有効ランク `9.03` → 第4セット `67.3%`・`6.74` → 第16セット `78.6%`・`2.70`）。非物語704問は第4セットでマイナス（`-0.01009`、有効記号率 `37.74%`）に転じ、長期持ち越しで隠れ表現が類似化します。第4セットの `V/O` 第1特異成分を除去（ノルム復元）すると、固定463問の第4セット有効記号率が `37.74% → 70.84%` へ回復（自由生成正答率は `11.23% → 14.31%` で原本 `15.33%` 未満）し、第16セットの**ベースに対する交差エントロピー悪化量**が `95.2%` 縮小します（48件パネルで `95.24%`、全1,024件トークン加重でも `95.17%`）。
* **本実験条件での新規対応関係の記憶不成立：** 架空の国と首都 `24` 対の直接二択正答率は、RL前の校正済み模倣段階・RL後ともに `50.0%`（割当反転による選択変化 `0/48`、組内共通変位成分 `約99.67〜99.80%`）です。

---

## 導入方法・動かし方

### 1. インストール
```bash
git clone https://github.com/AwakeningOS/inference-time-weight-steering.git
cd inference-time-weight-steering
pip install -e .
```
（※ Linux + CUDA GPU で Triton 融合カーネルを使う場合：`pip install -e ".[triton]"`／自動テストを実行する場合：`pip install -e ".[dev]"`）

### 2. クイックデモを実行する
（※ Hugging Face リポジトリが非公開監査モードの間は、`huggingface-cli login` を行うか `--model /path/to/local/hf_repo` を指定してください。）
```bash
# [1] 原本 → [2] 0 ms 校正済み固定差分 → [3] 閉ループ更新 → [4] 完全リセット を一括比較
python demo.py

# 0 ms 校正済み固定差分モードのみ実行（等倍比較は --static-scale 1.0）
python demo.py --mode static

# 論文準拠の決定論設定＋分離検証文での閉ループ実行
python demo.py --mode closed-loop --deterministic --separate-validation

# 連続14セットの V/O 過剰蓄積（崩壊）と .reset() での完全復帰を確認
python demo.py --show-overdose
```

### 3. Pythonコードから使う（`0 ms` 固定差分 ＆ 閉ループ）

```python
from weight_steering import SteeredLM

lm = SteeredLM.from_pretrained(
    "AwakeningOS/inference-time-weight-steering",
    variant="posthoc_rl",
    deterministic=True,
)

prompt = "Emma packed an umbrella because dark clouds covered the sky. When the rain started,"
print("[OFF]   ", lm.generate(prompt, max_new_tokens=48))

# 方法A（追加適応ゼロ運用に推奨）：初回のみ検証・合成（API実測 ~120.5 ms / GPU配列合成 ~1.41 ms）、以後毎クエリ 0 ms
try:
    sres = lm.apply_static_shift()  # posthoc_rl_ep1 (校正倍率 1.25) をSHA-256検証付きで適用
    print(f"[STATIC] D={sres.relative_displacement:.6f} |", lm.generate(prompt, max_new_tokens=48))
finally:
    lm.reset()
    assert lm.is_baseline_exact()

# 方法B：推論前の閉ループ・ウォームアップ（順伝播のみ8回更新 / 本体順伝播40回）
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

### 4. 新規制御器の訓練・固定差分の抽出・テスト実行
```bash
python train_controller.py \
  --model AwakeningOS/inference-time-weight-steering \
  --corpus examples/train_passages.jsonl \
  --imitation-steps 200 --calibration-windows 32 --rl-updates 20 \
  --output-dir ./my_controller

# 重みダウンロード不要の単体テスト
python -m pytest -q
# 58Mモデルと固定差分の統合テストを含めて実行
WEIGHT_STEERING_HF_PATH=/path/to/hf_repo python -m pytest -q
```

---

## 別モデルへ移植したい場合（お使いのAIへの統合設計ブループリント）

**7B〜70B級の Dense GQA（Qwen・Llama-3等）、MoE、MLA、Mamba / SSM、ハイブリッド構成、4bit/8bit量子化モデル** へこの仕組みを移植したい場合は、1枚に統合した設計引き継ぎ書 **[`PORTING_GUIDE_ja.md`](./PORTING_GUIDE_ja.md)**（英語版：**[`PORTING_GUIDE.md`](./PORTING_GUIDE.md)**）をそのままお使いのコーディングAIに渡してください。以下の全技術要件と11項目の合格チェックリストを収録しています。

1. **`ArchitectureAdapter` と `BlockSpec` による対象モデル構造の分離（`host.py:18, 90, 210`）：** 全層均一7射影の前提を外し、GQA（共活性 `qk`・`vo` のグループ展開／平均化）、MoE（`Qwen3-MoE` 等の束ねられた `F.linear` Expert対応）、MLA、融合QKV/Gate-Up、SSM、重み共有へ対応する共通インターフェース。
2. **MoE における未発火 Expert の誤更新防止（`mechanics.py:55`）：** 局所則に重み自身と役割バイアスが含まれるため、発火ゼロでも全接続に非ゼロ更新候補が生じる（第0層検算で `RMS 0.00117〜0.00419`）。未発火 Expert の更新・ゲイン正規化・模倣・RL・KLからの完全除外と、Router 初期凍結の4段階手順。
3. **ホスト VRAM（100 GB超）と制御器内 Self-Attention（$O(U^2)$）の爆発回避（`fused_triton.py:20`, `controller.py:246`）：** 層・ブロック逐次計算化、多重FP32バッファの省メモリ化（58Mでも `V+O` 限定固定差分は全7役割比で約20%効用が落ちるため役割別寄与の実測を推奨）、および部位数増加（32層GQAで約40倍、64〜128 Expert MoEで約429〜1,250倍）に対する制御器 Attention の階層化。
4. **重み変更・リセット時のキャッシュ無効化（KV / MLA / SSM / Prefix cache）、量子化モデルの `W_0 + 高精度DeltaW` 構成、`gradient_checkpointing` 併用時の hook 発火検証（`host.py:150-155`）、`0 ms` 固定差分との必達比較、および全11項目の移植合格チェックリスト** ―― 詳細は **[`PORTING_GUIDE_ja.md`](./PORTING_GUIDE_ja.md)** を参照。

---

## 引用（Citation）

```bibtex
@article{maeda2026weightsteering,
  title   = {Forward-Only Weight Modulation of a Frozen Transformer: Short-Horizon Utility, Static Distillation, and Spectral Collapse},
  author  = {Maeda, Yusuke},
  year    = {2026},
  url     = {https://www.alphaxiv.org/abs/2612.inference-time-weight-steering},
  doi     = {10.5281/zenodo.25553984}
}
```

## ライセンス

Apache License 2.0
