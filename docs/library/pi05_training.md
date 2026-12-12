# 本棚デモのπ0.5追加学習

既存ブランチ `yuuharu11/feature/library-vla-demo-collection` 上で、収集データを変更せず派生学習を行います。
公式OpenPIは `/work/data/library-openpi` へ別取得し、検証対象を
`215abfb217dbac7d5f1273282331b9b1866c0479` に固定します。実行成果物の `provenance.json` にも記録します。

## 今回の範囲

追加5件のみを明示的に許可し、短いLoRA学習で画像・言語・状態から行動を学ぶ経路を確認します。
元の3件、失敗試行、計画だけの108候補は混ぜません。
元データの `training_accepted=false` は維持します。全5件を学習に使うため、未知場面の評価スコアは出しません。
元の日本語指示に対応する英語指示を派生manifestに保存し、「直接取る」と「先にどかす」は同一指示にします。

## 時間と行動

画像・状態は20 Hz、適用したモーター指令は240 Hzです。
1観測から将来48指令（0.2秒）を予測し、エピソード末尾で48指令に足りない観測は除外します。
画像の複製・未来の観測の利用・指令の間引き・仮の末尾行動による水増しはしません。
5件から2,330サンプルになります。隣り合うサンプルは行動チャンクが重複し、独立な2,330試行ではありません。

各行動は29次元です。記録されたrobot25関節、左工具2関節、右工具2関節の順序を保ちます。
車輪駆動4関節は速度、残り25関節は位置を使います。車輪の位置剛性は0なので位置指令を行動から除きます。
位置制御関節の速度指令が0であることを検査し、非0なら変換を停止します。
状態も対応する位置／速度で29次元とし、公式変換で32次元へゼロ埋めします。
単位は元記録のm・rad・rad/sを保持し、データから計算した分位点で正規化します。

固定棚カメラ2視点を `base_0_rgb` と `left_wrist_0_rgb` の画像スロットへ割り当てます。
後者も固定棚カメラであり、手首カメラを収集したわけではありません。第3画像はゼロ画像と無効マスクです。
工程名、場面条件、book catalog、物体真値、成功判定をモデル入力にしません。

## 実行

公式OpenPIのJAX学習器を使用します。π0.5 baseから、言語モデル・行動expertの双方をLoRA化し、
EMA無効、batch size 1、初期確認100ステップ、外部W&B送信無効です。
PyTorch版では公式にLoRA未対応のため、JAX版を選択しました。
学習器を改変せず、この実験のローカルデータIDにだけHDF5読込フックを適用します。
通常のLeRobot読込は他のデータIDで維持します。このフックは上記commitに対して検証するものです。

データ準備（既存の出力先は上書きしません）：

```bash
python -m isaaclab_arena_examples.library.vla.pi05_dataset \
  outputs/library-vla-variations /path/to/new/pi05-dataset
```

OpenPI専用環境から実行（Arena環境と依存関係を混ぜないでください）：

```bash
export PYTHONPATH=/work:/work/data/library-openpi/src
export OPENPI_DATA_HOME=/path/to/writable/openpi-cache
export HF_HOME=/path/to/writable/huggingface
export JAX_COMPILATION_CACHE_DIR=/path/to/writable/jax-cache
export JAX_ENABLE_COMPILATION_CACHE=false
export JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES=none
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.85
python -m isaaclab_arena_examples.library.vla.train_pi05 \
  --openpi-dir /work/data/library-openpi \
  --dataset-dir /path/to/pi05-dataset \
  --output-dir /path/to/writable/pi05-smoke --mode check
```

同じコマンドの `--mode train` で学習します。既存checkpointは上書きせず、再試行時は別の
`--experiment` を指定します。`--steps` は学習回数を指定します。
学習後は同じ実験名・ステップ数で `--mode infer` を使い、最終checkpointの再読込と有限な行動出力を確認します。
本環境では承認済みの非root（nobody）ネイティブ実行を使い、書込みは専用の一時領域で行います。
Python 3.11の専用環境にHDF5読込用の `h5py==3.13.0` を追加しています。
初回100ステップはArena側のuv設定がNumPyを2.3.1へ上書きした環境で完了しました。
学習時の全依存版は成果物の `environment.txt` に記録しています。
その後、`uv --no-config pip install ... numpy==1.26.4 h5py==3.13.0` でOpenPIの指定範囲へ揃えました。
今後のインストールはArenaのuv設定を継承せず、OpenPI専用の設定を使用してください。
公式学習器がホーム配下へキャッシュ先を上書きするため、nobody環境では永続コンパイルキャッシュを無効にします。
Arenaの既存Python環境・submodules・Docker設定は変更しません。

## 学習後に必要な確認

損失の低下だけで動作成功とは判断しません。
まず学習した出力の逆正規化と29次元への切出し、位置／車輪速度への復元を実装し、
代表的な把持区間で再生し、滑り・接触・隣本変位を再検証します。
将来の閉ループ実行は12指令（50 ms）ごとに画像を取得して再計画する候補ですが、
今回のA100・batch 1の温間推論1回は約146 msでした。同期20 Hzの再計画には足りません。
推論の並行実行・低い再計画頻度・別の低位制御などを検討し、接触状態で検証する必要があります。
今回の240 Hzラベルを20 Hzの位置目標へ単純に置換しないでください。
さらに配置・外観・本形状を変えた反復デモを集め、場面単位で独立な評価を用意します。

このデータは合成画像・剛体の本・未校正の駆動系と摩擦・自己衝突無効という制約を持ちます。
取り出しは保持して持ち上げて引く区間、横倒しは下面に工具を入れる隙間がある条件に限られます。

公式仕様：[OpenPI README](https://github.com/Physical-Intelligence/openpi#fine-tuning-base-models-on-your-own-data)、
[π0.5 config](https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/src/openpi/models/pi0_config.py)。
