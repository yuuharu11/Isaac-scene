# 古典制御からπ0.5への棚前ハンドオフ試験

古典制御で本を把持して本棚Aへ運び、正面で停止した後に、棚での操作を学習済みπ0.5へ渡します。
使用モデルは100ステップのLoRA予備学習（`outputs/library-pi05-smoke/`、共有outputsから削除済み）です。
追加5デモには返却動作がなく、これは未学習の返却指示と運搬後の状態への接続試験です。
返却成功を前提とせず、切替・予測・実際の接触挙動を確認します。

## 切替と制御の分担

`settle` → `return_reach` → `grip_return` → `lift_return` → `stow_return` →
`drive_shelf_a_aisle` → `drive_shelf_a` を従来制御で実行します。
棚への距離6 mm未満、向きの誤差0.03 rad未満、台車速度0.015 m/s未満、左手の把持工程完了を確認して切り替えます。
到着の従来判定には0.7秒以上の静定も含まれます。

その後は教師の `blocker_approach` 以降の接触工程を実行しません。
π0.5が関節状態・固定棚カメラ2台の現在画像・言語指示から48個の240 Hz指令を予測します。
各チャンクの0.2秒を実行した後、更新された実測状態と画像から再度推論します。
教師指令の再生、工程ごとの教師へのフォールバック、本の真値やcatalogのモデル入力はありません。

学習時の29出力のうち、腕14関節・胴体1関節・工具4関節の19位置指令を使用します。
台車・車輪と頭部は従来制御へ残します。
ロボット位置指令はURDFの範囲と速度、工具は±15〜60 mmの位置範囲と15 mm/sの速度に制限します。
制限で変わった指令数を記録し、予測をそのまま実現できた場合と区別します。

本の工具に対する相対位置が10 mm以上ずれた場合、または非対象の隣本が5 mm以上動いた場合に試験を停止します。
監視には実測物体姿勢を使いますが、モデルには画像としてのみ渡します。
全図書館工程の成功判定とは分けて `hybrid_result.json` に結果を保存します。

## 時間の扱い

推論は独立した非rootのPython 3.11プロセスへ、ローカルNPZファイルで渡します。
Isaac実行環境の依存関係とOpenPIの依存関係を混ぜません。
推論中の物理時間は停止し、応答後に0.2秒の物理指令を実行する同期シミュレーションです。
観測と返された行動の対応を保つための初期試験であり、実時間制御の成立を意味しません。
推論と画像生成を含む待ち時間はチャンクごとに保存します。

## 実行例

承認済みの非rootネイティブ環境から、従来の `s1_mobile_spatula` 引数に以下を追加します。

```bash
--record-vla \
--pi05-checkpoint /work/outputs/library-pi05-smoke/checkpoints/pi05_library_smoke/pilot-smoke-002/99 \
--pi05-python /tmp/library-vla-pilot/openpi-env311/bin/python \
--pi05-openpi /work/data/library-openpi \
--pi05-duration 30 \
--pi05-instruction 'Return the held book to the shelf. Clear the space if necessary.'
```

`--probe-shelf`、`--probe-high`、`--probe-drive`、`--stop-after` は併用しません。
初期化で棚へ瞬間移動せず、実際に把持・運搬する経路を残すためです。
`pi05/request-*.npz` が実観測、`response-*.npz` がモデルの未制限予測、
`vla_raw.h5` が制限と台車保持を適用した実際の物理指令です。
`pi05/handoff-*.png` で切替時にモデルへ渡した画像を確認できます。
