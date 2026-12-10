# Isaac-scene

Isaac Lab-Arena を土台に、Galbot S1 や Yaskawa NHC12 を使った操作デモを追加している
開発用リポジトリです。上流（isaac-sim/IsaacLab-Arena）の公式リポジトリでは
ありません。

## デモを見る

まずは [最新の図書館デモを再生](outputs/library/video.mp4) してください。
[図書館の画像・検証概要](outputs/library/README.md) ／ [これまでの動画一覧](outputs/previews/README.md) ／ [全体一覧と実行コード](outputs/README.md)。

図書館動画は軽量化済みです。動作のカクつきと遅さはまだ改善していません。

## 土台

| 項目 | 内容 |
|---|---|
| ベース | Isaac Lab-Arena `release/0.3.0`（コミット `8737b4ce`） |
| Isaac Sim | 6.0 |
| Isaac Lab | 3.0 |
| Python | 3.12 以上 |
| ライセンス | Apache 2.0（[LICENSE.md](LICENSE.md)）。Isaac Sim 本体は NVIDIA のライセンスに従います |

土台の導入方法や概念は、上流のドキュメントを参照してください。

- [上流ドキュメント](https://isaac-sim.github.io/IsaacLab-Arena/release/0.3.0/index.html)
- [上流リポジトリ](https://github.com/isaac-sim/IsaacLab-Arena)

## フォルダ案内

### 自分で追加したもの（Git管理）

| 場所 | 何が入っているか |
| --- | --- |
| [isaaclab_arena_examples/library/](isaaclab_arena_examples/library/README.md) | 図書館デモのコード一式（下表） |
| [isaaclab_arena_examples/legacy/bento/](isaaclab_arena_examples/legacy/bento/README.md) | 弁当盛り付け（NHC12）。**使用終了・参照用** |
| [demos/](demos/README.md) | デモの登録簿 `catalog.json` と、`outputs/README.md` を生成する管理ツール `manage.py` |
| [docs/library/](docs/library) | VLAデモ収集・π0.5学習・切替試験の仕様書（日本語） |

`library/` の中身：

| フォルダ | 状態 | 何が入っているか |
| --- | --- | --- |
| `s1/` | **現行** | Galbot S1の車輪移動・返却・貸出・2枚コテの本体 |
| `vla/` | **現行** | VLA用デモ記録、π0.5学習、古典制御→π0.5切替 |
| `common/` | 共通部品 | 姿勢記録・USD形状読取・動画描画 |
| `robots/` | 共通部品 | Galbot G1系／S1の設定、SVHハンド、S1のIK |
| `probes/` | 参考 | 棚前のコテ接触だけを試した部品検証 |
| `reference/` | 参考 | Galbot導入確認、旧五指SVH版 |
| `nhc12/` | 旧版 | Yaskawa NHC12版の図書館 |

### 実行結果（`outputs/`、Git管理外）

| 場所 | 何が入っているか |
| --- | --- |
| `outputs/README.md` | 全デモの一覧。`python3 demos/manage.py index` で自動生成 |
| `outputs/library/` | **最新の図書館動画**と代表画像・検証概要（見る用） |
| `outputs/demos/<デモID>/runs/` | 登録済みの物理実行記録（動画・`result.json`・姿勢 `scene.npz` など） |
| `outputs/previews/` | 過去のデモ・比較実験の軽量動画 |
| `outputs/archive/` | 過去実験の圧縮アーカイブと復元方法 |
| `outputs/library-review/` | 図書館v2〜v4の改善記録、調査メモ、出力整理の記録 |
| `outputs/library-vla-pilot/` | VLA用の予備デモ3件 |
| `outputs/library-vla-variations/` | 操作の異なる追加デモ5件 |
| `outputs/library-pi05-smoke/` | π0.5のLoRA予備学習（学習済みモデル約9 GB を含む） |
| `outputs/library-pi05-hybrid/` | 棚前でπ0.5へ切り替える試験 |
| `outputs/library-pi05-contact/` | 接触区間だけπ0.5に任せる試験（学習済みモデル約9 GB を含む） |
| `outputs/assets/` | 描画用の素材 |

### 上流 Isaac Lab-Arena のもの（基本は触らない）

| 場所 | 何が入っているか |
| --- | --- |
| `isaaclab_arena/` | Arena本体。図書館デモは起動処理（`SimulationAppContext`）だけを使用 |
| `isaaclab_arena_environments/` | 上流の環境定義 |
| `isaaclab_arena_examples/` の `library`・`legacy` 以外 | 上流のサンプルとテスト |
| `isaaclab_arena_g1/` `_gr00t/` `_openpi/` `_cosmos/` `_curobo/` `_dreamzero/` | 上流の拡張パッケージ（ロボット・ポリシー連携） |
| `docker/` | 開発コンテナ。デモの実行環境もここで作る |
| `docs/`（`library/` 以外） | 上流のSphinxドキュメント |
| `osmo/` | 上流のクラウド評価ワークフロー |
| `skills/` `.agents/` `.claude/` | AIエージェント用の手順書 |
| `tools/` | pre-commit用の補助スクリプト |
| `submodules/` | Isaac Lab・GR00T（コンテナ内で使用） |

上流のフォルダは容量が小さく（合計約12 MB）、消すとDocker環境の作り直しや上流の取り込み時の競合が起きるため残しています。

### その他のローカルフォルダ

| 場所 | 何が入っているか |
| --- | --- |
| `data/` | **他の人と共有**のデータ置き場。読むだけにし、ここへ書き込まない（S1のURDF、OpenPIの取得先なども） |
| `/tmp/library-vla-pilot/` | π0.5の学習作業・OpenPI用Python環境・試行ログ。`/tmp` は再起動で消える可能性あり |

## 実行例

導入済みの開発コンテナ内で、リポジトリルートから実行します。
コンテナ内では `python` の代わりに `/isaac-sim/python.sh` を使います。
図書館S1版の実行・確認手順は [S1 の README](isaaclab_arena_examples/library/README.md) にあります。

```bash
# シミュレーション不要のテスト
python -m pytest -q \
  isaaclab_arena_examples/library/vla/tests \
  isaaclab_arena_examples/library/nhc12/tests \
  isaaclab_arena_examples/legacy/bento/tests \
  demos/test_manage.py
```

## 注意

- 土台の Isaac Lab-Arena は alpha（v0.3）で、API は変更されることがあります。
- 追加サンプルは固定条件のデモです。摩擦把持、障害物回避、未知の物体配置への
  対応を保証するものではありません。
- 上流側の問題は上流リポジトリへ、このリポジトリの追加分への問い合わせは
  本リポジトリの Issue へお願いします。

## 謝辞

本リポジトリは [NVIDIA Isaac Lab](https://github.com/isaac-sim/IsaacLab) 上の
Isaac Lab-Arena を土台としています。引用が必要な場合は、上流 README の
Citation を参照してください。
