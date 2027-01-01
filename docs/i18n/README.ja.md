# MetaFlux Core

[English](../../README.md) | [简体中文](README.zh-CN.md) | [繁體中文](README.zh-TW.md) | **日本語** | [한국어](README.ko.md) | [Deutsch](README.de.md) | [Français](README.fr.md) | [Español](README.es.md) | [Русский](README.ru.md)

> **汎用コンピュート互換・実行基盤**\
> 安定した C ABI を通じて異なるハードウェア上でのアプリケーション実行を支え、単一ノードでの高スループットと 3 階層ストレージ（`L1 ↔ L2 ↔ NVMe`）のオーバーコミットを目指します。

[v0.1.0](../../VERSION) · [クイックスタート](#クイックスタート) · [実行経路と互換性](#実行経路と互換性) · [アーキテクチャ](#アーキテクチャ) · [ベンチマーク](#ベンチマーク) · [マイルストーン](#マイルストーンと進捗) · [ドキュメント](../README.md) · [MITNC-1.1](https://github.com/the-shop/mitnc/blob/main/LICENSE)

MetaFlux Core は、**ベンダーやアーキテクチャの異なる複数のデバイスを扱うヘテロジニアスコンピューティング**のための基盤です。アプリケーションのインターフェースとハードウェアバックエンドを切り離すことで、PyTorch は CUDA を、`llama.cpp` は `ggml` を引き続き利用できます。同じアプリケーションコードで、CPU、内蔵 GPU、単体 GPU 上の対応する演算をできるだけ少ない実行時オーバーヘッドで処理することを目指しています。

ネイティブ実行エンジンは、安定した C ABI を介して複数のハードウェアプラグインを動的に読み込み、各プラグインのデバイスをまとめて列挙します。[マルチデバイスの統合テスト](../../tests/architecture/session_native_exec.cpp)では、同じセッションから CPU と AMD RDNA 3 GPU にそれぞれ演算を依頼し、両方の結果を検証します。Radeon 780M 上での Vulkan-Uni の動作も検証済みです。[プラグインインターフェース](../architecture/plugin-architecture.md)は、将来の ARM64、RISC-V、FPGA、NPU への拡張を想定しています。

モデルの重みや KV キャッシュが GPU の利用可能メモリを超えると、ストレージエンジンが **GPU バッファプール、ホストメモリ、NVMe** の間でデータをオンデマンドに退避・先読みします。この階層設計により、演算資源と各階層の帯域幅を活用し、エンドツーエンドのスループットを最大限に高めることを目指しています。

## クイックスタート

以下の手順は x86-64 Linux 向けです。Nix をインストールして `nix-command` と `flakes` を有効にし、リポジトリのルートから開発シェルを開きます。

```sh
nix develop .
```

開発シェルで互換ライブラリをビルドし、テストを実行します。

```sh
cmake --preset provider -DMETAFLUX_NVIDIA_HEADER_DIR="$METAFLUX_NVIDIA_HEADER_DIR"
cmake --build --preset provider --parallel 4
ctest --preset provider -R 'provider[.]cuda' --no-tests=error
```

ビルドの出力先は `tmp/build/provider/` です。CTest がテストを検出し、`100% tests passed` と表示することを確認してください。ライブラリの読み込み、シンボルの公開、一部の CUDA API の動作を確認できます。GPU 上での実行は各バックエンドのテストで別途確認します。

## 実行経路と互換性

| アプリケーション | 実行方法 | 検証範囲 |
| --- | --- | --- |
| [PyTorch / CUDA](../../adapters/cuda/README.md) | CUDA アダプターがプロセス間通信で `metafluxd` に要求を送り、ランタイムがバックエンドを選びます。 | 無改変の PyTorch `2.11.0+cu126` で、Vulkan 上の推論と学習を対象とする 19 件のエンドツーエンドテストに合格しました。 |
| [llama.cpp / ggml](../../adapters/ggml/README.md) | `ggml` は `metafluxd` を介さず、プロセス内で AMD または Vulkan バックエンドを呼び出します。 | Radeon 780M で Qwen2.5 の推論を検証しました。GPU で実行できる範囲は演算、テンソル形状、データ型、メモリ配置によって決まります。 |

シンボル一覧で実装済みとされているのは、[CUDA Driver](../../adapters/cuda/driver/symbols.def) が 200 件中 161 件、[NVML](../../adapters/cuda/nvml/symbols.def) が 131 件中 50 件です。残りはスタブです。cuDNN、Triton、`torch.compile`（Inductor）への対応は未完了です。[互換性の詳細](../architecture/module-capabilities.md)

## アーキテクチャ

![MetaFlux Core の構成図。CUDA の管理経路と ggml の直接実行経路、計算エンジン、ハードウェアプラグイン、階層型ストレージ](../architecture/metaflux-core.png)

矢印は実行時の呼び出し方向を、`L00` から `L10` はソースコードの階層を示します。ストレージの `L1`、`L2`、`L3` はそれぞれ GPU バッファプール、ホストメモリ、NVMe です。

ランタイムはバージョン管理された C ABI を介してハードウェアプラグインを読み込みます。コンパイラは対応する PTX を Kernel IR に変換し、CPU または Vulkan 向けのコードを生成します。実行エンジンとハードウェアプラグインは個別に拡張できます。

| 層 | ディレクトリ | 主な責務 |
| --- | --- | --- |
| **L00** | [contracts](../../contracts/README.md) | 境界横断のバージョン付き C ABI（`hal`、`operator`、`storage`、`protocol`、`shared`、`driver/linux`）、`Deps = ∅` |
| **L01** | [kernel](../../kernel/README.md) | Ring-0 ホストカーネルモジュールと仮想 PCI/vroot モデル（`kernel/linux/{cdev,vpci,vroot,tests}`） |
| **L02** | [os](../../os/README.md) | 純粋 C17 `libc`-only ホスト OS プリミティブ（`metaflux/os/{async_io,privilege}.h`、`os/linux/{privilege,uring}`） |
| **L03** | [hal](../../hal/README.md) | ハードウェアプラットフォームプラグイン（`cpu`、`gpu/amd-kfd`、`gpu/vulkan`、`power/amd`）と純粋 C17 `hal/binding` |
| **L04** | [storage](../../storage/README.md) | 階層メモリ・NVMe エンジン（`blockio`、`kvstore/{pager,sparse,moe}`、マルチ ISA `tiering` のコーデック・退避） |
| **L05** | [compiler](../../compiler/README.md) | PTX フロントエンド、Kernel IR（`ir`）、永続キャッシュ、CPU/Vulkan SPIR-V コード生成 |
| **L06** | [compute](../../compute/README.md) | 数理プランナ（`core`）、カーネル群（`kernels/*`）、実行エンジン（`engines/{native,vulkan,amd-rdna3,cuda}`） |
| **L07** | [runtime](../../runtime/README.md) | 中立 `core`、ベンダー非依存 `session`、`assembly`（プラグイン読込・高速ディスパッチ）、純粋 C17 `client/` |
| **L08** | [transport](../../transport/README.md) | 純粋 IPC・リモート通信（`shm`、`cdev`、`vfio-user`、`client/` と `worker/` に分離） |
| **L09** | [adapters](../../adapters/README.md) | 純粋 C17 エコシステムフロントエンド（`cuda/{driver,cublas,cufft,cusolver,nvml,passthrough}`、`ggml`） |
| **L10** | [services](../../services/README.md) | 常駐ホストデーモン（`metafluxd`、`metaflux-kvd`、`metaflux-vfio-userd`、`L06`/`L09` リンク禁止） |

## ベンチマーク

**測定環境** · AMD Ryzen 7 H 255 · Radeon 780M (`gfx1103`) · 30 GiB RAM · WD_BLACK SN7100 1 TB

| ワークロード | 測定条件 | 実測値 |
| --- | --- | --- |
| Qwen2.5-7B | 単一の RAG リクエスト、Qwen2.5-0.5B による投機的デコード | `54.35 tok/s` |
| Qwen2.5-7B | 同時 64 リクエストの合計 | `388.82 tok/s` |
| ResNet-50 | 3×3 FP16 畳み込み 4 層の合計時間 | `2.843 ms` |
| 32 GiB · NVMe | 単独実行、3 回目の読み込み | `7.791 GB/s` |
| 80 GiB · NVMe | コールドロード | `6.06 GB/s` |
| 80 GiB · NVMe | 3 回目の読み込み | `7.206 GB/s` |

ストレージのスループットはワークロードが処理したデータ量から計算しています。圧縮により実際のディスク読み込み量は変わります。単一リクエストと並列実行時の合計値は異なる条件で測定しています。[モデルの測定記録](../architecture/module-capabilities.md)と[カーネルおよびストレージの測定結果](../performance/2026-12-10-kv-nvme-e2e-serving.md)を参照してください。

## マイルストーンと進捗

現在は **PyTorch 互換性の向上（M4）** と **単一ノードのスループット改善（M5）** に取り組んでいます。Batch 221 の検証が完了し、次は Batch 222 です。以下に[ロードマップの進捗](../roadmap.md)と[目標バージョン](../release-versioning.md)を示します。

| マイルストーン | リリース系統 | 主なスコープ・成果物 | 状態 | 適合進捗 |
| --- | --- | --- | --- | --- |
| **M1 — 基盤とコア ABI** | `v0.1.0` | バージョン付き `L00` C ABI、純粋 C17 CUDA/cuBLAS/NVML プロバイダ、CPU Kernel IR `interpreter`/`jit`/`aot`、`metafluxd` memfd 転送、`nixos`/`deb`/`rpm`/`tar` パッケージ化 | **完了** | `100%` — 純粋 C17 `libcuda.so.1` 閉包と `v0.1.0` 基盤を検証済み |
| **M2 — トランスポート・カーネル・ライフサイクル** | `v0.1.1` – `v0.1.2` | ローカル `cdev` / ゲスト `vfio-user` 転送、generation/epoch ライフサイクルモデル、Ring-0 `cdev`/`vpci`/`vroot` カーネルモジュール | **概ね完了** | `90%` — ライフサイクルモデルとローカル転送を検証済み · `metaflux-vfio-userd` 本番組み立ては継続 |
| **M3 — Vulkan 実行と 11 層アーキテクチャ収束** | `v0.1.3` | 厳密 11 層 DAG `L00 → L10`、2 層自己記述プラグイン ABI `mf_backend_api_v1`、MLIR → SPIR-V 1.6 ゼロスピルコンパイラ、`L02 os/` と `L03 hal/` 分離 | **完了** | `100%` — `check-component-graph` `3/3`、`metafluxd` の静的 Vulkan/HSA 依存ゼロ、`249` 個のゼロスピル SPIR-V カーネル |
| **M4 — Stock PyTorch CUDA-on-Vulkan E2E** | `v0.1.4` | 未改変 Stock PyTorch `2.11.0+cu126` 推論・学習：eager、CUDA Graph、Transformer、GPT-2/Llama、AMP FP16/BF16、SDPA/GQA、直接 CoopMat Conv2D | **進行中** | `85%` — `19/19` E2E テスト・CPU fallback `0`、SyncVal `3/3`・Conv2D 含む、CUDA `161/200`・NVML `50/131` シンボル · `cuDNN`/Inductor/残余 stub は継続 |
| **M5 — 単一デバイスのスループット最適化と 3 階層 NVMe エンジン** | `v0.1.5` | AMD RDNA3 `gfx1103` / Vulkan-Uni のスループット改善、速度優先 `L1 ↔ L2 ↔ NVMe` `io_uring` 階層エンジン、並列コーデック/退避、統合 `./scripts/metaflux` CLI | **進行中** | `85%` — `32 GiB` Pass 3 `7.791 GB/s`、`80 GiB` Pass 2–3 `7.19–7.21 GB/s`、`Qwen2.5-7B` `54.35 / 253.1 / 388.8 tok/s`、CLI `39/39` テスト · 次は Batch 222 `#244..#249` と `soak` |
| **M6 — 長時間安定性・パッケージ行列・リリース準備** | `v0.1.6` / `v0.1.8` | 全 19 負荷 SyncVal、4〜24 時間混合 `soak` と pSLC fold 耐性、再現可能なパッケージ/VM 行列、30B+ MoE 長期サービング | **計画中** | `20%` — `soak` CLI とパッケージ基盤は準備済み · `v0.1.8` は全面完了と明示的承認まで保留 |
| **M7 — マルチベンダー・異種計算拡張** | `v0.1.9+` / `v0.2` | AMD dGPU・Intel/NVIDIA 物理 Vulkan 行列、安定 C ABI 経由の ARM/RISC-V/FPGA/NPU HAL プラグインおよび追加エコシステム対応 | **計画中** | `10%` — プラグイン ABI と中立 `L00–L07` 境界を凍結済み · マルチベンダー実機行列は今後 |

## 開発への参加

MetaFlux Core が役に立ったら、GitHub でスターを付けていただけるとうれしいです。バグ修正や機能追加、ドキュメント改善のプルリクエストも歓迎します。

変更を提案する際は、対象の実行経路、再現手順、テスト結果を記載してください。性能に関わる変更には、ハードウェア、ドライバー、入力サイズ、同じ環境で測定した比較値も添えてください。

[ソース構成](../architecture/repo-layout.md) · [プラグイン API](../architecture/plugin-architecture.md) · [テスト](../../tests/README.md) · [開発ツール](../../tools/README.md)

[ロードマップ](../roadmap.md) · [パッケージと配備](../../packaging/README.md) · [バージョン管理](../release-versioning.md) · [参考資料](../../references/README.md)

## オープンソースプロジェクトへの謝辞

以下のプロジェクトは、MetaFlux Core に開発ツール、互換性テスト対象、およびアルゴリズム設計の参考を提供しています。

| プロジェクト | 役割・参照内容 |
| --- | --- |
| [DeepSeek FlashMLA](https://github.com/deepseek-ai/FlashMLA) | 高効率な Multi-head Latent Attention（MLA）デコードおよびページング KV キャッシュカーネルの設計参考 |
| [MiniMax MFlashKV](https://github.com/MiniMax-AI/MFlashKV) | スパースアテンション（MSA2）および非同期 4 KiB NVMe 階層化 KV キャッシュ協調設計の参考 |
| [FlashAttention](https://github.com/Dao-AILab/flash-attention) | IO 指向タイリング厳密アテンションアルゴリズムの設計参考 |
| [PyTorch](https://github.com/pytorch/pytorch) | 主要計算・CUDA 互換ターゲットエコシステム（`2.11.0+cu126`） |
| [llama.cpp](https://github.com/ggml-org/llama.cpp) · [ggml](https://github.com/ggml-org/ggml) | 推論フロントエンド・クロスプラットフォームテンソルランタイム・量子化エコシステム |
| [LLVM / MLIR](https://github.com/llvm/llvm-project) | コンパイラ基盤・MLIR 方言群・CPU コード生成ツールチェーン |
| [Khronos Vulkan-Headers](https://github.com/KhronosGroup/Vulkan-Headers) · [SPIRV-Tools](https://github.com/KhronosGroup/SPIRV-Tools) | ポータブル GPU 計算ヘッダ・検証ツール・SPIR-V エコシステム |
| [Mesa / RADV](https://gitlab.freedesktop.org/mesa/mesa) | オープンソース Vulkan ドライバ（`gfx1103` / PHOENIX）および階層ドライバ設計の先例 |
| [Nix / Nixpkgs](https://github.com/NixOS/nixpkgs) | 再現可能なビルド環境および固定ツールチェーン管理 |

## ライセンス

MetaFlux Core は [MIT + No Capture License (MITNC-1.1)](https://github.com/the-shop/mitnc/blob/main/LICENSE) の下で配布されます。個別のライセンスが明示された部分には、それぞれの条件が適用されます。

ソースコードは公開されています。第 2 条では、行為に基づいて許諾対象からの除外を定めています。除外対象に該当しない利用者は、ライセンス条件に従って本著作物を使用、改変、再配布、販売できます。

## 謝辞

MetaFlux Core は **Funcity Mushroom Robot Team** により制作されました。

勤務時間の 20% を使って自分のアイデアを自由に試す機会を与え、MetaFlux Core プロジェクトの研究開発費も確保してくださった上司に心より感謝します。

あわせて、技術面でご支援いただいた Google DeepMind、DeepSeek、MiniMax、Z.ai に感謝します。

## お問い合わせ

MetaFlux Core に関するご質問やご意見は、<siliconwanderer@icloud.com> までお寄せください。
