# MetaFlux Core

[English](../../README.md) | [简体中文](README.zh-CN.md) | [繁體中文](README.zh-TW.md) | [日本語](README.ja.md) | [한국어](README.ko.md) | **Deutsch** | [Français](README.fr.md) | [Español](README.es.md) | [Русский](README.ru.md)

> **Universelle Basis für die Kompatibilität und Ausführung von Rechenanwendungen**\
> Eine stabile C-ABI ermöglicht die Ausführung auf verschiedenen Hardwareplattformen. Im Fokus stehen hoher Durchsatz pro Rechner und Speicherüberbuchung über drei Stufen (`L1 ↔ L2 ↔ NVMe`).

[v0.1.0](../../VERSION) · [Schnellstart](#schnellstart) · [Ausführung und Kompatibilität](#ausführung-und-kompatibilität) · [Architektur](#architektur) · [Benchmarks](#benchmarks) · [Meilensteine](#meilensteine-und-fortschritt) · [Dokumentation](../README.md) · [MITNC-1.1](https://github.com/the-shop/mitnc/blob/main/LICENSE)

MetaFlux Core ist für **heterogenes Rechnen mit mehreren Geräten unterschiedlicher Hersteller und Architekturen** ausgelegt. Es trennt die Anwendungsschnittstellen von den Hardware-Backends, sodass PyTorch weiterhin CUDA und `llama.cpp` weiterhin `ggml` nutzen kann. Ziel ist es, mit demselben Anwendungscode unterstützte Operationen auf CPUs sowie integrierten und dedizierten GPUs mit möglichst geringem Laufzeitaufwand auszuführen.

Die native Ausführungsengine lädt mehrere Hardware-Plugins dynamisch über eine stabile C-ABI und fasst ihre Geräte in einer gemeinsamen Liste zusammen. Der [Integrationstest für mehrere Geräte](../../tests/architecture/session_native_exec.cpp) übergibt in derselben Sitzung Rechenaufträge an eine CPU und eine AMD RDNA 3 GPU und prüft die Ergebnisse beider Geräte. Vulkan-Uni wurde auch auf einer Radeon 780M getestet. Die [Plugin-Schnittstelle](../architecture/plugin-architecture.md) ist für künftige Erweiterungen um ARM64, RISC-V, FPGA und NPU ausgelegt.

Wenn Modellgewichte und KV-Caches den verfügbaren GPU-Speicher übersteigen, verschiebt und lädt die Speicher-Engine Daten bei Bedarf zwischen **GPU-Pufferpool, Arbeitsspeicher und NVMe** vorab. Dieser geschichtete Aufbau zielt darauf ab, Rechenleistung und Bandbreite jeder Stufe auszuschöpfen und den Gesamtdurchsatz zu maximieren.

## Schnellstart

Die Tests laufen unter x86-64 Linux. Installieren Sie Nix, aktivieren Sie `nix-command` und `flakes` und öffnen Sie im Stammverzeichnis des Repositorys die Entwicklungsumgebung.

```sh
nix develop .
```

Bauen und testen Sie die Bibliotheken in der Entwicklungsumgebung.

```sh
cmake --preset provider -DMETAFLUX_NVIDIA_HEADER_DIR="$METAFLUX_NVIDIA_HEADER_DIR"
cmake --build --preset provider --parallel 4
ctest --preset provider -R 'provider[.]cuda' --no-tests=error
```

Die erzeugten Dateien liegen unter `tmp/build/provider/`. Prüfen Sie, ob CTest Tests gefunden hat und `100% tests passed` meldet. Die Tests prüfen das Laden der Bibliotheken, exportierte Symbole und ausgewählte CUDA-API-Funktionen. Für die Ausführung auf der GPU gibt es separate Backend-Tests.

## Ausführung und Kompatibilität

| Anwendung | Ausführung | Getesteter Umfang |
| --- | --- | --- |
| [PyTorch / CUDA](../../adapters/cuda/README.md) | Der CUDA-Adapter sendet Anfragen per IPC an `metafluxd`. Die Laufzeitumgebung wählt das Backend. | Unverändertes PyTorch `2.11.0+cu126` bestand 19 End-to-End-Tests für Inferenz und Training mit Vulkan. |
| [llama.cpp / ggml](../../adapters/ggml/README.md) | `ggml` ruft AMD- oder Vulkan-Backends im Anwendungsprozess ohne `metafluxd` auf. | Qwen2.5-Inferenz auf einer Radeon 780M. Die GPU-Ausführung hängt von Operator, Tensorform, Datentyp und Speicherlayout ab. |

Die Symboltabellen führen bei [CUDA Driver](../../adapters/cuda/driver/symbols.def) 161 von 200 Einträgen und bei [NVML](../../adapters/cuda/nvml/symbols.def) 50 von 131 als implementiert. Die übrigen sind Platzhalter. Die Unterstützung für cuDNN, Triton und `torch.compile` (Inductor) ist noch unvollständig. [Details zur Kompatibilität](../architecture/module-capabilities.md)

## Architektur

![MetaFlux Core mit verwaltetem CUDA-Pfad, direktem ggml-Pfad, Rechenmodulen, Hardware-Plug-ins und Speicherhierarchie](../architecture/metaflux-core.png)

Die Pfeile zeigen Aufrufe zur Laufzeit. `L00` bis `L10` bezeichnen die Quellcodeschichten. Die Speicherstufen `L1`, `L2` und `L3` stehen für GPU-Pufferpool, Arbeitsspeicher und NVMe.

Die Laufzeitumgebung lädt Hardware-Plugins über eine versionierte C-ABI. Der Compiler übersetzt unterstütztes PTX in Kernel IR und erzeugt Code für CPU oder Vulkan. Ausführungsengines und Hardware-Plugins lassen sich unabhängig erweitern.

| Schicht | Verzeichnis | Verantwortung |
| --- | --- | --- |
| **L00** | [contracts](../../contracts/README.md) | Versionierte C-ABI-Schnittstellen (`hal`, `operator`, `storage`, `protocol`, `shared`, `driver/linux`), `Deps = ∅` |
| **L01** | [kernel](../../kernel/README.md) | Ring-0-Kernelmodule & virtuelle PCI/vroot-Modelle (`kernel/linux/{cdev,vpci,vroot,tests}`) |
| **L02** | [os](../../os/README.md) | Reine C17-`libc`-OS-Primitive (`metaflux/os/{async_io,privilege}.h`, `os/linux/{privilege,uring}`) |
| **L03** | [hal](../../hal/README.md) | Hardware-Plattform-Plugins (`cpu`, `gpu/amd-kfd`, `gpu/vulkan`, `power/amd`) und reines C17-`hal/binding` |
| **L04** | [storage](../../storage/README.md) | Gestufte Speicher- & NVMe-Engine (`blockio`, `kvstore/{pager,sparse,moe}`, Multi-ISA-`tiering` mit Codec & Verdrängung) |
| **L05** | [compiler](../../compiler/README.md) | PTX-Frontend, Kernel IR (`ir`), persistenter Cache und CPU/Vulkan-SPIR-V-Codegenerierung |
| **L06** | [compute](../../compute/README.md) | Mathe-Planer (`core`), Kernel-Bibliotheken (`kernels/*`) und Ausführungs-Engines (`engines/{native,vulkan,amd-rdna3,cuda}`) |
| **L07** | [runtime](../../runtime/README.md) | Neutrales `core`, herstellerfreies `session`, `assembly` (Plugin-Loader & schneller Dispatch) und reiner C17-`client/` |
| **L08** | [transport](../../transport/README.md) | Reine IPC- & Remote-Transportschicht (`shm`, `cdev`, `vfio-user`, aufgeteilt in `client/` und `worker/`) |
| **L09** | [adapters](../../adapters/README.md) | Reine C17-Ökosystem-Frontends (`cuda/{driver,cublas,cufft,cusolver,nvml,passthrough}`, `ggml`) |
| **L10** | [services](../../services/README.md) | Langlebige Host-Daemons (`metafluxd`, `metaflux-kvd`, `metaflux-vfio-userd`; kein Link zu `L06`/`L09`) |

## Benchmarks

**Testsystem** · AMD Ryzen 7 H 255 · Radeon 780M (`gfx1103`) · 30 GiB RAM · WD_BLACK SN7100 1 TB

| Arbeitslast | Konfiguration | Messwert |
| --- | --- | --- |
| Qwen2.5-7B | Einzelne RAG-Anfrage, spekulative Dekodierung mit Qwen2.5-0.5B | `54.35 tok/s` |
| Qwen2.5-7B | Gesamtdurchsatz bei 64 gleichzeitigen Anfragen | `388.82 tok/s` |
| ResNet-50 | Gesamtzeit für vier 3×3-FP16-Faltungen | `2.843 ms` |
| 32 GiB · NVMe | Einzeltest, dritter Durchlauf | `7.791 GB/s` |
| 80 GiB · NVMe | Kaltstart | `6.06 GB/s` |
| 80 GiB · NVMe | Dritter Durchlauf | `7.206 GB/s` |

Der Speicherdurchsatz bezieht sich auf die verarbeitete Datenmenge. Kompression verändert die tatsächlich vom Laufwerk gelesene Datenmenge. Die Einzel- und Gesamtraten stammen aus unterschiedlichen Konfigurationen. Siehe [Modellmessungen](../architecture/module-capabilities.md) und [Kernel- und Speichertests](../performance/2026-12-10-kv-nvme-e2e-serving.md).

## Meilensteine und Fortschritt

Im Mittelpunkt stehen **PyTorch-Kompatibilität (M4)** und **Durchsatz pro Rechner (M5)**. Batch 221 wurde erfolgreich geprüft. Als Nächstes folgt Batch 222. Die Tabelle zeigt den [Fortschritt laut Roadmap](../roadmap.md) und die [Zielversionen](../release-versioning.md).

| Meilenstein | Release-Linie | Umfang & Liefergegenstände | Status | Anpassungsfortschritt |
| --- | --- | --- | --- | --- |
| **M1 — Fundament & Core-ABI** | `v0.1.0` | Versionierte `L00`-C-ABI, reine C17-CUDA/cuBLAS/NVML-Provider, CPU-Kernel-IR `interpreter`/`jit`/`aot`, `metafluxd`-memfd-Transport, Paketierung für `nixos`/`deb`/`rpm`/`tar` | **Abgeschlossen** | `100%` — reine C17-`libcuda.so.1`-Hülle & `v0.1.0`-Basis verifiziert |
| **M2 — Transport, Kernel & Lebenszyklus** | `v0.1.1` – `v0.1.2` | Lokaler `cdev`- & Gast-`vfio-user`-Transport, Generation/Epoch-Modell, Ring-0-Module `cdev`/`vpci`/`vroot` | **Weitgehend abgeschlossen** | `90%` — Lebenszyklusmodell & lokale Transporte verifiziert · produktive `vfio-userd`-Montage offen |
| **M3 — Vulkan-Ausführung & 11-Schichten-Konvergenz** | `v0.1.3` | Strikter 11-Schichten-DAG `L00 → L10`, zweistufige selbstbeschreibende Plugin-ABI `mf_backend_api_v1`, MLIR → SPIR-V 1.6 Zero-Spill-Compiler, Trennung von `L02 os/` & `L03 hal/` | **Abgeschlossen** | `100%` — `check-component-graph` `3/3`, null statische Vulkan/HSA-Symbole in `metafluxd`, `249` Zero-Spill-SPIR-V-Kernel |
| **M4 — Stock PyTorch CUDA-on-Vulkan E2E** | `v0.1.4` | Unmodifiziertes Stock PyTorch `2.11.0+cu126`: Eager, CUDA Graph, Transformer, GPT-2/Llama, AMP FP16/BF16, SDPA/GQA, direktes CoopMat-Conv2D | **In Arbeit** | `85%` — `19/19` E2E-Tests mit `0` CPU-Fallback, SyncVal `3/3` inkl. Conv2D, `161/200` CUDA- & `50/131` NVML-Symbole · `cuDNN`/Inductor/Rest-Stubs offen |
| **M5 — Durchsatzoptimierung pro Gerät & 3-Stufen-NVMe** | `v0.1.5` | Durchsatzoptimierung für AMD RDNA3 `gfx1103` und Vulkan-Uni, geschwindigkeitsorientiertes `L1 ↔ L2 ↔ NVMe` `io_uring`-Tiering, paralleler Codec/Spiller, `./scripts/metaflux` CLI | **In Arbeit** | `85%` — `32 GiB` Pass 3 `7.791 GB/s`, `80 GiB` Pass 2–3 `7.19–7.21 GB/s`, `Qwen2.5-7B` `54.35 / 253.1 / 388.8 tok/s`, CLI `39/39` Tests · Batch 222 `#244..#249` & `soak` folgen |
| **M6 — Langzeitstabilität, Paketmatrix & Release-Reife** | `v0.1.6` / `v0.1.8` | Vollständiges 19-Workload-SyncVal, 4–24h Mixed-`soak` & pSLC-Fold-Resilienz, reproduzierbare Paket-/VM-Matrix, 30B+ MoE-Dauerbetrieb | **Geplant** | `20%` — `soak`-CLI & Paketierung bereit · `v0.1.8` bis zur Gesamtreife & expliziten Freigabe zurückgestellt |
| **M7 — Multi-Vendor & Heterogene Erweiterung** | `v0.1.9+` / `v0.2` | Diskrete AMD-, Intel/NVIDIA-Vulkan-Matrix, ARM/RISC-V/FPGA/NPU-HAL-Plugins über stabile C-ABI, weitere Ökosystem-Frontends | **Geplant** | `10%` — Plugin-ABI & neutrale `L00–L07`-Grenzen eingefroren · Multi-Vendor-Hardwarematrix offen |

## Entwicklung und Beiträge

Wenn Ihnen MetaFlux Core weiterhilft, freuen wir uns über einen Stern auf GitHub. Pull Requests für Fehlerbehebungen, neue Funktionen und Verbesserungen der Dokumentation sind willkommen.

Beschreiben Sie bei Änderungen den betroffenen Ausführungspfad, die Schritte zur Reproduktion und die Testergebnisse. Geben Sie bei Leistungsmessungen Hardware, Treiber, Eingabegrößen und Vergleichswerte desselben Systems an.

[Quellcodeaufbau](../architecture/repo-layout.md) · [Plugin-API](../architecture/plugin-architecture.md) · [Tests](../../tests/README.md) · [Entwicklungswerkzeuge](../../tools/README.md)

[Roadmap](../roadmap.md) · [Paketierung und Bereitstellung](../../packaging/README.md) · [Versionierung](../release-versioning.md) · [Quellen](../../references/README.md)

## Danksagung an Open-Source-Projekte

Die folgenden Projekte stellen Entwicklungswerkzeuge, Kompatibilitätstestziele und Referenzen für das Algorithmen-Design von MetaFlux Core bereit.

| Projekt | Rolle / Referenz |
| --- | --- |
| [DeepSeek FlashMLA](https://github.com/deepseek-ai/FlashMLA) | Designreferenz für effiziente Multi-head-Latent-Attention-(MLA-)Decodierung und seitenbasierte KV-Cache-Kernel |
| [MiniMax MFlashKV](https://github.com/MiniMax-AI/MFlashKV) | Designreferenz für Sparse Attention (MSA2) und asynchrones 4-KiB-NVMe-KV-Cache-Tiering |
| [FlashAttention](https://github.com/Dao-AILab/flash-attention) | Designreferenz für IO-bewusste gekachelte exakte Attention-Algorithmen |
| [PyTorch](https://github.com/pytorch/pytorch) | Primäres Rechen- und CUDA-Kompatibilitätsziel (`2.11.0+cu126`) |
| [llama.cpp](https://github.com/ggml-org/llama.cpp) · [ggml](https://github.com/ggml-org/ggml) | Inferenz-Frontend, plattformübergreifende Tensor-Laufzeit und Quantisierungsökosystem |
| [LLVM / MLIR](https://github.com/llvm/llvm-project) | Compiler-Infrastruktur, MLIR-Dialekte und CPU-Codegenerierung |
| [Khronos Vulkan-Headers](https://github.com/KhronosGroup/Vulkan-Headers) · [SPIRV-Tools](https://github.com/KhronosGroup/SPIRV-Tools) | Portable GPU-Compute-Header, Validierungswerkzeuge und SPIR-V-Ökosystem |
| [Mesa / RADV](https://gitlab.freedesktop.org/mesa/mesa) | Open-Source-Vulkan-Treiber (`gfx1103` / PHOENIX) und Vorbild für geschichtete Treiberarchitektur |
| [Nix / Nixpkgs](https://github.com/NixOS/nixpkgs) | Reproduzierbare Build-Umgebung und fixierte Toolchain-Paketierung |

## Lizenz

MetaFlux Core wird unter der [MIT + No Capture License (MITNC-1.1)](https://github.com/the-shop/mitnc/blob/main/LICENSE) veröffentlicht. Für gesondert lizenzierte Inhalte gelten die jeweiligen Lizenzbedingungen.

Der Quellcode ist öffentlich zugänglich. Abschnitt 2 legt fest, welches Verhalten zum Ausschluss führt. Wer nicht ausgeschlossen ist, darf das Werk unter den Lizenzbedingungen nutzen, ändern, weiterverbreiten und verkaufen.

## Danksagung

Präsentiert vom **Funcity Mushroom Robot Team**.

Mein besonderer Dank gilt meinem Vorgesetzten. Er hat mir die Freiheit gegeben, 20 % meiner Arbeitszeit für eigene Ideen zu nutzen, und ein Forschungs- und Entwicklungsbudget für das MetaFlux-Core-Projekt bereitgestellt.

Vielen Dank auch an Google DeepMind, DeepSeek, MiniMax und Z.ai für ihre technische Unterstützung.

## Kontakt

Fragen und Anregungen zu MetaFlux Core sind unter <siliconwanderer@icloud.com> willkommen.
