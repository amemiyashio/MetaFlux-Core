# MetaFlux Core

[English](../../README.md) | [简体中文](README.zh-CN.md) | [繁體中文](README.zh-TW.md) | [日本語](README.ja.md) | [한국어](README.ko.md) | [Deutsch](README.de.md) | **Français** | [Español](README.es.md) | [Русский](README.ru.md)

> **Un socle universel de compatibilité et d’exécution pour les applications de calcul**\
> Une ABI C stable permet d’exécuter les applications sur différentes plateformes matérielles, avec un débit élevé par nœud et une surallocation du stockage sur trois niveaux (`L1 ↔ L2 ↔ NVMe`).

[v0.1.0](../../VERSION) · [Démarrage rapide](#démarrage-rapide) · [Exécution et compatibilité](#exécution-et-compatibilité) · [Architecture](#architecture) · [Performances](#performances) · [Jalons](#jalons-et-avancement) · [Documentation](../README.md) · [MITNC-1.1](https://github.com/the-shop/mitnc/blob/main/LICENSE)

MetaFlux Core est conçu pour le **calcul hétérogène sur plusieurs périphériques de fabricants et d’architectures différents**. Il dissocie les interfaces des applications des backends matériels, ce qui permet à PyTorch de continuer à utiliser CUDA et à `llama.cpp` de conserver `ggml`. L’objectif est d’exécuter les opérations prises en charge sur des CPU et des GPU intégrés ou dédiés avec le même code applicatif et un surcoût minimal à l’exécution.

Le moteur d’exécution natif charge dynamiquement plusieurs modules matériels via une ABI C stable et regroupe leurs périphériques dans une liste commune. Le [test d’intégration multipériphérique](../../tests/architecture/session_native_exec.cpp) soumet des calculs à un CPU et à un GPU AMD RDNA 3 dans une même session et vérifie les résultats de chacun. Vulkan-Uni a également été testé sur une Radeon 780M. L’[interface des modules](../architecture/plugin-architecture.md) prévoit de futures extensions aux architectures ARM64 et RISC-V, aux FPGA et aux NPU.

Lorsque les poids du modèle et les caches KV dépassent la mémoire GPU disponible, le moteur de stockage déplace et précharge les données à la demande entre **le pool de tampons GPU, la mémoire de l’hôte et le SSD NVMe**. Cette conception hiérarchisée vise à exploiter pleinement la puissance de calcul et la bande passante de chaque niveau afin de maximiser le débit de bout en bout.

## Démarrage rapide

Ces tests fonctionnent sous Linux x86-64. Installez Nix, activez `nix-command` et `flakes`, puis ouvrez l’environnement de développement à la racine du dépôt.

```sh
nix develop .
```

Dans cet environnement, compilez les bibliothèques et lancez les tests.

```sh
cmake --preset provider -DMETAFLUX_NVIDIA_HEADER_DIR="$METAFLUX_NVIDIA_HEADER_DIR"
cmake --build --preset provider --parallel 4
ctest --preset provider -R 'provider[.]cuda' --no-tests=error
```

Les fichiers générés se trouvent dans `tmp/build/provider/`. Vérifiez que CTest détecte les tests et affiche `100% tests passed`. Ces tests couvrent le chargement des bibliothèques, les symboles exportés et certaines fonctions de l’API CUDA. Vérifiez séparément l’exécution sur GPU avec les tests du backend.

## Exécution et compatibilité

| Application | Mode d’exécution | Périmètre testé |
| --- | --- | --- |
| [PyTorch / CUDA](../../adapters/cuda/README.md) | L’adaptateur CUDA transmet les requêtes à `metafluxd` par IPC. Le moteur d’exécution sélectionne le backend. | La version standard de PyTorch `2.11.0+cu126` a réussi 19 tests de bout en bout d’inférence et d’entraînement sur Vulkan. |
| [llama.cpp / ggml](../../adapters/ggml/README.md) | `ggml` appelle le backend AMD ou Vulkan dans le processus de l’application, sans `metafluxd`. | Inférence avec Qwen2.5 sur Radeon 780M. L’exécution sur GPU dépend de l’opérateur, des dimensions des tenseurs, du type de données et de leur disposition en mémoire. |

Les tables de symboles indiquent que 161 entrées sur 200 de [CUDA Driver](../../adapters/cuda/driver/symbols.def) et 50 sur 131 de [NVML](../../adapters/cuda/nvml/symbols.def) sont implémentées. Les autres sont des fonctions de substitution. La prise en charge de cuDNN, Triton et `torch.compile` (Inductor) reste partielle. [Détails de compatibilité](../architecture/module-capabilities.md)

## Architecture

![Architecture de MetaFlux Core montrant les chemins CUDA géré et ggml direct, les moteurs de calcul, les modules matériels et le stockage hiérarchisé](../architecture/metaflux-core.png)

Les flèches indiquent les appels à l’exécution. Les couches du code source sont numérotées de `L00` à `L10`. Les niveaux de stockage `L1`, `L2` et `L3` correspondent au pool de tampons GPU, à la mémoire de l’hôte et au SSD NVMe.

Le moteur d’exécution charge les modules matériels via une ABI C versionnée. Le compilateur traduit le sous-ensemble PTX pris en charge en Kernel IR, puis génère du code pour CPU ou Vulkan. Les moteurs d’exécution et les modules matériels peuvent évoluer indépendamment.

| Couche | Répertoire | Responsabilité |
| --- | --- | --- |
| **L00** | [contracts](../../contracts/README.md) | ABI C versionnée inter-frontières (`hal`, `operator`, `storage`, `protocol`, `shared`, `driver/linux`), `Deps = ∅` |
| **L01** | [kernel](../../kernel/README.md) | Modules noyau Linux Ring-0 et modèles PCI/vroot virtuels (`kernel/linux/{cdev,vpci,vroot,tests}`) |
| **L02** | [os](../../os/README.md) | Primitives OS C17 `libc`-only (`metaflux/os/{async_io,privilege}.h`, `os/linux/{privilege,uring}`) |
| **L03** | [hal](../../hal/README.md) | Plugins matériels (`cpu`, `gpu/amd-kfd`, `gpu/vulkan`, `power/amd`) et `hal/binding` C17 pur |
| **L04** | [storage](../../storage/README.md) | Moteur mémoire hiérarchique & NVMe (`blockio`, `kvstore/{pager,sparse,moe}`, `tiering` multi-ISA codec et éviction) |
| **L05** | [compiler](../../compiler/README.md) | Frontal PTX, Kernel IR (`ir`), cache persistant et génération CPU / Vulkan SPIR-V |
| **L06** | [compute](../../compute/README.md) | Planificateurs (`core`), bibliothèques de noyaux (`kernels/*`) et moteurs d'exécution (`engines/{native,vulkan,amd-rdna3,cuda}`) |
| **L07** | [runtime](../../runtime/README.md) | `core` neutre, `session` sans constructeur, `assembly` (chargement de plugins et dispatch rapide) et `client/` C17 pur |
| **L08** | [transport](../../transport/README.md) | Transports IPC purs et distants (`shm`, `cdev`, `vfio-user`, séparés en `client/` et `worker/`) |
| **L09** | [adapters](../../adapters/README.md) | Frontaux écosystème C17 purs (`cuda/{driver,cublas,cufft,cusolver,nvml,passthrough}`, `ggml`) |
| **L10** | [services](../../services/README.md) | Démons hôte persistants (`metafluxd`, `metaflux-kvd`, `metaflux-vfio-userd` ; lien direct `L06`/`L09` interdit) |

## Performances

**Configuration de test** · AMD Ryzen 7 H 255 · Radeon 780M (`gfx1103`) · 30 GiB RAM · WD_BLACK SN7100 1 TB

| Charge | Conditions | Résultat mesuré |
| --- | --- | --- |
| Qwen2.5-7B | Une requête RAG, décodage spéculatif avec Qwen2.5-0.5B | `54.35 tok/s` |
| Qwen2.5-7B | Débit cumulé de 64 requêtes simultanées | `388.82 tok/s` |
| ResNet-50 | Durée totale de quatre convolutions 3×3 en FP16 | `2.843 ms` |
| 32 GiB · NVMe | Essai isolé, troisième passage | `7.791 GB/s` |
| 80 GiB · NVMe | Chargement à froid | `6.06 GB/s` |
| 80 GiB · NVMe | Troisième passage | `7.206 GB/s` |

Le débit de stockage se rapporte aux données traitées par l’application. La compression modifie le volume réellement lu sur le disque. Les débits individuel et cumulé proviennent de configurations différentes. Voir les [mesures d’inférence](../architecture/module-capabilities.md) et les [résultats des noyaux et du stockage](../performance/2026-12-10-kv-nvme-e2e-serving.md).

## Jalons et avancement

Les priorités sont la **compatibilité avec PyTorch (M4)** et le **débit par nœud (M5)**. Le lot 221 a été validé. Le lot 222 est le prochain. Le tableau résume [l’avancement de la feuille de route](../roadmap.md) et les [versions visées](../release-versioning.md).

| Jalon | Ligne de version | Périmètre et livrables | Statut | Avancement d'adaptation |
| --- | --- | --- | --- | --- |
| **M1 — Socle et ABI cœur** | `v0.1.0` | ABI C versionnée `L00`, fournisseurs CUDA/cuBLAS/NVML en C17 pur, Kernel IR CPU `interpreter`/`jit`/`aot`, transport memfd `metafluxd`, empaquetage `nixos`/`deb`/`rpm`/`tar` | **Terminé** | `100%` — clôture C17 pure `libcuda.so.1` et socle `v0.1.0` vérifiés |
| **M2 — Transport, noyau et cycle de vie** | `v0.1.1` – `v0.1.2` | Transports locaux `cdev` et invité `vfio-user`, modèle génération/époque, modules noyau Ring-0 `cdev`/`vpci`/`vroot` | **Presque terminé** | `90%` — modèle de cycle de vie et transports locaux validés · assemblage production `vfio-userd` en cours |
| **M3 — Exécution Vulkan et convergence 11 couches** | `v0.1.3` | DAG strict 11 couches `L00 → L10`, ABI plugin auto-descriptive à 2 niveaux `mf_backend_api_v1`, compilateur MLIR → SPIR-V 1.6 zero-spill, séparation `L02 os/` et `L03 hal/` | **Terminé** | `100%` — `check-component-graph` `3/3`, zéro symbole statique Vulkan/HSA dans `metafluxd`, `249` noyaux SPIR-V zero-spill |
| **M4 — Stock PyTorch CUDA-on-Vulkan E2E** | `v0.1.4` | Inférence et entraînement Stock PyTorch `2.11.0+cu126` sans modification : eager, CUDA Graph, Transformer, GPT-2/Llama, AMP FP16/BF16, SDPA/GQA, Conv2D CoopMat direct | **En cours** | `85%` — `19/19` tests E2E avec `0` fallback CPU, SyncVal `3/3` dont Conv2D, `161/200` symboles CUDA et `50/131` NVML · `cuDNN`/Inductor/stubs restants ouverts |
| **M5 — Optimisation du débit par appareil et NVMe 3 niveaux** | `v0.1.5` | Optimisation du débit sur AMD RDNA3 `gfx1103` et Vulkan-Uni, hiérarchisation `L1 ↔ L2 ↔ NVMe` `io_uring` axée vitesse, codec/spiller parallèle, CLI unifiée `./scripts/metaflux` | **En cours** | `85%` — `32 GiB` Pass 3 `7.791 GB/s`, `80 GiB` Pass 2–3 `7.19–7.21 GB/s`, `Qwen2.5-7B` `54.35 / 253.1 / 388.8 tok/s`, tests CLI `39/39` · Batch 222 `#244..#249` et `soak` à suivre |
| **M6 — Stabilité longue durée et maturité de release** | `v0.1.6` / `v0.1.8` | SyncVal sur les 19 charges, `soak` mixte 4–24h et résilience pSLC-fold, matrice paquets/VM reproductible, service 30B+ MoE longue durée | **Planifié** | `20%` — CLI `soak` et chaîne d'empaquetage prêts · `v0.1.8` différée jusqu'à maturité complète et approbation explicite |
| **M7 — Extension multi-fournisseurs et hétérogène** | `v0.1.9+` / `v0.2` | Matrice physique AMD dGPU, Intel/NVIDIA Vulkan, plugins HAL ARM/RISC-V/FPGA/NPU via ABI C stable, autres frontaux d'écosystème | **Planifié** | `10%` — ABI plugin et frontières neutres `L00–L07` gelées · matrice matérielle multi-fournisseurs ouverte |

## Développement et contributions

Si MetaFlux Core vous est utile, pensez à lui donner une étoile sur GitHub. Les pull requests pour corriger des bugs, ajouter des fonctionnalités ou améliorer la documentation sont les bienvenues.

Pour chaque modification, précisez le chemin d’exécution concerné, les étapes de reproduction et les résultats des tests. Pour les performances, indiquez le matériel, les pilotes, la taille des entrées et les mesures de référence sur la même machine.

[Organisation du code](../architecture/repo-layout.md) · [API des modules](../architecture/plugin-architecture.md) · [Tests](../../tests/README.md) · [Outils de développement](../../tools/README.md)

[Feuille de route](../roadmap.md) · [Paquets et déploiement](../../packaging/README.md) · [Gestion des versions](../release-versioning.md) · [Références](../../references/README.md)

## Remerciements aux projets open source

Les projets suivants fournissent à MetaFlux Core des outils de développement, des cibles de test de compatibilité et des références de conception d'algorithmes.

| Projet | Rôle / Référence |
| --- | --- |
| [DeepSeek FlashMLA](https://github.com/deepseek-ai/FlashMLA) | Référence de conception pour le décodage efficace Multi-head Latent Attention (MLA) et les noyaux KV-cache paginés |
| [MiniMax MFlashKV](https://github.com/MiniMax-AI/MFlashKV) | Référence de conception pour l'attention éparse (MSA2) et la hiérarchisation asynchrone du KV-cache sur NVMe en blocs de 4 KiB |
| [FlashAttention](https://github.com/Dao-AILab/flash-attention) | Référence pour les algorithmes d'attention exacte par tuiles conscients des E/S |
| [PyTorch](https://github.com/pytorch/pytorch) | Écosystème cible principal de calcul et de compatibilité CUDA (`2.11.0+cu126`) |
| [llama.cpp](https://github.com/ggml-org/llama.cpp) · [ggml](https://github.com/ggml-org/ggml) | Frontal d'inférence, moteur de tenseurs multiplateforme et écosystème de quantification |
| [LLVM / MLIR](https://github.com/llvm/llvm-project) | Infrastructure de compilation, dialectes MLIR et génération de code CPU |
| [Khronos Vulkan-Headers](https://github.com/KhronosGroup/Vulkan-Headers) · [SPIRV-Tools](https://github.com/KhronosGroup/SPIRV-Tools) | En-têtes de calcul GPU portables, outils de validation et écosystème SPIR-V |
| [Mesa / RADV](https://gitlab.freedesktop.org/mesa/mesa) | Pilote Vulkan open source (`gfx1103` / PHOENIX) et précédent d'architecture de pilote en couches |
| [Nix / Nixpkgs](https://github.com/NixOS/nixpkgs) | Environnement de compilation reproductible et gestion de chaînes d'outils figées |

## Licence

MetaFlux Core est distribué sous la licence [MIT + No Capture License (MITNC-1.1)](https://github.com/the-shop/mitnc/blob/main/LICENSE). Les éléments sous licence distincte restent soumis à leurs propres conditions.

Le code source est accessible au public. L’article 2 définit les comportements qui entraînent une exclusion. Les personnes et organisations non exclues peuvent utiliser, modifier, redistribuer et vendre l’œuvre dans le respect des conditions de la licence.

## Remerciements

MetaFlux Core est présenté par **Funcity Mushroom Robot Team**.

Un grand merci à mon responsable de m’avoir laissé consacrer 20 % de mon temps de travail à l’exploration de mes propres idées et d’avoir prévu un budget de R&D pour le projet MetaFlux Core.

Merci également à Google DeepMind, DeepSeek, MiniMax et Z.ai pour leur soutien technique.

## Contact

Pour toute question ou suggestion concernant MetaFlux Core, écrivez à <siliconwanderer@icloud.com>.
