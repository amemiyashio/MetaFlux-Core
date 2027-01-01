# MetaFlux Core

[English](../../README.md) | [简体中文](README.zh-CN.md) | [繁體中文](README.zh-TW.md) | [日本語](README.ja.md) | **한국어** | [Deutsch](README.de.md) | [Français](README.fr.md) | [Español](README.es.md) | [Русский](README.ru.md)

> **범용 컴퓨팅 호환 및 실행 기반**\
> 안정적인 C ABI를 통해 다양한 하드웨어 플랫폼에서 애플리케이션을 실행할 수 있도록 지원합니다. 단일 노드의 높은 처리량과 3계층 스토리지(`L1 ↔ L2 ↔ NVMe`) 오버커밋을 목표로 합니다.

[v0.1.0](../../VERSION) · [빠른 시작](#빠른-시작) · [실행 경로 및 호환성](#실행-경로-및-호환성) · [아키텍처](#아키텍처) · [벤치마크](#벤치마크) · [마일스톤](#마일스톤-및-진행-상황) · [문서](../README.md) · [MITNC-1.1](https://github.com/the-shop/mitnc/blob/main/LICENSE)

MetaFlux Core는 **제조사와 아키텍처가 서로 다른 여러 장치를 활용하는 이기종 컴퓨팅**을 위한 기반입니다. 애플리케이션 인터페이스와 하드웨어 백엔드를 분리해 PyTorch는 CUDA를, `llama.cpp`는 `ggml`을 그대로 사용할 수 있습니다. 동일한 애플리케이션 코드로 CPU, 내장 GPU, 외장 GPU에서 지원되는 연산을 실행하면서 런타임 오버헤드를 최소화하는 것이 목표입니다.

네이티브 실행 엔진은 안정적인 C ABI를 통해 여러 하드웨어 플러그인을 동적으로 로드하고 각 플러그인의 장치를 하나의 목록으로 제공합니다. [다중 장치 통합 테스트](../../tests/architecture/session_native_exec.cpp)에서는 한 세션에서 CPU와 AMD RDNA 3 GPU에 각각 연산을 요청하고 두 장치의 결과를 검증합니다. Radeon 780M에서 Vulkan-Uni의 동작도 확인했습니다. [플러그인 인터페이스](../architecture/plugin-architecture.md)는 향후 ARM64, RISC-V, FPGA, NPU로 확장할 수 있도록 설계했습니다.

모델 가중치와 KV 캐시가 사용 가능한 GPU 메모리를 초과하면, 스토리지 엔진이 **GPU 버퍼 풀, 호스트 메모리, NVMe** 사이에서 필요에 따라 데이터를 이동하고 미리 읽어 옵니다. 이러한 계층 설계를 통해 연산 자원과 각 계층의 대역폭을 최대한 활용해 종단 간 처리량을 높이는 것이 목표입니다.

## 빠른 시작

아래 절차는 x86-64 Linux에 적용됩니다. Nix를 설치하고 `nix-command`와 `flakes`를 활성화한 뒤 저장소 루트에서 개발 셸을 엽니다.

```sh
nix develop .
```

개발 셸에서 호환 라이브러리를 빌드하고 테스트를 실행합니다.

```sh
cmake --preset provider -DMETAFLUX_NVIDIA_HEADER_DIR="$METAFLUX_NVIDIA_HEADER_DIR"
cmake --build --preset provider --parallel 4
ctest --preset provider -R 'provider[.]cuda' --no-tests=error
```

빌드 결과는 `tmp/build/provider/`에 있습니다. CTest가 테스트를 찾고 `100% tests passed`를 출력하는지 확인하세요. 이 테스트는 라이브러리 로딩, 심벌 내보내기 및 일부 CUDA API 동작을 확인합니다. GPU 실행은 해당 백엔드 테스트로 따로 검증하세요.

## 실행 경로 및 호환성

| 애플리케이션 | 실행 방식 | 검증 범위 |
| --- | --- | --- |
| [PyTorch / CUDA](../../adapters/cuda/README.md) | CUDA 어댑터가 IPC로 `metafluxd`에 요청을 보내면 런타임이 백엔드를 선택합니다. | 수정하지 않은 PyTorch `2.11.0+cu126`으로 Vulkan에서 추론 및 학습 관련 종단 간 테스트 19개를 통과했습니다. |
| [llama.cpp / ggml](../../adapters/ggml/README.md) | `ggml`이 `metafluxd`를 거치지 않고 프로세스 안에서 AMD 또는 Vulkan 백엔드를 호출합니다. | Radeon 780M에서 Qwen2.5 추론을 검증했습니다. GPU 실행 여부는 연산자, 텐서 형태, 데이터 형식 및 메모리 배치에 따라 달라집니다. |

심벌 목록에서 [CUDA Driver](../../adapters/cuda/driver/symbols.def)는 200개 중 161개, [NVML](../../adapters/cuda/nvml/symbols.def)은 131개 중 50개가 구현된 것으로 표시됩니다. 나머지는 스텁입니다. cuDNN, Triton, `torch.compile`(Inductor)은 아직 완전히 지원하지 않습니다. [호환성 세부 정보](../architecture/module-capabilities.md)

## 아키텍처

![MetaFlux Core의 관리형 CUDA 경로와 ggml 직접 실행 경로, 연산 엔진, 하드웨어 플러그인 및 계층형 스토리지 구성도](../architecture/metaflux-core.png)

화살표는 런타임 호출 방향을, `L00`부터 `L10`까지는 소스 코드 계층을 나타냅니다. 스토리지의 `L1`, `L2`, `L3`는 각각 GPU 버퍼 풀, 호스트 메모리, NVMe입니다.

런타임은 버전이 명시된 C ABI를 통해 하드웨어 플러그인을 로드합니다. 컴파일러는 지원하는 PTX를 Kernel IR로 변환한 뒤 CPU 또는 Vulkan 코드를 생성합니다. 실행 엔진과 하드웨어 플러그인은 독립적으로 확장할 수 있습니다.

| 계층 | 디렉터리 | 역할 |
| --- | --- | --- |
| **L00** | [contracts](../../contracts/README.md) | 버전화된 크로스 바운더리 C ABI (`hal`, `operator`, `storage`, `protocol`, `shared`, `driver/linux`), `Deps = ∅` |
| **L01** | [kernel](../../kernel/README.md) | Ring-0 호스트 커널 모듈 및 가상 PCI/vroot 모델 (`kernel/linux/{cdev,vpci,vroot,tests}`) |
| **L02** | [os](../../os/README.md) | 순수 C17 `libc`-only OS 프리미티브 (`metaflux/os/{async_io,privilege}.h`, `os/linux/{privilege,uring}`) |
| **L03** | [hal](../../hal/README.md) | 하드웨어 플랫폼 플러그인 (`cpu`, `gpu/amd-kfd`, `gpu/vulkan`, `power/amd`) 및 순수 C17 `hal/binding` |
| **L04** | [storage](../../storage/README.md) | 계층 메모리 및 NVMe 엔진 (`blockio`, `kvstore/{pager,sparse,moe}`, 멀티 ISA `tiering` 코덱 및 퇴거) |
| **L05** | [compiler](../../compiler/README.md) | PTX 프런트엔드, Kernel IR (`ir`), 영속 캐시, CPU/Vulkan SPIR-V 코드 생성 |
| **L06** | [compute](../../compute/README.md) | 수리 플래너 (`core`), 커널 라이브러리 (`kernels/*`), 실행 엔진 (`engines/{native,vulkan,amd-rdna3,cuda}`) |
| **L07** | [runtime](../../runtime/README.md) | 중립 `core`, 벤더 독립 `session`, `assembly` (플러그인 로드 및 빠른 디스패치), 순수 C17 `client/` |
| **L08** | [transport](../../transport/README.md) | 순수 IPC 및 원격 전송 (`shm`, `cdev`, `vfio-user`, `client/` 및 `worker/` 분리) |
| **L09** | [adapters](../../adapters/README.md) | 순수 C17 생태계 프런트엔드 (`cuda/{driver,cublas,cufft,cusolver,nvml,passthrough}`, `ggml`) |
| **L10** | [services](../../services/README.md) | 상주 호스트 데몬 (`metafluxd`, `metaflux-kvd`, `metaflux-vfio-userd`; `L06`/`L09` 링크 금지) |

## 벤치마크

**측정 시스템** · AMD Ryzen 7 H 255 · Radeon 780M (`gfx1103`) · 30 GiB RAM · WD_BLACK SN7100 1 TB

| 워크로드 | 측정 조건 | 측정값 |
| --- | --- | --- |
| Qwen2.5-7B | 단일 RAG 요청, Qwen2.5-0.5B를 이용한 추측 디코딩 | `54.35 tok/s` |
| Qwen2.5-7B | 동시 요청 64개의 총처리량 | `388.82 tok/s` |
| ResNet-50 | 3×3 FP16 합성곱 4개 층의 총 소요 시간 | `2.843 ms` |
| 32 GiB · NVMe | 단독 실행, 세 번째 읽기 | `7.791 GB/s` |
| 80 GiB · NVMe | 콜드 로드 | `6.06 GB/s` |
| 80 GiB · NVMe | 세 번째 읽기 | `7.206 GB/s` |

스토리지 처리량은 워크로드가 처리한 데이터양을 기준으로 계산합니다. 압축에 따라 실제 디스크 읽기량은 달라집니다. 단일 요청과 동시 요청의 총 생성 속도는 서로 다른 설정에서 측정했습니다. [모델 측정 기록](../architecture/module-capabilities.md)과 [커널 및 스토리지 결과](../performance/2026-12-10-kv-nvme-e2e-serving.md)를 참고하세요.

## 마일스톤 및 진행 상황

현재 **PyTorch 호환성 개선(M4)** 과 **단일 노드 처리량 최적화(M5)** 에 집중하고 있습니다. Batch 221 검증을 마쳤으며 다음 단계는 Batch 222입니다. 아래 표는 [로드맵 진행 상황](../roadmap.md)과 [목표 버전](../release-versioning.md)을 정리한 것입니다.

| 마일스톤 | 릴리스 라인 | 핵심 범위 및 산출물 | 현재 상태 | 적응 진행률 |
| --- | --- | --- | --- | --- |
| **M1 — 기반 및 핵심 ABI** | `v0.1.0` | 버전 관리 `L00` C ABI, 순수 C17 CUDA/cuBLAS/NVML 프로바이더, CPU Kernel IR `interpreter`/`jit`/`aot`, `metafluxd` memfd 전송, `nixos`/`deb`/`rpm`/`tar` 패키징 | **완료** | `100%` — 순수 C17 `libcuda.so.1` 폐포 및 `v0.1.0` 기반 검증 완료 |
| **M2 — 전송, 커널 모듈 및 라이프사이클** | `v0.1.1` – `v0.1.2` | 로컬 `cdev` 및 게스트 `vfio-user` 전송, generation/epoch 라이프사이클 모델, Ring-0 `cdev`/`vpci`/`vroot` 커널 모듈 | **대부분 완료** | `90%` — 라이프사이클 모델 및 로컬 전송 검증 완료 · `metaflux-vfio-userd` 프로덕션 조립 진행 중 |
| **M3 — Vulkan 실행 및 11계층 아키텍처 수렴** | `v0.1.3` | 엄격한 11계층 DAG `L00 → L10`, 2계층 자기 서술 플러그인 ABI `mf_backend_api_v1`, MLIR → SPIR-V 1.6 제로 스필 컴파일러, `L02 os/` 및 `L03 hal/` 분리 | **완료** | `100%` — `check-component-graph` `3/3`, `metafluxd` 정적 Vulkan/HSA 의존성 0, `249`개 제로 스필 SPIR-V 커널 |
| **M4 — Stock PyTorch CUDA-on-Vulkan E2E** | `v0.1.4` | 미수정 Stock PyTorch `2.11.0+cu126` 추론/학습: eager, CUDA Graph, Transformer, GPT-2/Llama, AMP FP16/BF16, SDPA/GQA, 직접 CoopMat Conv2D | **진행 중** | `85%` — `19/19` E2E 테스트・CPU fallback `0`, SyncVal `3/3`・Conv2D 포함, CUDA `161/200` 및 NVML `50/131` 심볼 · `cuDNN`/Inductor/잔여 stub 잔존 |
| **M5 — 단일 장치 처리량 최적화 및 3계층 NVMe 엔진** | `v0.1.5` | AMD RDNA3 `gfx1103` 및 Vulkan-Uni 처리량 개선, 속도 우선 `L1 ↔ L2 ↔ NVMe` `io_uring` 계층 엔진, 병렬 코덱/퇴거, 통합 `./scripts/metaflux` CLI | **진행 중** | `85%` — `32 GiB` Pass 3 `7.791 GB/s`, `80 GiB` Pass 2–3 `7.19–7.21 GB/s`, `Qwen2.5-7B` `54.35 / 253.1 / 388.8 tok/s`, CLI `39/39` 테스트 · 다음 Batch 222 `#244..#249` 및 `soak` |
| **M6 — 장시간 안정성, 패키징 매트릭스 및 릴리스 준비** | `v0.1.6` / `v0.1.8` | 전체 19개 워크로드 SyncVal, 4–24시간 혼합 `soak` 및 pSLC fold 내성, 재현 가능한 패키지/VM 매트릭스, 30B+ MoE 장기 서빙 | **계획됨** | `20%` — `soak` CLI 및 패키징 파이프라인 준비 완료 · `v0.1.8`은 전면 준비 및 명시적 승인 후 진행 |
| **M7 — 멀티벤더 및 이기종 가속기 확장** | `v0.1.9+` / `v0.2` | AMD dGPU 및 Intel/NVIDIA 물리 Vulkan 매트릭스, 안정 C ABI 기반 ARM/RISC-V/FPGA/NPU HAL 플러그인, 추가 생태계 프론트엔드 | **계획됨** | `10%` — 플러그인 ABI 및 중립 `L00–L07` 경계 동결 완료 · 멀티벤더 실기 매트릭스 진행 예정 |

## 개발 및 기여

MetaFlux Core가 도움이 되었다면 GitHub에서 별표(Star)를 눌러 주세요. 버그 수정, 기능 추가, 문서 개선을 위한 풀 리퀘스트도 환영합니다.

변경 사항을 제출할 때는 영향을 받는 실행 경로, 재현 절차, 테스트 결과를 포함해 주세요. 성능에 영향을 주는 변경이라면 하드웨어, 드라이버, 입력 크기, 동일 환경에서 측정한 기준값도 함께 알려 주세요.

[소스 구조](../architecture/repo-layout.md) · [플러그인 API](../architecture/plugin-architecture.md) · [테스트](../../tests/README.md) · [개발 도구](../../tools/README.md)

[로드맵](../roadmap.md) · [패키징 및 배포](../../packaging/README.md) · [버전 관리](../release-versioning.md) · [참고 자료](../../references/README.md)

## 오픈소스 프로젝트 감사

아래 프로젝트는 MetaFlux Core에 개발 도구, 호환성 테스트 대상 및 알고리즘 설계 참고를 제공합니다.

| 프로젝트 | 역할 및 참고 내용 |
| --- | --- |
| [DeepSeek FlashMLA](https://github.com/deepseek-ai/FlashMLA) | 고효율 Multi-head Latent Attention(MLA) 디코딩 및 페이징 KV 캐시 커널 설계 참고 |
| [MiniMax MFlashKV](https://github.com/MiniMax-AI/MFlashKV) | 희소 어텐션(MSA2) 및 비동기 4 KiB NVMe 계층형 KV 캐시 공동 설계 참고 |
| [FlashAttention](https://github.com/Dao-AILab/flash-attention) | IO 인식 타일링 정확 어텐션 알고리즘 참고 |
| [PyTorch](https://github.com/pytorch/pytorch) | 주요 연산 및 CUDA 호환 목표 생태계(`2.11.0+cu126`) |
| [llama.cpp](https://github.com/ggml-org/llama.cpp) · [ggml](https://github.com/ggml-org/ggml) | 추론 프런트엔드, 크로스 플랫폼 텐서 런타임 및 양자화 생태계 |
| [LLVM / MLIR](https://github.com/llvm/llvm-project) | 컴파일러 인프라, MLIR 방언 체계 및 CPU 코드 생성 툴체인 |
| [Khronos Vulkan-Headers](https://github.com/KhronosGroup/Vulkan-Headers) · [SPIRV-Tools](https://github.com/KhronosGroup/SPIRV-Tools) | 이식성 있는 GPU 연산 헤더, 검증 도구 및 SPIR-V 생태계 |
| [Mesa / RADV](https://gitlab.freedesktop.org/mesa/mesa) | 오픈소스 Vulkan 드라이버(`gfx1103` / PHOENIX) 및 계층형 드라이버 설계 선례 |
| [Nix / Nixpkgs](https://github.com/NixOS/nixpkgs) | 재현 가능한 빌드 환경 및 고정 툴체인 패키징 |

## 라이선스

MetaFlux Core는 [MIT + No Capture License (MITNC-1.1)](https://github.com/the-shop/mitnc/blob/main/LICENSE)에 따라 배포됩니다. 별도 라이선스가 명시된 자료에는 해당 조건이 적용됩니다.

소스 코드는 공개되어 있습니다. 제2조는 행위를 기준으로 라이선스 부여 대상에서 제외되는 경우를 정합니다. 제외 대상에 해당하지 않는 사용자는 라이선스 조건에 따라 이 저작물을 사용, 수정, 재배포 및 판매할 수 있습니다.

## 감사의 글

MetaFlux Core는 **Funcity Mushroom Robot Team**에서 제작했습니다.

근무 시간의 20%를 활용해 제 아이디어를 자유롭게 실험할 수 있도록 배려하고 MetaFlux Core 프로젝트의 연구개발 예산도 마련해 주신 상사께 진심으로 감사드립니다.

아울러 기술적 지원을 제공해 준 Google DeepMind, DeepSeek, MiniMax, Z.ai에도 감사드립니다.

## 문의

MetaFlux Core에 관한 질문이나 제안은 <siliconwanderer@icloud.com>로 보내 주세요.
