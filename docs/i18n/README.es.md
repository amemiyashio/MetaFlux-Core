# MetaFlux Core

[English](../../README.md) | [简体中文](README.zh-CN.md) | [繁體中文](README.zh-TW.md) | [日本語](README.ja.md) | [한국어](README.ko.md) | [Deutsch](README.de.md) | [Français](README.fr.md) | **Español** | [Русский](README.ru.md)

> **Base universal para la compatibilidad y ejecución de aplicaciones de cómputo**\
> Una ABI de C estable permite ejecutar aplicaciones en distintas plataformas de hardware, con alto rendimiento por nodo y sobreasignación de almacenamiento en tres niveles (`L1 ↔ L2 ↔ NVMe`).

[v0.1.0](../../VERSION) · [Inicio rápido](#inicio-rápido) · [Ejecución y compatibilidad](#ejecución-y-compatibilidad) · [Arquitectura](#arquitectura) · [Rendimiento](#rendimiento) · [Hitos](#hitos-y-progreso) · [Documentación](../README.md) · [MITNC-1.1](https://github.com/the-shop/mitnc/blob/main/LICENSE)

MetaFlux Core está diseñado para la **computación heterogénea con múltiples dispositivos de distintos fabricantes y arquitecturas**. Separa las interfaces de las aplicaciones de los backends de hardware para que PyTorch y `llama.cpp` sigan usando CUDA y `ggml`, respectivamente. El objetivo es ejecutar las operaciones compatibles en CPU y GPU integradas o dedicadas con el mismo código de aplicación y la menor sobrecarga posible.

El motor de ejecución nativo carga dinámicamente varios complementos de hardware mediante una ABI de C estable y reúne sus dispositivos en una lista común. La [prueba de integración multidispositivo](../../tests/architecture/session_native_exec.cpp) envía operaciones a una CPU y a una GPU AMD RDNA 3 en una misma sesión y comprueba los resultados de ambos dispositivos. También se ha verificado Vulkan-Uni en una Radeon 780M. La [interfaz de complementos](../architecture/plugin-architecture.md) prevé futuras ampliaciones a ARM64, RISC-V, FPGA y NPU.

Cuando los pesos del modelo y las cachés KV superan la memoria disponible en la GPU, el motor de almacenamiento migra y precarga datos bajo demanda entre **el grupo de búferes de la GPU, la memoria del sistema y la unidad NVMe**. Este diseño por niveles busca aprovechar al máximo los recursos de cómputo y el ancho de banda de cada nivel para maximizar el rendimiento de extremo a extremo.

## Inicio rápido

Las pruebas se ejecutan en Linux x86-64. Instala Nix, activa `nix-command` y `flakes` y abre el entorno de desarrollo desde la raíz del repositorio.

```sh
nix develop .
```

En el entorno de desarrollo, compila las bibliotecas y ejecuta las pruebas.

```sh
cmake --preset provider -DMETAFLUX_NVIDIA_HEADER_DIR="$METAFLUX_NVIDIA_HEADER_DIR"
cmake --build --preset provider --parallel 4
ctest --preset provider -R 'provider[.]cuda' --no-tests=error
```

Los archivos generados se encuentran en `tmp/build/provider/`. Comprueba que CTest detecta las pruebas y muestra `100% tests passed`. Las pruebas verifican la carga de bibliotecas, los símbolos exportados y determinadas funciones de la API CUDA. Para comprobar la ejecución en GPU, ejecuta por separado las pruebas del backend.

## Ejecución y compatibilidad

| Aplicación | Ejecución | Alcance de las pruebas |
| --- | --- | --- |
| [PyTorch / CUDA](../../adapters/cuda/README.md) | El adaptador CUDA envía las solicitudes a `metafluxd` mediante IPC. El entorno de ejecución elige el backend. | PyTorch `2.11.0+cu126` sin modificar superó 19 pruebas de extremo a extremo de inferencia y entrenamiento en Vulkan. |
| [llama.cpp / ggml](../../adapters/ggml/README.md) | `ggml` llama al backend de AMD o Vulkan dentro del proceso de la aplicación, sin `metafluxd`. | Inferencia de Qwen2.5 en Radeon 780M. La ejecución en GPU depende de la operación, la forma del tensor, el tipo de datos y su disposición en memoria. |

Las tablas de símbolos indican que se han implementado 161 de las 200 entradas de [CUDA Driver](../../adapters/cuda/driver/symbols.def) y 50 de las 131 de [NVML](../../adapters/cuda/nvml/symbols.def). El resto son funciones sin implementar. La compatibilidad con cuDNN, Triton y `torch.compile` (Inductor) es parcial. [Detalles de compatibilidad](../architecture/module-capabilities.md)

## Arquitectura

![Arquitectura de MetaFlux Core con las rutas de CUDA gestionada y de ggml directa, los motores de cálculo, los módulos de hardware y el almacenamiento por niveles](../architecture/metaflux-core.png)

Las flechas indican las llamadas durante la ejecución. Las capas del código fuente se numeran de `L00` a `L10`. Los niveles de almacenamiento `L1`, `L2` y `L3` corresponden al grupo de búferes de la GPU, la memoria del sistema y la unidad NVMe.

El entorno de ejecución carga los complementos de hardware mediante una ABI de C versionada. El compilador traduce el subconjunto de PTX compatible a Kernel IR y genera código para CPU o Vulkan. Los motores de ejecución y los complementos de hardware pueden ampliarse de forma independiente.

| Capa | Directorio | Responsabilidad |
| --- | --- | --- |
| **L00** | [contracts](../../contracts/README.md) | ABI C versionada entre fronteras (`hal`, `operator`, `storage`, `protocol`, `shared`, `driver/linux`), `Deps = ∅` |
| **L01** | [kernel](../../kernel/README.md) | Módulos de kernel Linux Ring-0 y modelos virtuales PCI/vroot (`kernel/linux/{cdev,vpci,vroot,tests}`) |
| **L02** | [os](../../os/README.md) | Primitivas OS C17 `libc`-only (`metaflux/os/{async_io,privilege}.h`, `os/linux/{privilege,uring}`) |
| **L03** | [hal](../../hal/README.md) | Plugins de hardware (`cpu`, `gpu/amd-kfd`, `gpu/vulkan`, `power/amd`) y `hal/binding` C17 puro |
| **L04** | [storage](../../storage/README.md) | Motor de memoria jerárquica y NVMe (`blockio`, `kvstore/{pager,sparse,moe}`, `tiering` multi-ISA códec y expulsión) |
| **L05** | [compiler](../../compiler/README.md) | Frontend PTX, Kernel IR (`ir`), caché persistente y generación CPU / Vulkan SPIR-V |
| **L06** | [compute](../../compute/README.md) | Planificadores (`core`), bibliotecas de kernels (`kernels/*`) y motores de ejecución (`engines/{native,vulkan,amd-rdna3,cuda}`) |
| **L07** | [runtime](../../runtime/README.md) | `core` neutral, `session` sin proveedor, `assembly` (carga de plugins y despacho rápido) y `client/` C17 puro |
| **L08** | [transport](../../transport/README.md) | Transportes IPC puros y remotos (`shm`, `cdev`, `vfio-user`, divididos en `client/` y `worker/`) |
| **L09** | [adapters](../../adapters/README.md) | Frontends de ecosistema C17 puros (`cuda/{driver,cublas,cufft,cusolver,nvml,passthrough}`, `ggml`) |
| **L10** | [services](../../services/README.md) | Demonios persistentes (`metafluxd`, `metaflux-kvd`, `metaflux-vfio-userd`; prohibido enlazar `L06`/`L09`) |

## Rendimiento

**Equipo de prueba** · AMD Ryzen 7 H 255 · Radeon 780M (`gfx1103`) · 30 GiB RAM · WD_BLACK SN7100 1 TB

| Carga | Configuración | Resultado medido |
| --- | --- | --- |
| Qwen2.5-7B | Una solicitud RAG, decodificación especulativa con Qwen2.5-0.5B | `54.35 tok/s` |
| Qwen2.5-7B | Total de 64 solicitudes simultáneas | `388.82 tok/s` |
| ResNet-50 | Tiempo total de cuatro convoluciones 3×3 en FP16 | `2.843 ms` |
| 32 GiB · NVMe | Prueba aislada, tercera pasada | `7.791 GB/s` |
| 80 GiB · NVMe | Carga en frío | `6.06 GB/s` |
| 80 GiB · NVMe | Tercera pasada | `7.206 GB/s` |

El rendimiento del almacenamiento se calcula a partir de los datos procesados por la aplicación. La compresión cambia el volumen que se lee del disco. Las tasas individual y agregada corresponden a configuraciones distintas. Consulta las [mediciones de inferencia](../architecture/module-capabilities.md) y los [resultados de kernels y almacenamiento](../performance/2026-12-10-kv-nvme-e2e-serving.md).

## Hitos y progreso

Las prioridades son la **compatibilidad con PyTorch (M4)** y el **rendimiento por nodo (M5)**. El lote 221 superó las pruebas y el siguiente será el 222. La tabla resume el [avance de la hoja de ruta](../roadmap.md) y las [versiones previstas](../release-versioning.md).

| Hito | Línea de versión | Alcance y entregables | Estado | Progreso de adaptación |
| --- | --- | --- | --- | --- |
| **M1 — Base y ABI central** | `v0.1.0` | ABI C versionada `L00`, proveedores CUDA/cuBLAS/NVML en C17 puro, Kernel IR CPU `interpreter`/`jit`/`aot`, transporte memfd `metafluxd`, empaquetado `nixos`/`deb`/`rpm`/`tar` | **Completado** | `100%` — clausura C17 pura de `libcuda.so.1` y base `v0.1.0` verificadas |
| **M2 — Transporte, kernel y ciclo de vida** | `v0.1.1` – `v0.1.2` | Transportes locales `cdev` e invitado `vfio-user`, modelo de generación/época, módulos kernel Ring-0 `cdev`/`vpci`/`vroot` | **Casi completado** | `90%` — modelo de ciclo de vida y transportes locales verificados · ensamblaje productivo de `vfio-userd` pendiente |
| **M3 — Ejecución Vulkan y convergencia 11 capas** | `v0.1.3` | DAG estricto de 11 capas `L00 → L10`, ABI de plugins autodescriptiva en 2 niveles `mf_backend_api_v1`, compilador MLIR → SPIR-V 1.6 zero-spill, separación `L02 os/` y `L03 hal/` | **Completado** | `100%` — `check-component-graph` `3/3`, cero símbolos estáticos Vulkan/HSA en `metafluxd`, `249` kernels SPIR-V zero-spill |
| **M4 — Stock PyTorch CUDA-on-Vulkan E2E** | `v0.1.4` | Inferencia y entrenamiento en Stock PyTorch `2.11.0+cu126` sin cambios: eager, CUDA Graph, Transformer, GPT-2/Llama, AMP FP16/BF16, SDPA/GQA, Conv2D CoopMat directo | **En progreso** | `85%` — `19/19` pruebas E2E con `0` fallback CPU, SyncVal `3/3` incl. Conv2D, `161/200` símbolos CUDA y `50/131` NVML · `cuDNN`/Inductor/stubs restantes abiertos |
| **M5 — Optimización del rendimiento por dispositivo y NVMe 3 niveles** | `v0.1.5` | Optimización del rendimiento de AMD RDNA3 `gfx1103` y Vulkan-Uni, almacenamiento por niveles `L1 ↔ L2 ↔ NVMe` con `io_uring` priorizando velocidad, codec/spiller paralelo, CLI `./scripts/metaflux` | **En progreso** | `85%` — `32 GiB` Pass 3 `7.791 GB/s`, `80 GiB` Pass 2–3 `7.19–7.21 GB/s`, `Qwen2.5-7B` `54.35 / 253.1 / 388.8 tok/s`, CLI `39/39` pruebas · sigue Batch 222 `#244..#249` y `soak` |
| **M6 — Estabilidad prolongada y preparación de release** | `v0.1.6` / `v0.1.8` | SyncVal en las 19 cargas, `soak` mixto 4–24h y resiliencia pSLC-fold, matriz reproducible de paquetes/VM, servicio continuo 30B+ MoE | **Planificado** | `20%` — CLI `soak` y empaquetado listos · `v0.1.8` aplazada hasta madurez total y aprobación explícita |
| **M7 — Expansión multivendedor y heterogénea** | `v0.1.9+` / `v0.2` | Matriz física AMD dGPU, Intel/NVIDIA Vulkan, plugins HAL ARM/RISC-V/FPGA/NPU sobre ABI C estable, más frontends de ecosistema | **Planificado** | `10%` — ABI de plugins y límites neutrales `L00–L07` congelados · matriz física multivendedor abierta |

## Desarrollo y contribuciones

Si MetaFlux Core te resulta útil, puedes darle una estrella en GitHub. También te invitamos a enviar pull requests para corregir errores, añadir funciones o mejorar la documentación.

Describe la ruta de ejecución afectada, los pasos para reproducir el caso y los resultados de las pruebas. Para los cambios de rendimiento, incluye el hardware, los controladores, el tamaño de las entradas y una medición de referencia en el mismo equipo.

[Estructura del código](../architecture/repo-layout.md) · [API de complementos](../architecture/plugin-architecture.md) · [Pruebas](../../tests/README.md) · [Herramientas de desarrollo](../../tools/README.md)

[Hoja de ruta](../roadmap.md) · [Paquetes y despliegue](../../packaging/README.md) · [Versionado](../release-versioning.md) · [Referencias](../../references/README.md)

## Agradecimientos a proyectos de código abierto

Los siguientes proyectos proporcionan a MetaFlux Core herramientas de desarrollo, objetivos de prueba de compatibilidad y referencias de diseño de algoritmos.

| Proyecto | Función / Referencia |
| --- | --- |
| [DeepSeek FlashMLA](https://github.com/deepseek-ai/FlashMLA) | Referencia de diseño para decodificación eficiente Multi-head Latent Attention (MLA) y kernels de caché KV paginada |
| [MiniMax MFlashKV](https://github.com/MiniMax-AI/MFlashKV) | Referencia de diseño para atención dispersa (MSA2) y caché KV jerárquica asíncrona de 4 KiB sobre NVMe |
| [FlashAttention](https://github.com/Dao-AILab/flash-attention) | Referencia para algoritmos de atención exacta por bloques conscientes de E/S |
| [PyTorch](https://github.com/pytorch/pytorch) | Ecosistema objetivo principal de cómputo y compatibilidad CUDA (`2.11.0+cu126`) |
| [llama.cpp](https://github.com/ggml-org/llama.cpp) · [ggml](https://github.com/ggml-org/ggml) | Frontend de inferencia, motor tensorial multiplataforma y ecosistema de cuantización |
| [LLVM / MLIR](https://github.com/llvm/llvm-project) | Infraestructura de compilación, dialectos MLIR y generación de código CPU |
| [Khronos Vulkan-Headers](https://github.com/KhronosGroup/Vulkan-Headers) · [SPIRV-Tools](https://github.com/KhronosGroup/SPIRV-Tools) | Cabeceras portables de cómputo GPU, herramientas de validación y ecosistema SPIR-V |
| [Mesa / RADV](https://gitlab.freedesktop.org/mesa/mesa) | Controlador Vulkan de código abierto (`gfx1103` / PHOENIX) y precedente de arquitectura en capas |
| [Nix / Nixpkgs](https://github.com/NixOS/nixpkgs) | Entorno de compilación reproducible y empaquetado de toolchains fijados |

## Licencia

MetaFlux Core se distribuye bajo la licencia [MIT + No Capture License (MITNC-1.1)](https://github.com/the-shop/mitnc/blob/main/LICENSE). Los materiales con licencia propia conservan sus condiciones.

El código fuente está disponible públicamente. El apartado 2 define las conductas que dan lugar a la exclusión. Quienes no estén excluidos pueden usar, modificar, redistribuir y vender la obra conforme a los términos de la licencia.

## Agradecimientos

Presentado por **Funcity Mushroom Robot Team**.

Muchas gracias a mi responsable por darme la libertad de dedicar el 20 % de mi jornada laboral a explorar mis propias ideas y por asignar un presupuesto de I+D para el proyecto MetaFlux Core.

Gracias también a Google DeepMind, DeepSeek, MiniMax y Z.ai por su apoyo técnico.

## Contacto

Si tienes preguntas o sugerencias sobre MetaFlux Core, escribe a <siliconwanderer@icloud.com>.
