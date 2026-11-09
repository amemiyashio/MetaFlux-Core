"""Build/install the neutral SDK and consume it without daemon or GPU targets."""
from pathlib import Path
import subprocess

root = Path(__file__).resolve().parents[3]
build = root / "tmp/build/plugin-sdk-check"
prefix = root / "tmp/install/plugin-sdk-check"
consumer = root / "tmp/plugin-sdk-consumer"
def run(*argv):
    print("+", " ".join(map(str, argv)), flush=True)
    subprocess.run(list(map(str, argv)), cwd=root, check=True)
options = {
    "METAFLUX_BUILD_DAEMON": "OFF",
    "METAFLUX_BUILD_COMPILER": "OFF",
    "METAFLUX_BUILD_CUDA_PTX_FRONTEND": "OFF",
    "METAFLUX_BUILD_CPU_BACKEND_COMPILER": "OFF",
    "METAFLUX_BUILD_CPU_BACKEND_RUNTIME": "OFF",
    "METAFLUX_BUILD_AMDGPU_RDNA3_KFD_DIRECT_BACKEND": "OFF",
    "METAFLUX_BUILD_LLAMA_BACKEND": "OFF",
    "METAFLUX_BUILD_CUDA_DRIVER_PROVIDER": "OFF",
    "METAFLUX_BUILD_CUBLAS_PROVIDER": "OFF",
    "METAFLUX_BUILD_NVML_PROVIDER": "OFF",
    "METAFLUX_BUILD_GPU_BACKEND_PASSTHROUGH": "OFF",
    "BUILD_TESTING": "OFF", "METAFLUX_BUILD_TESTS": "OFF",
    "CMAKE_INSTALL_PREFIX": str(prefix),
}
run("cmake", "--preset", "dev", "-B", build, *[f"-D{k}={v}" for k,v in options.items()])
run("cmake", "--build", build, "--parallel", "2")
run("cmake", "--install", build, "--component", "Runtime")
consumer.mkdir(parents=True, exist_ok=True)
(consumer / "CMakeLists.txt").write_text("""cmake_minimum_required(VERSION 3.25)
project(MetaFluxSdkConsumer LANGUAGES C CXX)
find_package(MetaFlux CONFIG REQUIRED)
add_executable(consumer main.cpp)
target_link_libraries(consumer PRIVATE MetaFlux::RuntimeSession MetaFlux::RuntimePluginLoader)
""")
(consumer / "main.cpp").write_text("""#include <metaflux/runtime/session.hpp>
#include <metaflux/runtime/backend_plugin.hpp>
int main() {
  metaflux::runtime::Session session;
  std::string diagnostic;
  auto plugin=metaflux::runtime::BackendPlugin::builtin(nullptr,0,diagnostic);
  return !plugin && !diagnostic.empty() ? 0 : 1;
}
""")
run("cmake", "-S", consumer, "-B", consumer / "build", "-G", "Ninja",
    "-DCMAKE_C_COMPILER=clang", "-DCMAKE_CXX_COMPILER=clang++", f"-DCMAKE_PREFIX_PATH={prefix}")
run("cmake", "--build", consumer / "build", "--parallel", "2")
run(consumer / "build/consumer")
print("Installed neutral runtime/plugin SDK consumed without daemon or GPU dependencies")
