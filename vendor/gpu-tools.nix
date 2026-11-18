{ pkgs }:
let
  amd = pkgs.rocmPackages;
  rocm = builtins.fromJSON (builtins.readFile ../toolchains/rocm-1.json);

  # The project nixpkgs pin supplies 0.11.4. The 780M capture used 0.11.5.
  monitorPkgs = import (builtins.fetchTarball {
    url = "https://releases.nixos.org/nixpkgs/nixpkgs-26.11pre1122334.e21fec321d73/nixexprs.tar.zst";
    sha256 = "sha256-i4bQ1+DYOg+08KQNJDtmhTlFnn1DYUMKGzVOfBt23mQ=";
  }) { inherit (pkgs.stdenv.hostPlatform) system; };
  monitor = monitorPkgs.amdgpu_top;
  profiler = amd.rocprofiler-sdk;
in
assert amd.rocm-runtime.version == rocm.packages.rocm_runtime.version;
assert amd.rocminfo.version == rocm.packages.rocminfo.version;
assert profiler.version == rocm.rocm_version;
assert monitor.version == "0.11.5";
pkgs.linkFarm "metaflux-vendor-gpu-tools" {
  "amd/rocr-runtime" = amd.rocm-runtime;
  "amd/rocminfo" = amd.rocminfo;
  "amd/rocprofiler-sdk" = profiler;
  "umio-yasuno/amdgpu_top" = monitor;
  "bin/rocminfo" = "${amd.rocminfo}/bin/rocminfo";
  "bin/rocprofv3" = "${profiler}/bin/rocprofv3";
  "bin/rocprofv3-avail" = "${profiler}/bin/rocprofv3-avail";
  "bin/amdgpu_top" = "${monitor}/bin/amdgpu_top";
}
