{
  lib,
  pkgs,
}:
let
  manifest = builtins.fromJSON (builtins.readFile ../../toolchains/rocm-1.json);
  packages = {
    clr = pkgs.rocmPackages.clr;
    rocm_runtime = pkgs.rocmPackages.rocm-runtime;
    rocminfo = pkgs.rocmPackages.rocminfo;
    rocm_device_libs = pkgs.rocmPackages.rocm-device-libs;
  };
  manifestPackages = lib.attrNames manifest.packages;
  actualVersions = lib.mapAttrs (_: package: package.version) packages;
  expectedVersions = lib.mapAttrs (_: package: package.version) manifest.packages;
in
assert lib.assertMsg (manifest.schema_version == 1 && manifest.epoch == 1)
  "unsupported ROCm tool manifest epoch";
assert lib.assertMsg (actualVersions == expectedVersions)
  "ROCm tool versions do not match toolchains/rocm-1.json";
pkgs.buildEnv {
  name = "metaflux-rocm-tools-${manifest.rocm_version}";
  paths = lib.attrValues packages;
  pathsToLink = [
    "/bin"
    "/include"
    "/lib"
    "/share"
    "/amdgcn"
  ];
  ignoreCollisions = false;
  passthru = { inherit manifest packages; };
  postBuild = ''
    mkdir -p "$out/share/metaflux/rocm"
    cp ${../../toolchains/rocm-1.json} "$out/share/metaflux/rocm/rocm-1.json"
  '';
  meta = {
    description = "Pinned ROCm/HIP ${manifest.rocm_version} compiler, HIP runtime, and ROCr for gfx1103 host submission";
    platforms = [ "x86_64-linux" ];
  };
}
