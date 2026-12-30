param(
    [string]$NdkPath = "",
    [string[]]$Targets = @(
        "aarch64-linux-android",
        "armv7-linux-androideabi",
        "x86_64-linux-android",
        "i686-linux-android"
    ),
    [int]$ApiLevel = 21,
    [switch]$Release = $true
)

$ErrorActionPreference = "Stop"

$ProjectRoot = Split-Path -Parent $PSScriptRoot
$CrateDir = Join-Path $ProjectRoot "rust\cubeguide_solver"
$JniLibsDir = Join-Path $ProjectRoot "app\src\main\jniLibs"

if ([string]::IsNullOrWhiteSpace($NdkPath)) {
    $sdk = if ($env:ANDROID_HOME) { $env:ANDROID_HOME } elseif ($env:ANDROID_SDK_ROOT) { $env:ANDROID_SDK_ROOT } else { Join-Path $env:LOCALAPPDATA "Android\Sdk" }
    $ndkRoot = Join-Path $sdk "ndk"
    if (Test-Path $ndkRoot) {
        $latestNdk = Get-ChildItem $ndkRoot -Directory | Sort-Object Name -Descending | Select-Object -First 1
        if ($latestNdk) { $NdkPath = $latestNdk.FullName }
    }
}

if ([string]::IsNullOrWhiteSpace($NdkPath) -or !(Test-Path $NdkPath)) {
    throw "Android NDK not found. Set ANDROID_HOME or pass -NdkPath."
}

$ToolchainBin = Join-Path $NdkPath "toolchains\llvm\prebuilt\windows-x86_64\bin"
if (!(Test-Path $ToolchainBin)) {
    throw "NDK LLVM toolchain bin not found at $ToolchainBin"
}

$AbiMap = @{
    "aarch64-linux-android"   = @{
        Abi = "arm64-v8a"
        Clang = "aarch64-linux-android${ApiLevel}-clang.cmd"
        LinkerEnv = "CARGO_TARGET_AARCH64_LINUX_ANDROID_LINKER"
        ArEnv = "CARGO_TARGET_AARCH64_LINUX_ANDROID_AR"
        RustFlagsEnv = "CARGO_TARGET_AARCH64_LINUX_ANDROID_RUSTFLAGS"
        ExtraRustFlags = "-C link-arg=-Wl,-z,max-page-size=16384"
    }
    "armv7-linux-androideabi" = @{
        Abi = "armeabi-v7a"
        Clang = "armv7a-linux-androideabi${ApiLevel}-clang.cmd"
        LinkerEnv = "CARGO_TARGET_ARMV7_LINUX_ANDROIDEABI_LINKER"
        ArEnv = "CARGO_TARGET_ARMV7_LINUX_ANDROIDEABI_AR"
        RustFlagsEnv = "CARGO_TARGET_ARMV7_LINUX_ANDROIDEABI_RUSTFLAGS"
        ExtraRustFlags = ""
    }
    "x86_64-linux-android"    = @{
        Abi = "x86_64"
        Clang = "x86_64-linux-android${ApiLevel}-clang.cmd"
        LinkerEnv = "CARGO_TARGET_X86_64_LINUX_ANDROID_LINKER"
        ArEnv = "CARGO_TARGET_X86_64_LINUX_ANDROID_AR"
        RustFlagsEnv = "CARGO_TARGET_X86_64_LINUX_ANDROID_RUSTFLAGS"
        ExtraRustFlags = "-C link-arg=-Wl,-z,max-page-size=16384"
    }
    "i686-linux-android"      = @{
        Abi = "x86"
        Clang = "i686-linux-android${ApiLevel}-clang.cmd"
        LinkerEnv = "CARGO_TARGET_I686_LINUX_ANDROID_LINKER"
        ArEnv = "CARGO_TARGET_I686_LINUX_ANDROID_AR"
        RustFlagsEnv = "CARGO_TARGET_I686_LINUX_ANDROID_RUSTFLAGS"
        ExtraRustFlags = ""
    }
}

$Profile = if ($Release) { "release" } else { "debug" }
$BuildArgs = @("build", "--manifest-path", (Join-Path $CrateDir "Cargo.toml"))
if ($Release) { $BuildArgs += "--release" }

$ar = Join-Path $ToolchainBin "llvm-ar.exe"

foreach ($target in $Targets) {
    $info = $AbiMap[$target]
    if (-not $info) { throw "Unsupported target: $target" }
    $linker = Join-Path $ToolchainBin $info.Clang
    if (!(Test-Path $linker)) { throw "Linker not found: $linker" }

    Set-Item -Path "Env:$($info.LinkerEnv)" -Value $linker
    Set-Item -Path "Env:$($info.ArEnv)" -Value $ar
    if (-not [string]::IsNullOrWhiteSpace($info.ExtraRustFlags)) {
        Set-Item -Path "Env:$($info.RustFlagsEnv)" -Value $info.ExtraRustFlags
    }

    Write-Host "Building cubeguide_solver for $target ($($info.Abi), API $ApiLevel) [$Profile]..."
    & cargo @BuildArgs --target $target
    if ($LASTEXITCODE -ne 0) {
        throw "Cargo build failed for target $target"
    }

    $soSrc = Join-Path $CrateDir "target\$target\$Profile\libcubeguide_solver.so"
    $abiOutDir = Join-Path $JniLibsDir $info.Abi
    New-Item -ItemType Directory -Force -Path $abiOutDir | Out-Null
    Copy-Item $soSrc (Join-Path $abiOutDir "libcubeguide_solver.so") -Force
    $sizeKb = [Math]::Round((Get-Item (Join-Path $abiOutDir "libcubeguide_solver.so")).Length / 1024.0, 1)
    Write-Host "Copied $abiOutDir\libcubeguide_solver.so ($sizeKb KB)"
}
