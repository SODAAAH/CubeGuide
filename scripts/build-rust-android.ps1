param(
    [string]$NdkPath = "",
    [string[]]$Targets = @("aarch64-linux-android", "x86_64-linux-android"),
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
    "aarch64-linux-android" = @{ Abi = "arm64-v8a"; Clang = "aarch64-linux-android28-clang.cmd"; EnvKey = "CARGO_TARGET_AARCH64_LINUX_ANDROID_LINKER" }
    "x86_64-linux-android"  = @{ Abi = "x86_64";    Clang = "x86_64-linux-android28-clang.cmd";  EnvKey = "CARGO_TARGET_X86_64_LINUX_ANDROID_LINKER" }
}

$Profile = if ($Release) { "release" } else { "debug" }
$BuildArgs = @("build", "--manifest-path", (Join-Path $CrateDir "Cargo.toml"))
if ($Release) { $BuildArgs += "--release" }

foreach ($target in $Targets) {
    $info = $AbiMap[$target]
    if (-not $info) { throw "Unsupported target: $target" }
    $linker = Join-Path $ToolchainBin $info.Clang
    $ar = Join-Path $ToolchainBin "llvm-ar.exe"
    if (!(Test-Path $linker)) { throw "Linker not found: $linker" }

    Set-Item -Path "Env:$($info.EnvKey)" -Value $linker
    $env:CARGO_TARGET_AARCH64_LINUX_ANDROID_AR = $ar
    $env:CARGO_TARGET_X86_64_LINUX_ANDROID_AR = $ar

    Write-Host "Building cubeguide_solver for $target ($($info.Abi)) [$Profile]..."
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
