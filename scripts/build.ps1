# SPDX-License-Identifier: MIT
# One-click Windows build helper for PascalForge v0.1.3 (llama.cpp b13171, sm_61).
# Run from an x64 Developer PowerShell for Visual Studio 2022 with CUDA 12.x on PATH.

[CmdletBinding()]
param(
    [string]$LlamaDir = '..\llama.cpp',
    [string]$BuildDir = 'build',
    [int]$Jobs = 7,
    [string]$Arch = '61-real',
    [switch]$WithTests,
    [switch]$AllowUnsupportedCompiler,
    [switch]$CheckOnly
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

$env:CUDA_DEVICE_ORDER = 'PCI_BUS_ID'
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$PatchRel = 'patches/pascalforge-b13171-v0.1.3.patch'
$PatchPath = Join-Path $RepoRoot ($PatchRel -replace '/', '\')
$ManifestPath = Join-Path $RepoRoot 'SHA256SUMS.txt'
$BaseCommit = '88405c1afe4557e6e90e078650d94d61a3a568aa'

if (-not (Test-Path -LiteralPath $PatchPath)) {
    throw "Patch file not found: $PatchPath"
}

if (Test-Path -LiteralPath $ManifestPath) {
    $entry = Get-Content -LiteralPath $ManifestPath | Where-Object { $_ -like "*  $PatchRel" } | Select-Object -First 1
    if (-not $entry) {
        throw "Manifest missing entry for $PatchRel"
    }
    $expected = ($entry -split '  ', 2)[0].Trim()
    $actual = (Get-FileHash -LiteralPath $PatchPath -Algorithm SHA256).Hash
    if ($actual -ne $expected) {
        throw "SHA-256 mismatch for $PatchRel (expected $expected, got $actual)"
    }
    Write-Host "[OK] Patch SHA-256 verified: $actual"
}

foreach ($tool in @('git', 'cmake', 'nvcc')) {
    if (-not (Get-Command $tool -ErrorAction SilentlyContinue)) {
        throw "Required tool '$tool' not found on PATH."
    }
}

$nvccVer = (& nvcc --version | Out-String)
if ($nvccVer -notmatch 'release 12\.') {
    Write-Warning "CUDA 12.x is required for Pascal (sm_61). CUDA 13+ removed Pascal offline compilation.`n$nvccVer"
}

$TargetLlama = if ([System.IO.Path]::IsPathRooted($LlamaDir)) { $LlamaDir } else { [System.IO.Path]::GetFullPath((Join-Path $RepoRoot $LlamaDir)) }
Write-Host "[INFO] PascalForge root : $RepoRoot"
Write-Host "[INFO] llama.cpp dir    : $TargetLlama"
Write-Host "[INFO] CUDA arch        : $Arch"

function Test-GitApply {
    param([string[]]$GitArgs)
    $prev = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    try {
        & git @GitArgs 2>$null
        return ($LASTEXITCODE -eq 0)
    } finally {
        $ErrorActionPreference = $prev
    }
}

if ($CheckOnly) {
    if (Test-Path -LiteralPath (Join-Path $TargetLlama '.git')) {
        Push-Location -LiteralPath $TargetLlama
        try {
            if (Test-GitApply @('apply', '--check', $PatchPath)) {
                Write-Host '[OK] CheckOnly: patch applies cleanly to existing llama.cpp tree.'
            } elseif (Test-GitApply @('apply', '--reverse', '--check', $PatchPath)) {
                Write-Host '[OK] CheckOnly: patch is already applied in existing llama.cpp tree.'
            } else {
                throw 'CheckOnly: existing llama.cpp tree does not match clean b13171 or applied v0.1.3.'
            }
        } finally {
            Pop-Location
        }
    } else {
        Write-Host '[OK] CheckOnly: prerequisites and patch checksum verified (llama.cpp not yet cloned).'
    }
    exit 0
}

if (-not (Test-Path -LiteralPath $TargetLlama)) {
    Write-Host '[STEP] Cloning llama.cpp...'
    & git clone https://github.com/ggml-org/llama.cpp.git $TargetLlama
    if ($LASTEXITCODE -ne 0) { throw 'git clone failed.' }
}

Push-Location -LiteralPath $TargetLlama
try {
    $head = (& git rev-parse HEAD).Trim()
    if ($head -ne $BaseCommit) {
        Write-Host "[STEP] Checking out b13171 ($BaseCommit)..."
        & git checkout $BaseCommit
        if ($LASTEXITCODE -ne 0) { throw "git checkout $BaseCommit failed." }
    }

    if (Test-GitApply @('apply', '--reverse', '--check', $PatchPath)) {
        Write-Host '[OK] PascalForge v0.1.3 patch is already applied.'
    } else {
        if (-not (Test-GitApply @('apply', '--check', $PatchPath))) {
            throw 'Patch check failed. Start from a clean llama.cpp b13171 checkout.'
        }
        Write-Host '[STEP] Applying PascalForge v0.1.3 patch...'
        & git apply $PatchPath
        if ($LASTEXITCODE -ne 0) { throw 'git apply failed.' }
    }

    $cmakeArgs = @(
        '-S', '.',
        '-B', $BuildDir,
        '-DCMAKE_BUILD_TYPE=Release',
        '-DGGML_CUDA=ON',
        "-DCMAKE_CUDA_ARCHITECTURES=$Arch",
        '-DGGML_CUDA_FORCE_MMQ=ON',
        '-DGGML_CUDA_NO_VMM=ON',
        '-DGGML_CUDA_GRAPHS=ON',
        '-DGGML_CUDA_FA=ON',
        '-DLLAMA_BUILD_TOOLS=ON',
        '-DLLAMA_BUILD_UI=OFF',
        "-DLLAMA_BUILD_TESTS=$(if ($WithTests) { 'ON' } else { 'OFF' })"
    )

    if (Get-Command ninja -ErrorAction SilentlyContinue) {
        $cmakeArgs = @('-G', 'Ninja') + $cmakeArgs
    }

    if ($AllowUnsupportedCompiler) {
        $cmakeArgs += @(
            '-DCMAKE_CUDA_FLAGS=--use-local-env -allow-unsupported-compiler -D_ALLOW_COMPILER_AND_STL_VERSION_MISMATCH -Xcompiler=/utf-8 -diag-suppress=177,221',
            '-DCMAKE_CXX_FLAGS=/O2 /Ob2 /DNDEBUG /utf-8 /EHsc /D_ALLOW_COMPILER_AND_STL_VERSION_MISMATCH',
            '-DCMAKE_C_FLAGS=/O2 /Ob2 /DNDEBUG /utf-8'
        )
    }

    Write-Host '[STEP] Configuring CMake...'
    & cmake @cmakeArgs
    if ($LASTEXITCODE -ne 0) { throw 'CMake configure failed.' }

    $targets = @('ggml-cuda', 'llama-server', 'llama-cli', 'llama-bench')
    if ($WithTests) {
        $targets += @('test-backend-ops', 'llama-perplexity')
    }

    Write-Host "[STEP] Building targets: $($targets -join ', ')..."
    & cmake --build $BuildDir --config Release --parallel $Jobs --target @targets
    if ($LASTEXITCODE -ne 0) { throw 'CMake build failed.' }

    $binPath = Join-Path (Join-Path $TargetLlama $BuildDir) 'bin'
    Write-Host "[DONE] Build succeeded. Binaries are in: $binPath"
} finally {
    Pop-Location
}
