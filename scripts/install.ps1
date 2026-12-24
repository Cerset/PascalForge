# SPDX-License-Identifier: MIT
# PascalForge One-Line Windows Installer (v0.1.4, llama.cpp b13681, sm_61)
# Usage:
#   irm https://raw.githubusercontent.com/Cerset/PascalForge/main/scripts/install.ps1 | iex
# Or with options:
#   .\install.ps1 -InstallDir C:\PascalForge-runtime -CnMirror

[CmdletBinding()]
param(
    [string]$InstallDir = (Join-Path (Get-Location).Path 'PascalForge-runtime'),
    [string]$Version = 'v0.1.4',
    [string]$LlamaTag = 'b13681',
    [switch]$CnMirror,
    [string]$Proxy = ''
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

$FullZipName   = "PascalForge-$Version-$LlamaTag-win-x64-cuda12.6-sm61-full.zip"
$PluginZipName = "PascalForge-$Version-$LlamaTag-win-x64-cuda12.6-sm61-ggml-cuda.zip"
$HostZipName   = "llama-$LlamaTag-bin-win-cpu-x64.zip"

$ReleaseBase   = "https://github.com/Cerset/PascalForge/releases/download/$Version"
$UpstreamBase  = "https://github.com/ggml-org/llama.cpp/releases/download/$LlamaTag"
$RawScriptBase = "https://raw.githubusercontent.com/Cerset/PascalForge/$Version/scripts"

function Download-File {
    param([string]$Url, [string]$OutFile)
    $curlExe = Get-Command curl.exe -ErrorAction SilentlyContinue
    if ($curlExe) {
        $args = @('-fL', '--retry', '3', '-o', $OutFile)
        if ($Proxy) { $args += @('-x', $Proxy) }
        $args += $Url
        & $curlExe.Source @args
        return ($LASTEXITCODE -eq 0)
    } else {
        try {
            $iwr = @{ Uri = $Url; OutFile = $OutFile; UseBasicParsing = $true }
            if ($Proxy) { $iwr.Proxy = $Proxy }
            Invoke-WebRequest @iwr
            return $true
        } catch {
            return $false
        }
    }
}

Write-Host "============================================================" -ForegroundColor Cyan
Write-Host "  PascalForge $Version ($LlamaTag) Windows One-Click Installer" -ForegroundColor Cyan
Write-Host "============================================================" -ForegroundColor Cyan

# 1. GPU & driver pre-check
$nvsmi = Get-Command nvidia-smi -ErrorAction SilentlyContinue
if ($nvsmi) {
    $gpuInfo = & $nvsmi.Source --query-gpu=name,compute_cap,driver_version,memory.total --format=csv,noheader 2>$null
    Write-Host "[GPU] Detected:" -ForegroundColor Green
    $gpuInfo | ForEach-Object { Write-Host "  $_" }
    if (($gpuInfo | Out-String) -notmatch '6\.1') {
        Write-Warning "No sm_61 (Compute Capability 6.1) Pascal GPU detected. This build targets Pascal GP10x (GTX 1050-1080 Ti, P104/P106, P4/P40, Titan Xp). Other GPUs will NOT run sm_61 SASS."
    }
} else {
    Write-Warning "nvidia-smi not found. Make sure an NVIDIA R580-branch (or Pascal-compatible) driver is installed."
}

$InstallDir = [System.IO.Path]::GetFullPath($InstallDir)
New-Item -ItemType Directory -Force -Path $InstallDir | Out-Null
$tmpDir = Join-Path ([System.IO.Path]::GetTempPath()) ("pf-install-" + [guid]::NewGuid().ToString('N').Substring(0, 8))
New-Item -ItemType Directory -Force -Path $tmpDir | Out-Null

try {
    [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
    Add-Type -AssemblyName System.IO.Compression.FileSystem

    # 2. Try downloading all-in-one Full ZIP first; fallback to upstream CPU zip + plugin zip
    $fullZip = Join-Path $tmpDir $FullZipName
    Write-Host "[STEP] Downloading $FullZipName..."
    if (Download-File -Url "$ReleaseBase/$FullZipName" -OutFile $fullZip) {
        Write-Host "[STEP] Extracting all-in-one package into $InstallDir..."
        Expand-Archive -LiteralPath $fullZip -DestinationPath $InstallDir -Force
    } else {
        Write-Host "[INFO] Full bundle not available for $Version; combining official $HostZipName + $PluginZipName..." -ForegroundColor Yellow
        $hostZip = Join-Path $tmpDir $HostZipName
        $plugZip = Join-Path $tmpDir $PluginZipName
        if (-not (Download-File -Url "$UpstreamBase/$HostZipName" -OutFile $hostZip)) {
            throw "Failed to download $UpstreamBase/$HostZipName"
        }
        if (-not (Download-File -Url "$ReleaseBase/$PluginZipName" -OutFile $plugZip)) {
            throw "Failed to download $ReleaseBase/$PluginZipName"
        }
        Expand-Archive -LiteralPath $hostZip -DestinationPath $InstallDir -Force
        $plugStage = Join-Path $tmpDir 'plug'
        Expand-Archive -LiteralPath $plugZip -DestinationPath $plugStage -Force
        Copy-Item -LiteralPath (Join-Path $plugStage 'ggml-cuda.dll') -Destination (Join-Path $InstallDir 'ggml-cuda.dll') -Force
    }

    # 3. Ensure setup-cuda-runtime.ps1 is present and run it
    $setupPs1 = Join-Path $InstallDir 'setup-cuda-runtime.ps1'
    if (-not (Test-Path -LiteralPath $setupPs1)) {
        $localSetup = Join-Path $PSScriptRoot 'setup-cuda-runtime.ps1'
        if ($PSScriptRoot -and (Test-Path -LiteralPath $localSetup)) {
            Copy-Item -LiteralPath $localSetup -Destination $setupPs1 -Force
        } elseif (-not (Download-File -Url "$RawScriptBase/setup-cuda-runtime.ps1" -OutFile $setupPs1)) {
            throw "Could not obtain setup-cuda-runtime.ps1"
        }
    }

    $setupParams = @{ TargetDir = $InstallDir }
    if ($CnMirror) { $setupParams.CnMirror = $true }
    if ($Proxy)    { $setupParams.Proxy = $Proxy }
    & $setupPs1 @setupParams

    Write-Host "`n============================================================" -ForegroundColor Green
    Write-Host "  Installation Complete! -> $InstallDir" -ForegroundColor Green
    Write-Host "  Use llama-server.exe / llama-cli.exe as usual." -ForegroundColor Green
    Write-Host "  Recommended for Gemma 2/3/4: -fa on -ctk q8_0 -ctv q8_0" -ForegroundColor Green
    Write-Host "============================================================" -ForegroundColor Green
} finally {
    Remove-Item -LiteralPath $tmpDir -Recurse -Force -ErrorAction SilentlyContinue
}
