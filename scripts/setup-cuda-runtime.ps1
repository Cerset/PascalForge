# SPDX-License-Identifier: MIT
# PascalForge Windows CUDA 12.6 Runtime Helper
# Checks for CUDA 12.6-12.9 runtime DLLs (cudart64_12.dll, cublas64_12.dll, cublasLt64_12.dll).
# If missing, downloads official NVIDIA PyPI CUDA 12.6 wheels (SHA-256 verified) and extracts
# ONLY those 3 DLLs into TargetDir — no Python or 3 GB CUDA Toolkit installation required.

# Optional env vars (also honored when double-clicking setup-cuda-runtime.bat):
#   $env:PASCALFORGE_CN_MIRROR = '1'                    # Use Tsinghua PyPI mirror
#   $env:PASCALFORGE_PROXY     = 'http://127.0.0.1:...' # Optional HTTP proxy

[CmdletBinding()]
param(
    [string]$TargetDir = $PSScriptRoot,
    [switch]$ForceDownload,
    [switch]$CnMirror = ($env:PASCALFORGE_CN_MIRROR -eq '1'),
    [string]$Proxy = $(if ($env:PASCALFORGE_PROXY) { $env:PASCALFORGE_PROXY } else { '' })
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

$RequiredDlls = @('cudart64_12.dll', 'cublas64_12.dll', 'cublasLt64_12.dll')

# Pinned official NVIDIA CUDA 12.6 wheels from PyPI
$Wheels = @(
    @{
        Name    = 'nvidia_cuda_runtime_cu12-12.6.77-py3-none-win_amd64.whl'
        Url     = 'https://files.pythonhosted.org/packages/fa/76/4c80fa138333cc975743fd0687a745fccb30d167f906f13c1c7f9a85e5ea/nvidia_cuda_runtime_cu12-12.6.77-py3-none-win_amd64.whl'
        CnUrl   = 'https://pypi.tuna.tsinghua.edu.cn/packages/fa/76/4c80fa138333cc975743fd0687a745fccb30d167f906f13c1c7f9a85e5ea/nvidia_cuda_runtime_cu12-12.6.77-py3-none-win_amd64.whl'
        Sha256  = '86c58044c824bf3c173c49a2dbc7a6c8b53cb4e4dca50068be0bf64e9dab3f7f'
        Extract = @('cudart64_12.dll')
        SizeMB  = '0.85 MB'
    },
    @{
        Name    = 'nvidia_cublas_cu12-12.6.4.1-py3-none-win_amd64.whl'
        Url     = 'https://files.pythonhosted.org/packages/84/f7/985e9bdbe3e0ac9298fcc8cfa51a392862a46a0ffaccbbd56939b62a9c83/nvidia_cublas_cu12-12.6.4.1-py3-none-win_amd64.whl'
        CnUrl   = 'https://pypi.tuna.tsinghua.edu.cn/packages/84/f7/985e9bdbe3e0ac9298fcc8cfa51a392862a46a0ffaccbbd56939b62a9c83/nvidia_cublas_cu12-12.6.4.1-py3-none-win_amd64.whl'
        Sha256  = '9e4fa264f4d8a4eb0cdbd34beadc029f453b3bafae02401e999cf3d5a5af75f8'
        Extract = @('cublas64_12.dll', 'cublasLt64_12.dll')
        SizeMB  = '414 MB'
    }
)

$TargetDir = [System.IO.Path]::GetFullPath($TargetDir)
if (-not (Test-Path -LiteralPath $TargetDir)) {
    New-Item -ItemType Directory -Force -Path $TargetDir | Out-Null
}

function Test-Cuda126Dll {
    param([string]$DllPath)
    if (-not (Test-Path -LiteralPath $DllPath)) { return $false }
    try {
        $vi = (Get-Item -LiteralPath $DllPath).VersionInfo
        # NVIDIA cudart64_12.dll uses commas in FileVersion (6,14,11,12060) and dots in ProductName (12.6.77)
        $verText = "$($vi.ProductName) $($vi.FileDescription) $($vi.ProductVersion) $($vi.FileVersion)"
        if ($verText -match '12\.([6-9])([\.\s]|$)') { return $true }
        if ($verText -match '[\.,]120([6-9])\d') { return $true }
        return $false
    } catch {
        return $false
    }
}

function Find-ExistingCuda126Dir {
    $candidates = New-Object System.Collections.Generic.List[string]
    $candidates.Add($TargetDir)
    if ($env:CUDA_PATH) { $candidates.Add((Join-Path $env:CUDA_PATH 'bin')) }
    foreach ($v in @('v12.9', 'v12.8', 'v12.7', 'v12.6')) {
        $candidates.Add("C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\$v\bin")
    }
    foreach ($p in ($env:PATH -split ';')) {
        if ($p -and $p.Trim()) { $candidates.Add($p.Trim()) }
    }

    foreach ($dir in ($candidates | Select-Object -Unique)) {
        if (-not (Test-Path -LiteralPath $dir)) { continue }
        $cudart = Join-Path $dir 'cudart64_12.dll'
        $cublas = Join-Path $dir 'cublas64_12.dll'
        $cublasLt = Join-Path $dir 'cublasLt64_12.dll'
        if ((Test-Path -LiteralPath $cudart) -and (Test-Path -LiteralPath $cublas) -and (Test-Path -LiteralPath $cublasLt)) {
            if (Test-Cuda126Dll $cudart) {
                return $dir
            }
        }
    }
    return $null
}

function Download-File {
    param([string]$Url, [string]$OutFile)
    $curlExe = Get-Command curl.exe -ErrorAction SilentlyContinue
    if ($curlExe) {
        $curlArgs = @('-fL', '--retry', '3', '-o', $OutFile)
        if ($Proxy) { $curlArgs += @('-x', $Proxy) }
        $curlArgs += $Url
        $prevEap = $ErrorActionPreference
        $ErrorActionPreference = 'Continue'
        try {
            & $curlExe.Source @curlArgs
            $curlExit = $LASTEXITCODE
        } finally {
            $ErrorActionPreference = $prevEap
        }
        if ($curlExit -eq 0 -and (Test-Path -LiteralPath $OutFile)) {
            return $true
        }
        Remove-Item -LiteralPath $OutFile -Force -ErrorAction SilentlyContinue
        Write-Warning "curl.exe failed (exit $curlExit); falling back to PowerShell Invoke-WebRequest (honors Windows system proxy)..."
    }
    try {
        $iwrArgs = @{ Uri = $Url; OutFile = $OutFile; UseBasicParsing = $true }
        if ($Proxy) { $iwrArgs.Proxy = $Proxy }
        $prevProgress = $ProgressPreference
        $ProgressPreference = 'SilentlyContinue'
        try {
            Invoke-WebRequest @iwrArgs
        } finally {
            $ProgressPreference = $prevProgress
        }
        return (Test-Path -LiteralPath $OutFile)
    } catch {
        Remove-Item -LiteralPath $OutFile -Force -ErrorAction SilentlyContinue
        Write-Warning "Invoke-WebRequest download failed: $($_.Exception.Message)"
        return $false
    }
}

Write-Host "=== PascalForge CUDA 12.6 Runtime Setup ===" -ForegroundColor Cyan
Write-Host "Target directory: $TargetDir"

# Check MSVC runtime
if (-not (Test-Path -LiteralPath (Join-Path $env:SystemRoot 'System32\msvcp140.dll'))) {
    Write-Warning "MSVCP140.dll not found in System32. If llama-server fails to start, install Microsoft Visual C++ 2015-2022 Redistributable (x64)."
}

if (-not $ForceDownload) {
    $existingDir = Find-ExistingCuda126Dir
    if ($existingDir) {
        if ($existingDir.TrimEnd('\').ToLowerInvariant() -eq $TargetDir.TrimEnd('\').ToLowerInvariant()) {
            Write-Host "[OK] CUDA 12.6-12.9 runtime DLLs are already present in $TargetDir." -ForegroundColor Green
        } else {
            Write-Host "[OK] Found system CUDA 12.6-12.9 runtime in: $existingDir" -ForegroundColor Green
            Write-Host "[STEP] Copying the 3 runtime DLLs locally so PascalForge works standalone..."
            foreach ($dll in $RequiredDlls) {
                Copy-Item -LiteralPath (Join-Path $existingDir $dll) -Destination (Join-Path $TargetDir $dll) -Force
            }
            Write-Host "[OK] Copied cudart64_12.dll, cublas64_12.dll, cublasLt64_12.dll." -ForegroundColor Green
        }
        $needDownload = $false
    } else {
        $needDownload = $true
    }
} else {
    $needDownload = $true
}

if ($needDownload) {
    Write-Host "[INFO] No CUDA 12.6-12.9 runtime found on system (old CUDA 12.4 is incompatible)." -ForegroundColor Yellow
    Write-Host "[INFO] Downloading official NVIDIA CUDA 12.6 runtime wheels from PyPI (~415 MB total, one-time)..." -ForegroundColor Yellow

    Add-Type -AssemblyName System.IO.Compression.FileSystem
    $tmpDir = Join-Path ([System.IO.Path]::GetTempPath()) ("pf-cuda126-" + [guid]::NewGuid().ToString('N').Substring(0, 8))
    $stageDir = Join-Path $tmpDir 'cuda-stage'
    New-Item -ItemType Directory -Force -Path $tmpDir, $stageDir | Out-Null

    try {
        [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
        foreach ($w in $Wheels) {
            $url = if ($CnMirror) { $w.CnUrl } else { $w.Url }
            $whlPath = Join-Path $tmpDir $w.Name
            Write-Host "[STEP] Downloading $($w.Name) ($($w.SizeMB))..."
            if (-not (Download-File -Url $url -OutFile $whlPath)) {
                throw "Download failed for $($w.Name) (existing files were not modified)"
            }

            $actualHash = (Get-FileHash -LiteralPath $whlPath -Algorithm SHA256).Hash.ToLowerInvariant()
            if ($actualHash -ne $w.Sha256) {
                throw "SHA-256 mismatch for $($w.Name)! Expected $($w.Sha256), got $actualHash (existing files were not modified)"
            }
            Write-Host "[OK] Verified SHA-256: $($actualHash.Substring(0, 16))..." -ForegroundColor Green

            $zip = [System.IO.Compression.ZipFile]::OpenRead($whlPath)
            try {
                foreach ($dllName in $w.Extract) {
                    $entry = $zip.Entries | Where-Object { $_.Name -ieq $dllName } | Select-Object -First 1
                    if (-not $entry) { throw "Could not find $dllName inside $($w.Name)" }
                    [System.IO.Compression.ZipFileExtensions]::ExtractToFile($entry, (Join-Path $stageDir $dllName), $true)
                    Write-Host "[OK] Staged $dllName ($([math]::Round($entry.Length / 1MB, 2)) MB)" -ForegroundColor Green
                }
            } finally {
                $zip.Dispose()
            }
        }

        # Commit all 3 verified DLLs into TargetDir only after all wheels succeeded
        foreach ($dll in $RequiredDlls) {
            Copy-Item -LiteralPath (Join-Path $stageDir $dll) -Destination (Join-Path $TargetDir $dll) -Force
            Write-Host "[OK] Installed $dll" -ForegroundColor Green
        }
    } finally {
        Remove-Item -LiteralPath $tmpDir -Recurse -Force -ErrorAction SilentlyContinue
    }
}

# Verify with llama-server.exe if present in TargetDir
$serverExe = Join-Path $TargetDir 'llama-server.exe'
if (Test-Path -LiteralPath $serverExe) {
    Write-Host "`n[STEP] Verifying Pascal CUDA device detection..."
    $env:CUDA_DEVICE_ORDER = 'PCI_BUS_ID'
    $prevEap = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    try {
        $devOut = (& $serverExe --list-devices 2>&1 | ForEach-Object { "$_" })
    } finally {
        $ErrorActionPreference = $prevEap
    }
    $devOut | ForEach-Object { Write-Host "  $_" }
    if (($devOut | Out-String) -match 'CUDA0:') {
        Write-Host "`n[SUCCESS] PascalForge CUDA backend is active and ready!" -ForegroundColor Green
    } else {
        Write-Warning "No CUDA device detected! Check that you have an NVIDIA Pascal (sm_61) GPU with R580-branch or Pascal-compatible driver installed."
        exit 1
    }
} else {
    Write-Host "`n[DONE] CUDA 12.6 runtime DLLs are ready in $TargetDir." -ForegroundColor Green
}
