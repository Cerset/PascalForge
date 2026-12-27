# SPDX-License-Identifier: MIT
# PascalForge One-Line In-Place Patcher for Windows x64 (v0.2.0 / llama.cpp b13707, sm_61)
# v0.2.0 was tested on Windows CPU builds b13368, b13707 and b13727.
#
# Usage inside an existing llama.cpp directory (PowerShell):
#   irm https://raw.githubusercontent.com/Cerset/PascalForge/v0.2.0/scripts/patch.ps1 | iex
#
# Optional env vars (work cleanly with `irm ... | iex`):
#   $env:PASCALFORGE_CN_MIRROR = '1'                  # Use Tsinghua PyPI mirror for CUDA 12.6 DLLs
#   $env:PASCALFORGE_PROXY     = 'http://127.0.0.1:...' # Optional HTTP proxy
#   $env:PASCALFORGE_VERSION   = 'v0.2.0'             # Override release tag

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

function Invoke-PascalForgePatch {
    param(
        [string]$TargetDir   = (Get-Location).Path,
        [string]$Version     = $(if ($env:PASCALFORGE_VERSION) { $env:PASCALFORGE_VERSION } else { 'v0.2.0' }),
        [string]$LlamaTag    = '',
        [switch]$CnMirror    = ($env:PASCALFORGE_CN_MIRROR -eq '1'),
        [string]$Proxy       = $(if ($env:PASCALFORGE_PROXY) { $env:PASCALFORGE_PROXY } else { '' }),
        [string]$LocalZip    = ''
    )

    $KnownReleases = @{
        'v0.2.0' = @{
            LlamaTag  = 'b13707'
            DllSha256 = 'ed2c6e1692a85e83977ac3f53b7b7f1b356fa4eb5cbd72c08e0a1506112a8667'
            PlugMB    = '37 MB'
        }
        'v0.1.4' = @{
            LlamaTag  = 'b13681'
            DllSha256 = '297dfd63b558eff195b2d6c880a9678aa99bdc771508d27c77b796b86275f24d'
            PlugMB    = '27 MB'
        }
    }

    $ReleaseInfo = if ($KnownReleases.ContainsKey($Version)) { $KnownReleases[$Version] } else { $null }
    if (-not $LlamaTag) {
        $LlamaTag = if ($ReleaseInfo) { $ReleaseInfo.LlamaTag } else { 'b13707' }
    }
    $ExpectedDllSha256 = if ($ReleaseInfo) { $ReleaseInfo.DllSha256 } else { '' }
    $PlugSizeHint      = if ($ReleaseInfo) { $ReleaseInfo.PlugMB } else { '~37 MB' }

    $PluginZipName     = "PascalForge-$Version-$LlamaTag-win-x64-cuda12.6-sm61-ggml-cuda.zip"
    $FullZipName       = "PascalForge-$Version-$LlamaTag-win-x64-cuda12.6-sm61-full.zip"
    $ReleaseBase       = "https://github.com/Cerset/PascalForge/releases/download/$Version"
    $RequiredCudaDlls  = @('cudart64_12.dll', 'cublas64_12.dll', 'cublasLt64_12.dll')

    $CudaWheels = @(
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
            $iwr = @{ Uri = $Url; OutFile = $OutFile; UseBasicParsing = $true }
            if ($Proxy) { $iwr.Proxy = $Proxy }
            $prevProgress = $ProgressPreference
            $ProgressPreference = 'SilentlyContinue'
            try {
                Invoke-WebRequest @iwr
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

    function Test-Cuda126Dll {
        param([string]$DllPath)
        if (-not (Test-Path -LiteralPath $DllPath)) { return $false }
        try {
            $vi = (Get-Item -LiteralPath $DllPath).VersionInfo
            $verText = "$($vi.ProductName) $($vi.FileDescription) $($vi.ProductVersion) $($vi.FileVersion)"
            if ($verText -match '12\.([6-9])([\.\s]|$)') { return $true }
            if ($verText -match '[\.,]120([6-9])\d') { return $true }
            return $false
        } catch {
            return $false
        }
    }

    function Find-SystemCuda126Dir {
        param([string]$ExcludeDir)
        $candidates = New-Object System.Collections.Generic.List[string]
        if ($env:CUDA_PATH) { $candidates.Add((Join-Path $env:CUDA_PATH 'bin')) }
        foreach ($v in @('v12.9', 'v12.8', 'v12.7', 'v12.6')) {
            $candidates.Add("C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\$v\bin")
        }
        foreach ($p in ($env:PATH -split ';')) {
            if ($p -and $p.Trim()) { $candidates.Add($p.Trim()) }
        }
        $normEx = $ExcludeDir.TrimEnd('\').ToLowerInvariant()
        foreach ($dir in ($candidates | Select-Object -Unique)) {
            if ($dir.TrimEnd('\').ToLowerInvariant() -eq $normEx) { continue }
            if (-not (Test-Path -LiteralPath $dir)) { continue }
            $cudart = Join-Path $dir 'cudart64_12.dll'
            if ((Test-Cuda126Dll $cudart) -and
                (Test-Path -LiteralPath (Join-Path $dir 'cublas64_12.dll')) -and
                (Test-Path -LiteralPath (Join-Path $dir 'cublasLt64_12.dll'))) {
                return $dir
            }
        }
        return $null
    }

    function Invoke-NativeCapture {
        param([string]$Exe, [string[]]$ArgList)
        $prev = $ErrorActionPreference
        $ErrorActionPreference = 'Continue'
        try {
            return (& $Exe @ArgList 2>&1 | ForEach-Object { "$_" })
        } finally {
            $ErrorActionPreference = $prev
        }
    }

    function Get-ExpectedDllHashFromZip {
        param([string]$ZipPath)
        $z = [System.IO.Compression.ZipFile]::OpenRead($ZipPath)
        try {
            $e = $z.Entries | Where-Object { $_.Name -ieq 'SHA256SUMS.txt' } | Select-Object -First 1
            if (-not $e) { return '' }
            $sr = New-Object System.IO.StreamReader($e.Open())
            try {
                while (-not $sr.EndOfStream) {
                    $line = $sr.ReadLine()
                    if ($line -match '^\s*([0-9a-fA-F]{64})\s+\*?ggml-cuda\.dll\s*$') {
                        return $Matches[1].ToLowerInvariant()
                    }
                }
            } finally {
                $sr.Dispose()
            }
            return ''
        } finally {
            $z.Dispose()
        }
    }

    Write-Host "============================================================" -ForegroundColor Cyan
    Write-Host "  PascalForge $Version ($LlamaTag, sm_61) Patcher" -ForegroundColor Cyan
    Write-Host "============================================================" -ForegroundColor Cyan

    # 1. GPU pre-check
    $nvsmi = Get-Command nvidia-smi -ErrorAction SilentlyContinue
    if ($nvsmi) {
        $gpuInfo = Invoke-NativeCapture $nvsmi.Source @('--query-gpu=name,compute_cap,driver_version', '--format=csv,noheader')
        Write-Host "[GPU] $($gpuInfo -join ' | ')" -ForegroundColor Green
        if (($gpuInfo | Out-String) -notmatch '6\.1') {
            Write-Warning "No sm_61 (Compute Capability 6.1) Pascal GPU detected. This plugin targets Pascal GP10x only."
        }
    } else {
        Write-Warning "nvidia-smi not found. Ensure an NVIDIA R580-branch (or Pascal-compatible) driver is installed."
    }

    # 2. Decide mode: in-place patch vs fresh bundle
    $TargetDir = [System.IO.Path]::GetFullPath($TargetDir)
    $hasLlama = (Test-Path -LiteralPath (Join-Path $TargetDir 'llama-server.exe')) -or
                (Test-Path -LiteralPath (Join-Path $TargetDir 'llama-cli.exe')) -or
                (Test-Path -LiteralPath (Join-Path $TargetDir 'ggml-base.dll'))

    $mode = 'patch'
    $createTargetDirOnCommit = $false
    if (-not $hasLlama) {
        $items = @(Get-ChildItem -LiteralPath $TargetDir -Force -ErrorAction SilentlyContinue)
        if ($items.Count -eq 0) {
            $mode = 'full'
            Write-Host "[MODE] Empty directory detected -> installing full llama.cpp $LlamaTag + PascalForge $Version into $TargetDir" -ForegroundColor Yellow
        } else {
            $mode = 'full'
            $TargetDir = Join-Path $TargetDir "PascalForge-$Version-$LlamaTag"
            if (Test-Path -LiteralPath $TargetDir) {
                $existingItem = Get-Item -LiteralPath $TargetDir -Force
                if (-not $existingItem.PSIsContainer) {
                    throw "Target path '$TargetDir' already exists as a file. Refusing to overwrite existing files."
                }
                $subItems = @(Get-ChildItem -LiteralPath $TargetDir -Force -ErrorAction SilentlyContinue)
                if ($subItems.Count -gt 0) {
                    throw "Target folder '$TargetDir' already exists and is not empty. Refusing to overwrite existing files. To update an existing install in place, cd into '$TargetDir' first; otherwise rename/remove it or run from another folder."
                }
            } else {
                $createTargetDirOnCommit = $true
            }
            Write-Host "[MODE] No llama.cpp found in current folder -> installing full bundle into: $TargetDir" -ForegroundColor Yellow
        }
    } else {
        Write-Host "[MODE] Existing llama.cpp detected in $TargetDir -> patching in place" -ForegroundColor Green
        $srv = Join-Path $TargetDir 'llama-server.exe'
        if (Test-Path -LiteralPath $srv) {
            $verLine = (Invoke-NativeCapture $srv @('--version') | Select-String 'version:' | Select-Object -First 1)
            if ($verLine) {
                Write-Host "[INFO] Host $verLine"
                $hostBuild = $null
                if ("$verLine" -match 'build\s+(\d+)') {
                    $hostBuild = [int]$Matches[1]
                } elseif ("$verLine" -match 'version:\s*(\d+)(?![\.\d])') {
                    $hostBuild = [int]$Matches[1]
                }
                if ($null -ne $hostBuild) {
                    if ($Version -eq 'v0.2.0' -and $hostBuild -in 13368, 13707, 13727) {
                        Write-Host "[OK] Windows build b$hostBuild was tested with $Version." -ForegroundColor Green
                    } else {
                        Write-Host "[INFO] Will check CUDA device detection on b$hostBuild after installation."
                    }
                } else {
                    Write-Warning "Could not parse host build number. Will test loading after patching and auto-rollback if ABI does not match."
                }
            }
        }
    }

    $tmpDir = Join-Path ([System.IO.Path]::GetTempPath()) ("pf-patch-" + [guid]::NewGuid().ToString('N').Substring(0, 8))
    $pkgStageDir  = Join-Path $tmpDir 'pkg-stage'
    $cudaStageDir = Join-Path $tmpDir 'cuda-stage'
    New-Item -ItemType Directory -Force -Path $tmpDir, $pkgStageDir, $cudaStageDir | Out-Null
    Add-Type -AssemblyName System.IO.Compression.FileSystem
    [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12

    $dllPath = Join-Path $TargetDir 'ggml-cuda.dll'
    $bakPath = $null
    $hadOldDll = $false
    $cudaBackups = @{}
    $installedCudaDlls = New-Object System.Collections.Generic.List[string]
    $dllModified = $false

    function Restore-TargetState {
        if ($mode -ne 'patch') { return }
        if ($dllModified) {
            if ($bakPath -and (Test-Path -LiteralPath $bakPath)) {
                Copy-Item -LiteralPath $bakPath -Destination $dllPath -Force
                Write-Warning "Auto-restored your previous ggml-cuda.dll from $(Split-Path $bakPath -Leaf)."
            } elseif (-not $hadOldDll) {
                Remove-Item -LiteralPath $dllPath -Force -ErrorAction SilentlyContinue
                Write-Warning "Removed newly installed ggml-cuda.dll."
            }
        }
        foreach ($d in $installedCudaDlls) {
            $p = Join-Path $TargetDir $d
            if (-not $cudaBackups.ContainsKey($d)) {
                Remove-Item -LiteralPath $p -Force -ErrorAction SilentlyContinue
            }
        }
        foreach ($d in $cudaBackups.Keys) {
            $bakFile = $cudaBackups[$d]
            if (Test-Path -LiteralPath $bakFile) {
                Move-Item -LiteralPath $bakFile -Destination (Join-Path $TargetDir $d) -Force
                Write-Warning "Restored previous $d from $(Split-Path $bakFile -Leaf)."
            }
        }
    }

    try {
        # 3. Stage & verify package completely in temp dir BEFORE modifying TargetDir
        if ($LocalZip) {
            $pkgPath = $LocalZip
            Write-Host "[STEP] Using local archive: $pkgPath"
        } elseif ($mode -eq 'full') {
            $pkgPath = Join-Path $tmpDir $FullZipName
            Write-Host "[STEP] Downloading $FullZipName..."
            if (-not (Download-File -Url "$ReleaseBase/$FullZipName" -OutFile $pkgPath)) {
                throw "Failed to download $ReleaseBase/$FullZipName"
            }
        } else {
            $pkgPath = Join-Path $tmpDir $PluginZipName
            Write-Host "[STEP] Downloading $PluginZipName ($PlugSizeHint)..."
            if (-not (Download-File -Url "$ReleaseBase/$PluginZipName" -OutFile $pkgPath)) {
                throw "Failed to download $ReleaseBase/$PluginZipName"
            }
        }

        if (-not $ExpectedDllSha256) {
            $ExpectedDllSha256 = Get-ExpectedDllHashFromZip -ZipPath $pkgPath
            if (-not $ExpectedDllSha256) {
                throw "Cannot verify ggml-cuda.dll SHA-256 for unknown version '$Version' (no known hash and no SHA256SUMS.txt in archive)."
            }
        }

        if ($mode -eq 'full') {
            Expand-Archive -LiteralPath $pkgPath -DestinationPath $pkgStageDir -Force
            $stagedDllPath = Join-Path $pkgStageDir 'ggml-cuda.dll'
            if (-not (Test-Path -LiteralPath $stagedDllPath)) {
                throw "ggml-cuda.dll not found inside archive"
            }
        } else {
            $stagedDllPath = Join-Path $pkgStageDir 'ggml-cuda.dll'
            $zip = [System.IO.Compression.ZipFile]::OpenRead($pkgPath)
            try {
                $entry = $zip.Entries | Where-Object { $_.Name -ieq 'ggml-cuda.dll' } | Select-Object -First 1
                if (-not $entry) { throw "ggml-cuda.dll not found inside archive" }
                [System.IO.Compression.ZipFileExtensions]::ExtractToFile($entry, $stagedDllPath, $true)
            } finally {
                $zip.Dispose()
            }
        }

        $actualDllHash = (Get-FileHash -LiteralPath $stagedDllPath -Algorithm SHA256).Hash.ToLowerInvariant()
        if ($actualDllHash -ne $ExpectedDllSha256) {
            throw "ggml-cuda.dll SHA-256 mismatch! Expected $ExpectedDllSha256, got $actualDllHash"
        }
        Write-Host "[OK] Verified staged ggml-cuda.dll (SHA-256: $($actualDllHash.Substring(0, 16))...)" -ForegroundColor Green

        # 4. Stage & verify CUDA 12.6-12.9 runtime DLLs BEFORE touching existing TargetDir files
        $localCudart = Join-Path $TargetDir 'cudart64_12.dll'
        $localHasOldCuda = (Test-Path -LiteralPath $localCudart) -and (-not (Test-Cuda126Dll $localCudart))
        $localCudaOk = (Test-Cuda126Dll $localCudart) -and
                       (Test-Path -LiteralPath (Join-Path $TargetDir 'cublas64_12.dll')) -and
                       (Test-Path -LiteralPath (Join-Path $TargetDir 'cublasLt64_12.dll'))
        $needInstallCudaDlls = $false

        if (-not $localCudaOk) {
            $sysCuda = Find-SystemCuda126Dir -ExcludeDir $TargetDir
            if ($sysCuda) {
                Write-Host "[OK] Found system CUDA 12.6-12.9 runtime in: $sysCuda" -ForegroundColor Green
                if ($localHasOldCuda) {
                    foreach ($d in $RequiredCudaDlls) {
                        Copy-Item -LiteralPath (Join-Path $sysCuda $d) -Destination (Join-Path $cudaStageDir $d) -Force
                    }
                    $needInstallCudaDlls = $true
                }
            } else {
                Write-Host "[INFO] No CUDA 12.6-12.9 runtime found. Downloading official NVIDIA PyPI CUDA 12.6 wheels (~415 MB, one-time)..." -ForegroundColor Yellow
                foreach ($w in $CudaWheels) {
                    $url = if ($CnMirror) { $w.CnUrl } else { $w.Url }
                    $whlPath = Join-Path $tmpDir $w.Name
                    Write-Host "[STEP] Downloading $($w.Name) ($($w.SizeMB))..."
                    if (-not (Download-File -Url $url -OutFile $whlPath)) {
                        throw "Failed to download $($w.Name) (existing files were not modified)"
                    }
                    $h = (Get-FileHash -LiteralPath $whlPath -Algorithm SHA256).Hash.ToLowerInvariant()
                    if ($h -ne $w.Sha256) { throw "SHA-256 mismatch for $($w.Name) (existing files were not modified)" }
                    $z = [System.IO.Compression.ZipFile]::OpenRead($whlPath)
                    try {
                        foreach ($dllName in $w.Extract) {
                            $e = $z.Entries | Where-Object { $_.Name -ieq $dllName } | Select-Object -First 1
                            [System.IO.Compression.ZipFileExtensions]::ExtractToFile($e, (Join-Path $cudaStageDir $dllName), $true)
                            Write-Host "[OK] Staged $dllName" -ForegroundColor Green
                        }
                    } finally {
                        $z.Dispose()
                    }
                }
                $needInstallCudaDlls = $true
            }
        } else {
            Write-Host "[OK] Local CUDA 12.6-12.9 runtime DLLs already present." -ForegroundColor Green
        }

        # 5. Commit staged & verified files into TargetDir (with rollback on any failure)
        try {
            if ($mode -eq 'full') {
                if ($createTargetDirOnCommit) {
                    New-Item -ItemType Directory -Force -Path $TargetDir | Out-Null
                }
                Copy-Item -Path (Join-Path $pkgStageDir '*') -Destination $TargetDir -Recurse -Force
            } else {
                if (Test-Path -LiteralPath $dllPath) {
                    $hadOldDll = $true
                    $oldHash = (Get-FileHash -LiteralPath $dllPath -Algorithm SHA256).Hash.ToLowerInvariant()
                    if ($oldHash -ne $ExpectedDllSha256) {
                        $bakPath = Join-Path $TargetDir 'ggml-cuda.dll.bak'
                        if (Test-Path -LiteralPath $bakPath) {
                            $bakPath = Join-Path $TargetDir ("ggml-cuda.dll.bak." + (Get-Date -Format 'yyyyMMddHHmmss'))
                        }
                        Copy-Item -LiteralPath $dllPath -Destination $bakPath -Force
                        Write-Host "[BACKUP] Saved previous ggml-cuda.dll -> $(Split-Path $bakPath -Leaf)"
                    }
                }
                Copy-Item -LiteralPath $stagedDllPath -Destination $dllPath -Force
                $dllModified = $true
            }
            Write-Host "[OK] Installed ggml-cuda.dll (SHA-256: $($actualDllHash.Substring(0, 16))...)" -ForegroundColor Green

            if ($localHasOldCuda) {
                Write-Warning "Detected older CUDA 12.x (< 12.6, e.g. 12.4) DLLs in $TargetDir; backing them up as *.cuda124.bak..."
                foreach ($d in $RequiredCudaDlls) {
                    $p = Join-Path $TargetDir $d
                    if (Test-Path -LiteralPath $p) {
                        $oldBak = "$p.cuda124.bak"
                        if (Test-Path -LiteralPath $oldBak) {
                            $oldBak = "$p.cuda124.bak." + (Get-Date -Format 'yyyyMMddHHmmss')
                        }
                        Move-Item -LiteralPath $p -Destination $oldBak -Force
                        $cudaBackups[$d] = $oldBak
                    }
                }
            }

            if ($needInstallCudaDlls) {
                foreach ($d in $RequiredCudaDlls) {
                    Copy-Item -LiteralPath (Join-Path $cudaStageDir $d) -Destination (Join-Path $TargetDir $d) -Force
                    $installedCudaDlls.Add($d)
                }
                Write-Host "[OK] Installed CUDA 12.6+ runtime DLLs into $TargetDir." -ForegroundColor Green
            }
        } catch {
            Restore-TargetState
            throw
        }

        # 6. Verify device detection (auto-rollback on in-place ABI mismatch)
        $serverExe = Join-Path $TargetDir 'llama-server.exe'
        if (Test-Path -LiteralPath $serverExe) {
            Write-Host "[STEP] Running llama-server.exe --list-devices..."
            $env:CUDA_DEVICE_ORDER = 'PCI_BUS_ID'
            $devOut = Invoke-NativeCapture $serverExe @('--list-devices')
            $devOut | ForEach-Object { Write-Host "  $_" }
            if (($devOut | Out-String) -match 'CUDA0:') {
                Write-Host "`n[SUCCESS] PascalForge $Version is active in $TargetDir!" -ForegroundColor Green
                Write-Host "Use llama-server.exe / llama-cli.exe as usual (Gemma 2/3/4 default: -fa on -ctk q8_0 -ctv q8_0; optional VRAM-saving: -ctv q4_0)." -ForegroundColor Cyan
            } else {
                Write-Warning "CUDA0 was NOT detected after patching (likely ggml-base.dll ABI mismatch with your llama.cpp version, or driver issue)."
                if ($mode -eq 'patch') {
                    Restore-TargetState
                    Write-Host "Tip: Try the matching $LlamaTag host or download $FullZipName from Releases." -ForegroundColor Yellow
                }
                exit 1
            }
        }
    } finally {
        Remove-Item -LiteralPath $tmpDir -Recurse -Force -ErrorAction SilentlyContinue
    }
}

# Auto-run when invoked via `irm ... | iex` or directly executed (not dot-sourced for testing)
if ($MyInvocation.InvocationName -ne '.') {
    Invoke-PascalForgePatch
}
