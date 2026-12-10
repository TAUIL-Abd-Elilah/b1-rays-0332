# B1 build: vc_reader + vc_object_store + vc_spiral from villa main 20d3626e9 (C:\WindInf\b1\villa_main),
# compiled with clang-cl (villa PR #2533 makes vc_reader build on Windows that way), into the venv
# C:\WindInf\b1\venv (on top of the vcr env: torch 2.13.0+cu126).
# Log: C:\WindInf\b1\build.log. Writes C:\WindInf\b1\build.done = 0 (ok) or 1 (failed) at the end.
$ErrorActionPreference = 'Continue'
$Log = 'C:\WindInf\b1\build.log'
$Done = 'C:\WindInf\b1\build.done'
$Villa = 'C:\WindInf\b1\villa_main'
Remove-Item $Done -ErrorAction SilentlyContinue
function Write-Log($msg) { Add-Content -Path $Log -Value ("{0} {1}" -f (Get-Date -Format 'HH:mm:ss'), $msg) -Encoding utf8 }
function Stop-Build($msg) { Write-Log "FAILED: $msg"; Set-Content -Path $Done -Value 1 -Encoding ascii; exit 1 }
Set-Content -Path $Log -Value ("{0} build start ({1})" -f (Get-Date -Format 'yyyy-MM-dd HH:mm:ss'), $Villa) -Encoding utf8

# 1. Visual Studio environment (vcvars64: MSVC headers, libs, link.exe, SDK) imported into this process
$vcvars = 'C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat'
$envDump = & cmd.exe /c "`"$vcvars`" >nul 2>&1 && set"
foreach ($line in $envDump) { if ($line -match '^([^=]+)=(.*)$') { [Environment]::SetEnvironmentVariable($Matches[1], $Matches[2], 'Process') } }
if (-not (Get-Command link.exe -ErrorAction SilentlyContinue)) { Stop-Build 'link.exe not found after vcvars64' }

# 2. Compiler and dependency locations
$VCR = 'C:\Users\PC\miniconda3\envs\vcr'
$DEPS = 'C:\WindInf\b1\deps'
$ClangCl = Join-Path $VCR 'Library\bin\clang-cl.exe'
if (-not (Test-Path $ClangCl)) { Stop-Build "clang-cl missing: $ClangCl" }
$env:CC = $ClangCl
$env:CXX = $ClangCl
$env:CMAKE_PREFIX_PATH = (Join-Path $VCR 'Library') + ';' + (Join-Path $DEPS 'Library')
$env:PKG_CONFIG_PATH = (Join-Path $VCR 'Library\lib\pkgconfig') + ';' + (Join-Path $DEPS 'Library\lib\pkgconfig')
$env:PATH = (Join-Path $VCR 'Library\bin') + ';' + (Join-Path $DEPS 'Library\bin') + ';' + $env:PATH
$env:CMAKE_GENERATOR = 'Ninja'
$env:CMAKE_MAKE_PROGRAM = Join-Path $VCR 'Library\bin\ninja.exe'
$env:CMAKE_BUILD_PARALLEL_LEVEL = '6'
$env:CUDA_VISIBLE_DEVICES = '-1'
Write-Log "CC/CXX $ClangCl"

# 3. venv and DLL search path for the built modules
$PY = 'C:\WindInf\b1\venv\Scripts\python.exe'
if (-not (Test-Path $PY)) { Stop-Build 'venv missing (create it with the vcr python: -m venv --system-site-packages)' }
$vcrBin = Join-Path $VCR 'Library\bin'
$depsBin = Join-Path $DEPS 'Library\bin'
# vc_object_store's _native needs vc_reader_sftp.dll from the vc_reader package folder (found only when vc_reader is
# imported first; fit_spiral.py imports vc_object_store first), so that folder is on the DLL path too.
$readerDir = 'C:\WindInf\b1\venv\Lib\site-packages\vc_reader'
$pth = "import os; [os.add_dll_directory(p) for p in (r'$vcrBin', r'$depsBin', r'$readerDir') if os.path.isdir(p)]"
Set-Content -Path 'C:\WindInf\b1\venv\Lib\site-packages\b1_dlls.pth' -Value $pth -Encoding ascii

# 4. Clean build folders (a stale CMake cache keeps an old compiler choice)
if ($env:B1_CLEAN -eq '1') {
    foreach ($sub in @('vc_reader', 'vc_object_store', 'spiral-fitting')) {
        $b = Join-Path $Villa (Join-Path $sub 'build')
        if (Test-Path $b) { Remove-Item -Recurse -Force $b }
    }
}

# Lines are appended one at a time (open, write, close) so the log stays readable while pip runs.
function Invoke-Step($name, [string[]]$pipArgs, [string]$importName = '') {
    if ($importName -and $env:B1_FORCE -ne '1') {
        & $PY -c "import $importName" 2>$null
        if ($LASTEXITCODE -eq 0) { Write-Log "step $name skipped ($importName already imports; B1_FORCE=1 rebuilds)"; return }
    }
    Write-Log "step $name"
    & $PY -m pip @pipArgs 2>&1 | ForEach-Object { [System.IO.File]::AppendAllText($Log, "$_`r`n") }
    if ($LASTEXITCODE -ne 0) { Stop-Build "$name (pip exit $LASTEXITCODE)" }
    Write-Log "step $name ok"
}
Invoke-Step 'scikit-build-core' @('install', '-q', 'scikit-build-core>=0.10') 'scikit_build_core'
Invoke-Step 'vc_reader' @('install', '-v', '--no-deps', '--no-build-isolation', (Join-Path $Villa 'vc_reader'),
    '-C', 'cmake.define.VC_READER_ENABLE_CUDA=OFF') 'vc_reader'
Invoke-Step 'vc_object_store' @('install', '-v', '--no-deps', '--no-build-isolation', (Join-Path $Villa 'vc_object_store'),
    '-C', 'cmake.define.VC_OBJECT_STORE_BUILD_SERVER=OFF', '-C', 'cmake.define.VC_OBJECT_STORE_BUILD_TOOLS=OFF',
    '-C', 'cmake.define.VC_OBJECT_STORE_BUILD_TESTS=OFF', '-C', 'cmake.define.VC_READER_ENABLE_CUDA=OFF',
    '-C', 'build-dir=build/{wheel_tag}') 'vc_object_store'
Invoke-Step 'vc_spiral' @('install', '-v', '--no-deps', '--no-build-isolation', (Join-Path $Villa 'spiral-fitting'),
    '-C', 'build-dir=build/{wheel_tag}')

Write-Log 'smoke test'
& $PY -c "import vc_reader, vc_object_store, torch; from vc_spiral import spiral_sampling, track_store; print('imports ok', torch.__version__, vc_object_store.__file__)" 2>&1 | ForEach-Object { [System.IO.File]::AppendAllText($Log, "$_`r`n") }
if ($LASTEXITCODE -ne 0) { Stop-Build 'smoke import' }
Set-Content -Path $Done -Value 0 -Encoding ascii
Write-Log 'build OK'
