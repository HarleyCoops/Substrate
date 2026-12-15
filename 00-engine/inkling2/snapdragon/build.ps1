param([string]$OutputDir = "$PSScriptRoot\build", [int]$Jobs = 2)
$ErrorActionPreference = 'Stop'
function Invoke-BuildCommand {
    param([string]$Program)
    & $Program @args
    if ($LASTEXITCODE -ne 0) { throw "$Program failed ($LASTEXITCODE)" }
}
$rev = '0f8f3d7b93ffb4db5b0ab5b159fe94b13d6593c9'
$dir = [IO.Path]::GetFullPath($OutputDir)
$work = Join-Path $dir 'llama.cpp'
if (Test-Path $work) { throw "Choose a fresh -OutputDir. Preserving $work" }
$vswhere = Join-Path ([Environment]::GetFolderPath('ProgramFilesX86')) 'Microsoft Visual Studio\Installer\vswhere.exe'
$vs = & $vswhere -latest -products '*' -requires Microsoft.VisualStudio.Component.VC.Tools.ARM64 -property installationPath
if (!$vs) { throw 'Install MSVC ARM64 tools and Windows SDK' }
$cmake = Join-Path $vs 'Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin\cmake.exe'
if (!(Test-Path $cmake)) { $cmake = (Get-Command cmake.exe).Source }
$clang = (Get-Command clang.exe).Source
New-Item -ItemType Directory -Force -Path $dir | Out-Null
Invoke-BuildCommand git init -q $work
Invoke-BuildCommand git -C $work fetch --depth=1 https://github.com/ggml-org/llama.cpp.git $rev
Invoke-BuildCommand git -C $work checkout --detach FETCH_HEAD
if ((git -C $work rev-parse HEAD) -ne $rev) { throw 'Unexpected revision' }
Invoke-BuildCommand $clang --target=aarch64-pc-windows-msvc -c "$PSScriptRoot\mini_arm64.S" -o "$work\src\mini.obj"
Invoke-BuildCommand python "$PSScriptRoot\install.py" $work
$archFlags = @('-T','ClangCL','-DGGML_NATIVE=OFF','-DGGML_CPU_ARM_ARCH=armv8.2-a+dotprod')
if ([Runtime.InteropServices.RuntimeInformation]::OSArchitecture.ToString() -eq 'Arm64') {
    $archFlags = @('-DGGML_NATIVE=ON')
}
Invoke-BuildCommand $cmake -S $work -B "$dir\bin" -G 'Visual Studio 17 2022' -A ARM64 @archFlags -DBUILD_SHARED_LIBS=OFF -DGGML_OPENMP=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_OPENSSL=OFF
Invoke-BuildCommand $cmake --build "$dir\bin" --config Release --target llama-server --parallel $Jobs
Copy-Item "$dir\bin\bin\Release\llama-server.exe" "$dir\inkling-arm64.exe"
Copy-Item "$PSScriptRoot\serve.ps1" $dir
