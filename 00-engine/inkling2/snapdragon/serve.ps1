param([Parameter(Mandatory)][string]$Model,[int]$Port=8080,[switch]$CpuOnly)
$ErrorActionPreference='Stop'
$file=Get-Item -LiteralPath $Model
if ($file.Extension -ne '.gguf') { throw 'Expected a local Inkling 2 Mini GGUF file' }
$oldDemand=$env:MINI_DEMAND_PAGE
$oldStock=$env:MINI_STOCK_SITU
try {
    $env:MINI_DEMAND_PAGE='1'
    if ($CpuOnly) { $env:MINI_STOCK_SITU='1' } else { $env:MINI_STOCK_SITU=$null }
    & "$PSScriptRoot\inkling-arm64.exe" -m $file.FullName --host 127.0.0.1 --port $Port --load-mode mmap --no-repack --no-warmup --fit off -ngl 0 -np 1 -c 2048 -b 64 -ub 32 --no-mmproj --no-webui
    if ($LASTEXITCODE) { throw "Server exited with $LASTEXITCODE" }
} finally {
    $env:MINI_DEMAND_PAGE=$oldDemand
    $env:MINI_STOCK_SITU=$oldStock
}
