param([Parameter(Mandatory)][string]$Directory)
$ErrorActionPreference = 'Stop'
$name = 'Inkling-2-Mini-IQ2_XXS.gguf'
$expected = 'bd4eb9ded7cabdafe9d94051fb75df947a75086f0575e09f69e61971e9029432'
$root = [IO.Path]::GetFullPath($Directory)
$drive = [IO.DriveInfo]::new([IO.Path]::GetPathRoot($root))
$file = Join-Path $root $name
if (!(Test-Path -LiteralPath $file)) {
    if (!$drive.IsReady -or $drive.AvailableFreeSpace -lt 11GB) { throw 'Choose a mounted volume with 11 GiB free.' }
    New-Item -ItemType Directory -Path $root -Force | Out-Null
    $partial = "$file.partial"
    & curl.exe --fail --location --retry 3 --continue-at - --output $partial "https://huggingface.co/bartowski/Inkling-2-Mini-GGUF/resolve/main/$name"
    if ($LASTEXITCODE) { throw 'Download interrupted. Run again to resume.' }
    if ((Get-FileHash -LiteralPath $partial -Algorithm SHA256).Hash -ne $expected) { throw "Wrong SHA256. Inspect $partial before trying again." }
    Move-Item -LiteralPath $partial -Destination $file
} elseif ((Get-FileHash -LiteralPath $file -Algorithm SHA256).Hash -ne $expected) {
    throw 'Existing model has a different SHA256. Preserving it.'
}
Write-Output $file
