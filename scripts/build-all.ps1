<#
.SYNOPSIS
Builds both VODKA editions: the release `vodka.exe` and the Tracy `vodka-tracy.exe`.

.DESCRIPTION
Runs the release build (fat LTO, one codegen unit, x86-64-v3) and then the
Tracy build, and copies both executables to `dist\local`:

  dist\local\vodka.exe
  dist\local\vodka-tracy.exe

The Tracy build's intermediate profile tree is removed by build-tracy.ps1;
the release tree is kept for `build-release.ps1 -SkipBuild` repackaging.

.PARAMETER Portable
Build without `-C target-cpu=x86-64-v3` for both editions.

.PARAMETER NoLto
Use the profiles' thin LTO instead of fat LTO (faster, slightly different
inlining than the published release).

.PARAMETER SkipRelease
Only build the Tracy edition.

.PARAMETER SkipTracy
Only build the release edition.

.EXAMPLE
.\scripts\build-all.ps1
#>
[CmdletBinding()]
param(
    [switch]$Portable,
    [switch]$NoLto,
    [switch]$SkipRelease,
    [switch]$SkipTracy
)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
Push-Location $root
$previous = @{
    RUSTFLAGS = $env:RUSTFLAGS
    CARGO_ENCODED_RUSTFLAGS = $env:CARGO_ENCODED_RUSTFLAGS
    CARGO_PROFILE_RELEASE_LTO = $env:CARGO_PROFILE_RELEASE_LTO
    CARGO_PROFILE_RELEASE_CODEGEN_UNITS = $env:CARGO_PROFILE_RELEASE_CODEGEN_UNITS
}
try {
    $local = Join-Path $root 'dist\local'
    New-Item -ItemType Directory -Force -Path $local | Out-Null

    if (-not $SkipRelease) {
        if ($Portable) { $env:RUSTFLAGS = $null } else { $env:RUSTFLAGS = '-C target-cpu=x86-64-v3' }
        $env:CARGO_ENCODED_RUSTFLAGS = $null
        if ($NoLto) {
            $env:CARGO_PROFILE_RELEASE_LTO = $null
            $env:CARGO_PROFILE_RELEASE_CODEGEN_UNITS = $null
        } else {
            $env:CARGO_PROFILE_RELEASE_LTO = 'fat'
            $env:CARGO_PROFILE_RELEASE_CODEGEN_UNITS = '1'
        }
        Write-Host 'Building release vodka.exe...'
        cargo build --release --locked -p larp
        if ($LASTEXITCODE -ne 0) { throw "release build failed with exit code $LASTEXITCODE" }
        Copy-Item (Join-Path $root 'target\release\vodka.exe') (Join-Path $local 'vodka.exe') -Force
        Write-Host "Release: $(Join-Path $local 'vodka.exe')"
    }

    if (-not $SkipTracy) {
        $args = @()
        if ($Portable) { $args += '-Portable' }
        if ($NoLto) { $args += '-NoLto' }
        & (Join-Path $PSScriptRoot 'build-tracy.ps1') @args
        if ($LASTEXITCODE -ne 0) { throw "Tracy build failed with exit code $LASTEXITCODE" }
        $edition = Join-Path $root 'target\tracy-edition\vodka-tracy.exe'
        if (-not (Test-Path $edition)) { throw "Tracy edition missing: $edition" }
        Copy-Item $edition (Join-Path $local 'vodka-tracy.exe') -Force
        Write-Host "Tracy:   $(Join-Path $local 'vodka-tracy.exe')"
    }

    Write-Host ''
    Get-ChildItem $local -File | Where-Object { $_.Extension -eq '.exe' } | ForEach-Object {
        $hash = (Get-FileHash -Algorithm SHA256 $_.FullName).Hash
        Write-Host ("{0}`t{1:N1} MB`t{2}" -f $_.Name, ($_.Length / 1MB), $hash)
    }
} finally {
    $env:RUSTFLAGS = $previous.RUSTFLAGS
    $env:CARGO_ENCODED_RUSTFLAGS = $previous.CARGO_ENCODED_RUSTFLAGS
    $env:CARGO_PROFILE_RELEASE_LTO = $previous.CARGO_PROFILE_RELEASE_LTO
    $env:CARGO_PROFILE_RELEASE_CODEGEN_UNITS = $previous.CARGO_PROFILE_RELEASE_CODEGEN_UNITS
    Pop-Location
}
