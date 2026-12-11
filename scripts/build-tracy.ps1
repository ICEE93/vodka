<#
.SYNOPSIS
Builds the Tracy profiling edition of VODKA (`vodka-tracy.exe`).

.DESCRIPTION
Builds `larp` with the `tracy` feature and the `tracy` profile (release code,
fat LTO, one codegen unit, line tables), then copies the binary to
`target\tracy-edition\vodka-tracy.exe` beside a short README.

Put `vodka-tracy.exe` in an extracted VODKA folder beside `vodka.exe`, so its
D3D12, DLSS/Streamline, FSR, XeSS and SDL3 DLLs resolve. It listens on
127.0.0.1:8086 (TRACY_PORT to change it) and gathers nothing until a Tracy
0.14.1 profiler connects.

.PARAMETER OutDir
Where to copy the edition. Default: `target\tracy-edition`.

.PARAMETER Portable
Build without `-C target-cpu=x86-64-v3` (slower, runs on pre-AVX2 CPUs).

.PARAMETER NoLto
Keep the profile's thin LTO instead of fat LTO (faster build, slightly
different inlining than the release).

.EXAMPLE
.\scripts\build-tracy.ps1

.EXAMPLE
.\scripts\build-tracy.ps1 -OutDir C:\VODKA\tracy -NoLto
#>
[CmdletBinding()]
param(
    [string]$OutDir = '',
    [switch]$Portable,
    [switch]$NoLto
)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
Push-Location $root
$previous = @{
    RUSTFLAGS = $env:RUSTFLAGS
    CARGO_ENCODED_RUSTFLAGS = $env:CARGO_ENCODED_RUSTFLAGS
    CARGO_PROFILE_TRACY_LTO = $env:CARGO_PROFILE_TRACY_LTO
    CARGO_PROFILE_TRACY_CODEGEN_UNITS = $env:CARGO_PROFILE_TRACY_CODEGEN_UNITS
}
try {
    if ($Portable) {
        $env:RUSTFLAGS = $null
    } else {
        $env:RUSTFLAGS = '-C target-cpu=x86-64-v3'
    }
    $env:CARGO_ENCODED_RUSTFLAGS = $null
    if ($NoLto) {
        $env:CARGO_PROFILE_TRACY_LTO = $null
        $env:CARGO_PROFILE_TRACY_CODEGEN_UNITS = $null
    } else {
        $env:CARGO_PROFILE_TRACY_LTO = 'fat'
        $env:CARGO_PROFILE_TRACY_CODEGEN_UNITS = '1'
    }

    Write-Host 'Building vodka.exe with the tracy feature (profile: tracy)...'
    cargo build --profile tracy --features tracy --locked -p larp
    if ($LASTEXITCODE -ne 0) {
        throw "cargo build failed with exit code $LASTEXITCODE"
    }

    $built = Join-Path $root 'target\tracy\vodka.exe'
    if (-not (Test-Path $built)) {
        throw "the build finished but $built is missing"
    }
    if ([string]::IsNullOrWhiteSpace($OutDir)) {
        $OutDir = Join-Path $root 'target\tracy-edition'
    }
    New-Item -ItemType Directory -Force -Path $OutDir | Out-Null
    $dest = Join-Path $OutDir 'vodka-tracy.exe'
    Copy-Item $built $dest -Force

    $readme = @'
VODKA - Tracy profiling edition
================================

This is a profiling build, not a release: it carries the Tracy client and
its zones, frame marks and plots. It is otherwise the same code as the
release, with fat LTO and one codegen unit.

How to profile
--------------
1. Put vodka-tracy.exe beside vodka.exe in an extracted VODKA folder, so the
   D3D12 Agility, DLSS/Streamline, FSR, XeSS and SDL3 DLLs resolve.
2. Open the Tracy 0.14.1 profiler (the client protocol is pinned to that
   version). tracy-capture -a 127.0.0.1 works too.
3. Start vodka-tracy.exe with the same arguments as vodka.exe.

Useful switches
---------------
LARP_TRACY_WAIT=10   Wait up to 10 s at startup for the profiler to connect.
LARP_TRACY_FINE=1    Record the hottest zones too (per draw, per list call).
                     Useful to find a spike, too heavy to measure fps with.
TRACY_PORT=8086      The port the client listens on (127.0.0.1 only).

What is recorded
----------------
- A frame mark at each present, plus "title frame (origin event)".
- Plots: frame ms, draws, dispatches, dropped draws, submissions and their
  preparing/waiting time, copies, refreshes, list calls, pipelines being made.
- Zones for shader translation and pipeline creation, command-list recording,
  mips and texture events, dstorage, the overlay, and the frame's main phases.
- Thread names for the main, recording, compile, mips and dstorage threads.

Measure with the normal release build; use this one to find where the time
goes, then A/B the fix in the release.
'@
    Set-Content -Path (Join-Path $OutDir 'README.txt') -Value $readme -Encoding ASCII

    $hash = (Get-FileHash -Algorithm SHA256 $dest).Hash
    Write-Host ''
    Write-Host "Tracy edition: $dest"
    Write-Host "SHA256:        $hash"
    Get-Item $dest | Select-Object FullName, Length, LastWriteTime

    # The profile tree is an intermediate; the edition is the copy. The
    # debug tree belongs to other builds and is the largest.
    foreach ($name in @('debug', 'tracy')) {
        $path = Join-Path $root "target\$name"
        if (Test-Path -LiteralPath $path) {
            Remove-Item -LiteralPath $path -Recurse -Force -ErrorAction SilentlyContinue
        }
    }
} finally {
    $env:RUSTFLAGS = $previous.RUSTFLAGS
    $env:CARGO_ENCODED_RUSTFLAGS = $previous.CARGO_ENCODED_RUSTFLAGS
    $env:CARGO_PROFILE_TRACY_LTO = $previous.CARGO_PROFILE_TRACY_LTO
    $env:CARGO_PROFILE_TRACY_CODEGEN_UNITS = $previous.CARGO_PROFILE_TRACY_CODEGEN_UNITS
    Pop-Location
}
