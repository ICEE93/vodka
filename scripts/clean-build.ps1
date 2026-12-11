<#
.SYNOPSIS
Removes VODKA's build intermediates to free disk space.

.DESCRIPTION
Deletes the debug and Tracy build trees (several GB after a few cargo test /
check runs) and other transient output under `target`. Release builds in
`dist` and any copies in `dist\local` are left alone.

.PARAMETER All
Also removes the release build tree. Rebuilding it takes a few minutes.

.PARAMETER TargetDir
Cargo output directory. Defaults to the checkout's `target`.

.EXAMPLE
.\scripts\clean-build.ps1

.EXAMPLE
.\scripts\clean-build.ps1 -All
#>
[CmdletBinding()]
param(
    [switch]$All,
    [string]$TargetDir = ''
)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
if (-not $TargetDir) {
    $TargetDir = Join-Path $root 'target'
}
if (-not (Test-Path -LiteralPath $TargetDir)) {
    Write-Host "Nothing to clean: $TargetDir does not exist."
    return
}

$before = (Get-PSDrive -Name ([IO.Path]::GetPathRoot($TargetDir).TrimEnd('\').TrimEnd(':'))).Free
$names = @('debug', 'tracy', 'tmp', 'shader-replace')
if ($All) {
    $names += 'release'
}
foreach ($name in $names) {
    $path = Join-Path $TargetDir $name
    if (Test-Path -LiteralPath $path) {
        Write-Host "Removing $path"
        Remove-Item -LiteralPath $path -Recurse -Force -ErrorAction SilentlyContinue
    }
}
$after = (Get-PSDrive -Name ([IO.Path]::GetPathRoot($TargetDir).TrimEnd('\').TrimEnd(':'))).Free
Write-Host ("Freed {0:N1} GB; the drive has {1:N1} GB free." -f (($after - $before) / 1GB), ($after / 1GB))
Write-Host 'Release outputs in dist and dist\local were not touched.'
