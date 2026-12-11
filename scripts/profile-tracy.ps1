<#
.SYNOPSIS
Records a Tracy trace of a VODKA run with one command.

.DESCRIPTION
Starts the Tracy capture server, launches `vodka-tracy.exe` with the same
game, console, budgets and environment the VODKA launcher uses (read from
`%APPDATA%\app.skuza.vodka\launcher-config.json` and the launcher's
`settings.ini`), records for `-Seconds`, and saves the trace under
`<root>\traces`.

Put this script beside `vodka-tracy.exe` (the VODKA folder), with
`tracy\tracy-capture.exe` and `tracy\tracy-profiler.exe` beside it. The
edition and tools are already in `C:\Users\EFi\Documents\vodka`.

.PARAMETER Seconds
How long to record after the client connects. Default 60.

.PARAMETER WaitSeconds
How long the client waits at startup for the capture to connect
(`LARP_TRACY_WAIT`). Default 15.

.PARAMETER Fine
Also record the hottest per-draw/per-list-call zones (`LARP_TRACY_FINE=1`).
Use it to find a spike; it adds overhead.

.PARAMETER PipelineWaitMs
Set `LARP_PIPELINE_WAIT_MS` for this run (0-5000; the default is 500).

.PARAMETER FrameSpinUs
Set `LARP_FRAME_SPIN_US` for this run (0-5000; the default is 1500).

.PARAMETER KeepDrawn
Set `LARP_KEEP_DRAWN_PIPELINES` for this run (0 to disable, or a number up
to 16384). The default is 2048 with 16 GB of RAM or less, 4096 above.

.PARAMETER Open
Open the saved trace in the Tracy profiler when the capture ends.

.PARAMETER StopGameAfter
Stop the game when the capture ends. Without it the game keeps running.

.PARAMETER StartDelay
Seconds to wait after launching the game before starting the capture, so the
trace begins after the world is up. The game's Tracy client listens on 8086,
so the capture connects late. Default 0 (capture from startup).

.PARAMETER Reflex
Set `LARP_REFLEX`: `off`, `on` or `boost`.

.PARAMETER FrameGeneration
Set `LARP_FRAME_GENERATION`: `off`, `2x`, `3x` or `4x`.

.PARAMETER SubrenderWorkers
Set `LARP_SUBRENDER_WORKERS` (5 to 8).

.PARAMETER MakeHere
Set `LARP_MAKE_HERE`: `0` stops recording threads from creating pipelines
themselves; they wait their budget and the draw falls back or is dropped.

.PARAMETER DryRun
Print the environment and command line without starting anything.

.EXAMPLE
.\profile-tracy.ps1 -Seconds 60 -Fine

.EXAMPLE
.\profile-tracy.ps1 -Seconds 45 -PipelineWaitMs 75 -FrameSpinUs 500 -Open
#>
[CmdletBinding()]
param(
    [string]$Root = '',
    [string]$Config = (Join-Path $env:APPDATA 'app.skuza.vodka\launcher-config.json'),
    [int]$Seconds = 60,
    [int]$WaitSeconds = 15,
    [int]$StartDelay = 0,
    [string]$Reflex = '',
    [string]$FrameGeneration = '',
    [int]$SubrenderWorkers = 0,
    [int]$MakeHere = -1,
    [switch]$Fine,
    [int]$PipelineWaitMs = -1,
    [int]$FrameSpinUs = -1,
    [int]$KeepDrawn = -1,
    [switch]$Open,
    [switch]$StopGameAfter,
    [switch]$DryRun
)

$ErrorActionPreference = 'Stop'
if (-not $Root) { $Root = $PSScriptRoot }
if (-not $Root) { $Root = (Get-Location).Path }

function Quote-Arg([string]$value) {
    if ($value -match '[\s"]') { return '"' + ($value -replace '"', '\"') + '"' }
    return $value
}

function New-StartInfo([string]$file, [string]$arguments) {
    $psi = New-Object System.Diagnostics.ProcessStartInfo
    $psi.FileName = $file
    $psi.Arguments = $arguments
    $psi.WorkingDirectory = $Root
    $psi.UseShellExecute = $false
    $psi.CreateNoWindow = $true
    # The launcher starts each run with a clean LARP_* environment.
    foreach ($key in @($psi.EnvironmentVariables.Keys)) {
        if ($key -like 'LARP_*' -or $key -like 'DARNER_*') {
            $psi.EnvironmentVariables.Remove($key)
        }
    }
    return $psi
}

$exe = Join-Path $Root 'vodka-tracy.exe'
$captureExe = Join-Path $Root 'tracy\tracy-capture.exe'
$profilerExe = Join-Path $Root 'tracy\tracy-profiler.exe'
foreach ($path in @($exe, $captureExe, $Config)) {
    if (-not (Test-Path -LiteralPath $path)) { throw "Missing: $path" }
}

$cfg = Get-Content -LiteralPath $Config -Raw | ConvertFrom-Json
$gameDir = $cfg.paths.gameDir
$cacheDir = $cfg.paths.cacheDir
$dataDir = $cfg.paths.dataDir
$bindings = $cfg.paths.bindings
$launch = $cfg.launch

$gameExe = Join-Path $gameDir 'game_scarlett_master.exe'
if (-not (Test-Path -LiteralPath $gameExe)) {
    $gameExe = Get-ChildItem -LiteralPath $gameDir -Filter 'game_*master*.exe' -File |
        Select-Object -First 1 -ExpandProperty FullName
}
if (-not $gameExe -or -not (Test-Path -LiteralPath $gameExe)) {
    throw "No title executable found under $gameDir"
}

# The launcher's settings.ini (picture options such as frame generation).
$settings = @{}
$settingsPath = Join-Path $dataDir '7952987A\settings.ini'
if (Test-Path -LiteralPath $settingsPath) {
    foreach ($line in Get-Content -LiteralPath $settingsPath) {
        if ($line -match '^\s*([^;#][^=]*?)\s*=\s*(.*)$') {
            $settings[$matches[1].Trim()] = $matches[2].Trim()
        }
    }
}

$envs = [ordered]@{}
$envs['LARP_LOG'] = 'info'
$envs['NO_COLOR'] = '1'
$envs['LARP_GAME_DIR'] = $gameDir
$envs['LARP_CACHE_DIR'] = $cacheDir
$envs['LARP_DATA_DIR'] = $dataDir
$envs['LARP_SHADER_REPLACE'] = Join-Path $Root 'shader-replace'
$envs['LARP_DLSS_PATH'] = Join-Path $Root 'dlss'
$envs['LARP_FSR_PATH'] = Join-Path $Root 'fsr'
$envs['LARP_XESS_PATH'] = Join-Path $Root 'xess'
$envs['LARP_STREAMLINE_DIR'] = Join-Path $Root 'streamline'
if ($bindings -and (Test-Path -LiteralPath $bindings)) {
    $envs['LARP_MNK_BINDINGS'] = $bindings
}
$envs['LARP_RT'] = 'hardware'
$envs['LARP_SUBRENDER_WORKERS'] = [string]$launch.subrenderWorkers
$envs['LARP_LAZY_PIPELINES'] = if ($launch.lazyPipelines) { '1' } else { '0' }
$envs['LARP_PERF_OVERLAY'] = if ($launch.perfOverlay) { '1' } else { '0' }
$envs['LARP_ULTRAWIDE'] = if ($launch.ultrawide) { '1' } else { '0' }
if (-not $launch.asyncCompute) { $envs['LARP_ASYNC_COMPUTE'] = '0' }
if ($launch.vsync) { $envs['LARP_VSYNC'] = '1' }
if (-not $launch.allowTearing) { $envs['LARP_NO_TEARING'] = '1' }
if ($launch.weatherFix) { $envs['LARP_WEATHER_FIX'] = '1' }
if (-not $launch.dsTriggers) { $envs['LARP_DS_TRIGGERS'] = '0' }
if (-not $launch.dsHaptics) { $envs['LARP_DS_HAPTICS'] = '0' }
if ($launch.dsTriggerStrength -in @('strong', 'medium', 'weak', 'off')) {
    $envs['LARP_DS_TRIGGER_STRENGTH'] = $launch.dsTriggerStrength
}
if ($launch.dsLightbar -and $launch.dsLightbar -ne 'dynamic') {
    $envs['LARP_DS_LIGHTBAR'] = $launch.dsLightbar
}
if ($launch.dlssPreset -and $launch.dlssPreset -ne 'default') {
    $envs['LARP_DLSS_PRESET'] = $launch.dlssPreset
}
if ($launch.dlssInt8 -and $launch.dlssInt8 -ne 'off') {
    $envs['LARP_DLSS_INT8'] = $launch.dlssInt8
    $envs['LARP_DLSS_INT8_DIR'] = Join-Path $Root 'dlss-int8'
}
if ($launch.resolution -and $launch.resolution -ne 'default') {
    $envs['LARP_RESOLUTION'] = $launch.resolution
}
if ($null -ne $launch.mipBias) { $envs['LARP_MIP_BIAS'] = [string]$launch.mipBias }
if ($null -ne $launch.keptMipsMb) { $envs['LARP_KEPT_MIPS_MB'] = [string]$launch.keptMipsMb }
if ($null -ne $launch.dstorageCacheGb) { $envs['LARP_DSTORAGE_CACHE_GB'] = [string]$launch.dstorageCacheGb }
$owned = @()
if ($launch.ultimateEdition) { $owned += '9PN4LLBR8RCH' }
if ($launch.viceCityPack) { $owned += '9PLVSSH8849X' }
if ($owned.Count -gt 0) { $envs['LARP_OWNED'] = ($owned -join ',') }
$mfg = Join-Path $Root 'mfg\MFGUnlocker.dll'
if ((Test-Path -LiteralPath $mfg) -and $launch.useMfgUnlocker -and
    $settings['frame_generator'] -ne 'xess') {
    $envs['LARP_MFG_UNLOCKER'] = $mfg
}
if ($settings['frame_generator'] -eq 'xess') {
    switch ($settings['frame_generation']) {
        '2x' { $envs['LARP_XESS_FG'] = '2' }
        '3x' { $envs['LARP_XESS_FG'] = '3' }
        '4x' { $envs['LARP_XESS_FG'] = '4' }
    }
}
$envs['LARP_TRACY_WAIT'] = if ($StartDelay -gt 0) { '0' } else { [string]$WaitSeconds }
if ($Reflex) { $envs['LARP_REFLEX'] = $Reflex }
if ($FrameGeneration) { $envs['LARP_FRAME_GENERATION'] = $FrameGeneration }
if ($SubrenderWorkers -gt 0) { $envs['LARP_SUBRENDER_WORKERS'] = [string]$SubrenderWorkers }
if ($MakeHere -ge 0) { $envs['LARP_MAKE_HERE'] = [string]$MakeHere }
if ($Fine) { $envs['LARP_TRACY_FINE'] = '1' }
if ($PipelineWaitMs -ge 0) { $envs['LARP_PIPELINE_WAIT_MS'] = [string]$PipelineWaitMs }
if ($FrameSpinUs -ge 0) { $envs['LARP_FRAME_SPIN_US'] = [string]$FrameSpinUs }
if ($KeepDrawn -ge 0) { $envs['LARP_KEEP_DRAWN_PIPELINES'] = [string]$KeepDrawn }

$gameArgs = @('run', (Quote-Arg $gameExe), '--execute', '--console', $launch.console)
if ($null -ne $launch.streamBudget) { $gameArgs += @('--stream-budget', [string]$launch.streamBudget) }
if ($null -ne $launch.cardBudget) { $gameArgs += @('--card-budget', [string]$launch.cardBudget) }
$gameArgs += '--'
if ($launch.skipIntro) { $gameArgs += '-skipToIIS' }
$gameArgs = $gameArgs -join ' '

$traces = Join-Path $Root 'traces'
New-Item -ItemType Directory -Force -Path $traces | Out-Null
$trace = Join-Path $traces ("vodka-" + (Get-Date -Format 'yyyyMMdd-HHmmss') + ".tracy")
$captureArgs = @('-o', (Quote-Arg $trace), '-s', [string]$Seconds, '-f') -join ' '

if ($DryRun) {
    Write-Host "Capture: $captureExe $captureArgs"
    Write-Host "Game:    $exe $gameArgs"
    Write-Host "Trace:   $trace"
    Write-Host 'Environment:'
    foreach ($key in $envs.Keys) { Write-Host ("  {0}={1}" -f $key, $envs[$key]) }
    return
}

$running = @(Get-Process -ErrorAction SilentlyContinue | Where-Object {
    $_.ProcessName -in @('vodka', 'vodka-tracy', 'game_scarlett_master')
})
if ($running.Count -gt 0) {
    throw 'A VODKA game process is already running. Close it before recording a trace.'
}

if ($StartDelay -gt 0) {
    # Launch the game first: its Tracy client listens on 8086, so the capture
    # can connect after the world is up instead of recording the load.
    $gameInfo = New-StartInfo $exe $gameArgs
    foreach ($key in $envs.Keys) { $gameInfo.EnvironmentVariables[$key] = [string]$envs[$key] }
    $game = [System.Diagnostics.Process]::Start($gameInfo)
    Write-Host "Game started (pid $($game.Id)); waiting $StartDelay s for world entry..."
    $world = (Get-Date).AddSeconds($StartDelay)
    while ((Get-Date) -lt $world -and -not $game.HasExited) { Start-Sleep -Seconds 1 }
    if ($game.HasExited) {
        throw "The game exited before the capture started (exit code $($game.ExitCode))."
    }
    $captureInfo = New-StartInfo $captureExe $captureArgs
    $capture = [System.Diagnostics.Process]::Start($captureInfo)
    Write-Host "Tracy capture started (pid $($capture.Id)); recording $Seconds s. Play the route now."
} else {
    $captureInfo = New-StartInfo $captureExe $captureArgs
    $capture = [System.Diagnostics.Process]::Start($captureInfo)
    Write-Host "Tracy capture started (pid $($capture.Id)); waiting for the client..."
    Start-Sleep -Milliseconds 800

    $gameInfo = New-StartInfo $exe $gameArgs
    foreach ($key in $envs.Keys) { $gameInfo.EnvironmentVariables[$key] = [string]$envs[$key] }
    $game = [System.Diagnostics.Process]::Start($gameInfo)
    Write-Host "Game started (pid $($game.Id)); recording $Seconds s. Play the route now."
}

$deadline = (Get-Date).AddSeconds($Seconds + 60)
while (-not $capture.HasExited -and (Get-Date) -lt $deadline) {
    Start-Sleep -Milliseconds 500
}
if (-not $capture.HasExited) {
    Write-Warning 'Capture did not finish in time; stopping it.'
    try { $capture.Kill() } catch {}
}
$capture.WaitForExit(5000) | Out-Null

if ($StopGameAfter -and -not $game.HasExited) {
    Write-Host 'Stopping the game.'
    try { $game.Kill() } catch {}
}

if (Test-Path -LiteralPath $trace) {
    $item = Get-Item -LiteralPath $trace
    Write-Host ("Trace: {0} ({1:N1} MB)" -f $item.FullName, ($item.Length / 1MB))
    if ($Open -and (Test-Path -LiteralPath $profilerExe)) {
        Start-Process -FilePath $profilerExe -ArgumentList (Quote-Arg $trace)
    }
} else {
    Write-Warning "No trace was written. Is the client connected? Check $captureExe output and port 8086."
}
