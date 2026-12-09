#Requires -Version 5.1
<#
.SYNOPSIS
    Season 1 Seed Hunter: finds the best seed for all 28 unique 1v1 matchups.

.DESCRIPTION
    Builds the release `sim-cli` binary, then runs `sim-cli hunt` for every unique
    pairing of the 8 starter weapons (A vs B with index(left) < index(right), so no
    mirror matches). Results are ranked by Clutch Drama Score and written to:

        out/season1_28_best_seeds.json   full manifest, best score first
        out/season1_28_report.md        readable table + provisional standings

    Per matchup the script prefers the highest-ranked seed whose duration lands in the
    35.0-45.0 s YouTube Shorts sweet spot. If a matchup has no such seed in the hunted
    range, it falls back to the raw rank-1 seed and flags it in the report.

    With -RenderTop <N> the script additionally renders the N highest-scoring matchups
    as 9:16 MP4s into out/season1/.

.PARAMETER SeedCount
    Consecutive candidate seeds simulated per matchup (default 300).

.PARAMETER StartSeed
    First seed of every hunt batch (default 48209, the sim-cli default).

.PARAMETER RenderTop
    Number of top-ranked matchups to render as MP4 (default 0 = hunt only).

.PARAMETER Aspect
    Render aspect ratio when -RenderTop > 0 (default 9:16).

.PARAMETER Retries
    Extra attempts for a failed sim-cli invocation (default 1 retry).

.PARAMETER KeepRawReports
    Keep the per-matchup HuntReport JSON files in out/_season1_28_raw/.

.PARAMETER SkipBuild
    Reuse an existing target/release/sim-cli.exe instead of running cargo build.

.EXAMPLE
    powershell -NoProfile -ExecutionPolicy Bypass -File scripts/hunt_season1_28.ps1

.EXAMPLE
    powershell -NoProfile -ExecutionPolicy Bypass -File scripts/hunt_season1_28.ps1 -RenderTop 5
#>
[CmdletBinding()]
param(
    [ValidateRange(1, 100000)]
    [int]$SeedCount = 300,

    [uint64]$StartSeed = 48209,

    [ValidateRange(0, 28)]
    [int]$RenderTop = 0,

    [ValidateSet('9:16', '16:9')]
    [string]$Aspect = '9:16',

    [ValidateRange(0, 5)]
    [int]$Retries = 1,

    [switch]$KeepRawReports,

    [switch]$SkipBuild
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

$InvariantCulture = [System.Globalization.CultureInfo]::InvariantCulture
$IdealMinSecs = 35.0
$IdealMaxSecs = 45.0

function Format-Number {
    param(
        [double]$Value,
        [string]$Format
    )
    return $Value.ToString($Format, $InvariantCulture)
}

function Write-Utf8File {
    param(
        [string]$Path,
        [string]$Content
    )
    $encoding = [System.Text.UTF8Encoding]::new($false)
    [System.IO.File]::WriteAllText($Path, $Content, $encoding)
}

function Invoke-SimCli {
    param(
        [string]$Exe,
        [string[]]$Arguments,
        [int]$MaxAttempts
    )

    $attempt = 0
    while ($true) {
        $attempt++
        $previousPreference = $ErrorActionPreference
        $ErrorActionPreference = 'Continue'
        try {
            $output = & $Exe @Arguments 2>&1 | Out-String
            $exitCode = $LASTEXITCODE
        }
        finally {
            $ErrorActionPreference = $previousPreference
        }

        if ($exitCode -eq 0) {
            return $output
        }
        if ($attempt -ge $MaxAttempts) {
            throw ("sim-cli failed after {0} attempt(s) with exit code {1}:`n{2}" -f $attempt, $exitCode, $output.Trim())
        }
        Write-Warning ("sim-cli attempt {0} failed (exit {1}); retrying..." -f $attempt, $exitCode)
    }
}

$repoRoot = Split-Path -Parent $PSScriptRoot
$manifestPath = Join-Path $repoRoot 'Cargo.toml'
$simCli = Join-Path $repoRoot 'target\release\sim-cli.exe'
$outDir = Join-Path $repoRoot 'out'
$rawDir = Join-Path $outDir '_season1_28_raw'
$bestSeedsPath = Join-Path $outDir 'season1_28_best_seeds.json'
$reportPath = Join-Path $outDir 'season1_28_report.md'

if (-not (Test-Path -LiteralPath $manifestPath -PathType Leaf)) {
    throw "workspace manifest not found: $manifestPath"
}
if (-not (Test-Path -LiteralPath $outDir -PathType Container)) {
    New-Item -ItemType Directory -Path $outDir -Force | Out-Null
}
if (-not (Test-Path -LiteralPath $rawDir -PathType Container)) {
    New-Item -ItemType Directory -Path $rawDir -Force | Out-Null
}

# --- 1. Deterministic 8-weapon roster and the 28 unique pairings -----------------

$weapons = @(
    'demon_katana',
    'dragon_slayer',
    'colosseum_gladius',
    'executioner_axe',
    'primal_spear',
    'aegis_shield',
    'titan_bow',
    'arcane_wand'
)
if ($weapons.Count -ne 8) {
    throw "expected 8 starter weapons, got $($weapons.Count)"
}

$pairs = New-Object System.Collections.Generic.List[object]
for ($i = 0; $i -lt $weapons.Count; $i++) {
    for ($j = $i + 1; $j -lt $weapons.Count; $j++) {
        $pairs.Add([pscustomobject]@{
            Left    = $weapons[$i]
            Right   = $weapons[$j]
            Matchup = ('{0} vs {1}' -f $weapons[$i], $weapons[$j])
        })
    }
}
if ($pairs.Count -ne 28) {
    throw "expected 28 unique matchups, got $($pairs.Count)"
}

# --- 2. Ensure the release binary is available ----------------------------------

if (-not $SkipBuild) {
    $cargo = Get-Command cargo -ErrorAction SilentlyContinue
    if ($null -eq $cargo) {
        throw 'cargo was not found on PATH; install Rust or pass -SkipBuild with a prebuilt binary.'
    }
    Write-Host 'Building release sim-cli...'
    $previousPreference = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    try {
        $buildOutput = & cargo build --release -p sim-cli --manifest-path $manifestPath 2>&1 | Out-String
        $buildExit = $LASTEXITCODE
    }
    finally {
        $ErrorActionPreference = $previousPreference
    }
    if ($buildExit -ne 0) {
        throw ("cargo build failed with exit code {0}:`n{1}" -f $buildExit, $buildOutput.Trim())
    }
}
if (-not (Test-Path -LiteralPath $simCli -PathType Leaf)) {
    throw "release binary not found: $simCli"
}

$endSeed = $StartSeed + [uint64]($SeedCount - 1)
Write-Host ''
Write-Host '== Season 1 Seed Hunt: 28 unique 1v1 matchups =='
Write-Host ("Weapons : {0}" -f ($weapons -join ', '))
Write-Host ("Seeds   : {0} per matchup, range {1}..{2}" -f $SeedCount, $StartSeed, $endSeed)
Write-Host 'Ultimate: on'
Write-Host ("Output  : {0}" -f $outDir)
Write-Host ''

# --- 3. Hunt every matchup -------------------------------------------------------

$results = New-Object System.Collections.Generic.List[object]
$huntStopwatch = [System.Diagnostics.Stopwatch]::StartNew()
$index = 0

foreach ($pair in $pairs) {
    $index++
    $rawPath = Join-Path $rawDir ('{0}__vs__{1}.json' -f $pair.Left, $pair.Right)
    if (Test-Path -LiteralPath $rawPath) {
        Remove-Item -LiteralPath $rawPath -Force
    }

    $cliArgs = @(
        'hunt',
        '--left', $pair.Left,
        '--right', $pair.Right,
        '--ultimates', 'on',
        '--seeds', [string]$SeedCount,
        '--start-seed', [string]$StartSeed,
        '--top', '1',
        '--out', $rawPath
    )

    $matchStopwatch = [System.Diagnostics.Stopwatch]::StartNew()
    $huntOutput = Invoke-SimCli -Exe $simCli -Arguments $cliArgs -MaxAttempts ($Retries + 1)
    $matchStopwatch.Stop()

    if (-not (Test-Path -LiteralPath $rawPath -PathType Leaf)) {
        throw ("hunt produced no JSON report for {0}:`n{1}" -f $pair.Matchup, $huntOutput.Trim())
    }

    try {
        $huntReport = Get-Content -LiteralPath $rawPath -Raw | ConvertFrom-Json
    }
    catch {
        throw ("failed to parse hunt report for {0}: {1}" -f $pair.Matchup, $_.Exception.Message)
    }

    $seedReports = @($huntReport.reports)
    if ($seedReports.Count -eq 0) {
        throw ("hunt report for {0} contains no seed entries" -f $pair.Matchup)
    }

    $chosen = $null
    $chosenIndex = -1
    for ($ri = 0; $ri -lt $seedReports.Count; $ri++) {
        $candidateDuration = [double]$seedReports[$ri].duration_secs
        if ($candidateDuration -ge $IdealMinSecs -and $candidateDuration -le $IdealMaxSecs) {
            $chosen = $seedReports[$ri]
            $chosenIndex = $ri
            break
        }
    }

    $idealDuration = $true
    if ($null -eq $chosen) {
        # No 35-45 s seed in this batch: keep the canonical rank-1 seed and flag it.
        $chosen = $seedReports[0]
        $chosenIndex = 0
        $idealDuration = $false
    }

    $winner = '-'
    if ($null -ne $chosen.winner_id -and -not [string]::IsNullOrWhiteSpace([string]$chosen.winner_id)) {
        $winner = [string]$chosen.winner_id
    }

    $result = [pscustomobject]@{
        Left                = $pair.Left
        Right               = $pair.Right
        Matchup             = $pair.Matchup
        Seed                = [uint64]$chosen.seed
        Score               = [math]::Round([double]$chosen.clutch_score, 2)
        DurationSecs        = [math]::Round([double]$chosen.duration_secs, 3)
        Winner              = $winner
        WinnerHpPercent     = [math]::Round([double]$chosen.winner_hp_ratio * 100.0, 1)
        Parries             = [int]$chosen.total_parries
        Hits                = [int]$chosen.total_impacts
        UltimateActivations = [int]$chosen.ultimate_activations
        Classification      = [string]$chosen.classification
        FinalStateHash      = [string]$chosen.final_state_hash
        HunterRank          = $chosenIndex + 1
        IdealDuration       = $idealDuration
        HuntElapsedSecs     = [math]::Round($matchStopwatch.Elapsed.TotalSeconds, 3)
        SeedCount           = $SeedCount
        StartSeed           = $StartSeed
        EndSeed             = $endSeed
    }
    $results.Add($result)

    $idealTag = ''
    if (-not $idealDuration) {
        $idealTag = ' [no ideal-duration seed]'
    }
    Write-Host ('[{0,2}/{1}] {2,-42} seed={3} score={4} dur={5}s winner={6} ({7}s){8}' -f `
        $index,
        $pairs.Count,
        $pair.Matchup,
        $result.Seed,
        (Format-Number $result.Score 'F2'),
        (Format-Number $result.DurationSecs 'F1'),
        $result.Winner,
        (Format-Number $result.HuntElapsedSecs 'F2'),
        $idealTag)
}

$huntStopwatch.Stop()

# --- 4. Rank matchups deterministically (same tie-break spirit as the hunter) ----

$sorted = @($results | Sort-Object -Property `
    @{ Expression = { $_.Score }; Descending = $true }, `
    @{ Expression = { $_.IdealDuration }; Descending = $true }, `
    @{ Expression = { $_.Parries }; Descending = $true }, `
    @{ Expression = { $_.Seed }; Ascending = $true }, `
    @{ Expression = { $_.Matchup }; Ascending = $true })

$ranked = New-Object System.Collections.Generic.List[object]
$rank = 0
$idealPickCount = 0
foreach ($match in $sorted) {
    $rank++
    if ($match.IdealDuration) {
        $idealPickCount++
    }
    $ranked.Add([pscustomobject]([ordered]@{
        Rank                = $rank
        Matchup             = $match.Matchup
        Left                = $match.Left
        Right               = $match.Right
        BestSeed            = $match.Seed
        Score               = $match.Score
        DurationSecs        = $match.DurationSecs
        DurationLabel       = ('{0}s' -f (Format-Number $match.DurationSecs 'F1'))
        Winner              = $match.Winner
        WinnerHpPercent     = $match.WinnerHpPercent
        Parries             = $match.Parries
        Hits                = $match.Hits
        UltimateActivations = $match.UltimateActivations
        Classification      = $match.Classification
        IdealDuration       = $match.IdealDuration
        HunterRank          = $match.HunterRank
        FinalStateHash      = $match.FinalStateHash
        HuntElapsedSecs     = $match.HuntElapsedSecs
        SeedCount           = $match.SeedCount
        StartSeed           = $match.StartSeed
        EndSeed             = $match.EndSeed
    }))
}

# --- 5. Provisional standings: wins per weapon across the 28 fights --------------

$wins = @{}
$losses = @{}
$draws = @{}
foreach ($weapon in $weapons) {
    $wins[$weapon] = 0
    $losses[$weapon] = 0
    $draws[$weapon] = 0
}

$drawCount = 0
foreach ($match in $ranked) {
    if ($match.Winner -eq $match.Left) {
        $wins[$match.Left]++
        $losses[$match.Right]++
    }
    elseif ($match.Winner -eq $match.Right) {
        $wins[$match.Right]++
        $losses[$match.Left]++
    }
    else {
        # Timeout / no KO: no win awarded, both sides record a draw.
        $draws[$match.Left]++
        $draws[$match.Right]++
        $drawCount++
    }
}

$standingRows = New-Object System.Collections.Generic.List[object]
foreach ($weapon in $weapons) {
    $played = $wins[$weapon] + $losses[$weapon] + $draws[$weapon]
    $winRate = 0.0
    if ($played -gt 0) {
        $winRate = [math]::Round(100.0 * $wins[$weapon] / $played, 1)
    }
    $standingRows.Add([pscustomobject]@{
        Weapon  = $weapon
        Played  = $played
        Wins    = $wins[$weapon]
        Losses  = $losses[$weapon]
        Draws   = $draws[$weapon]
        WinRate = $winRate
    })
}

$standings = New-Object System.Collections.Generic.List[object]
$standingRank = 0
$orderedStandings = @($standingRows | Sort-Object -Property `
    @{ Expression = { $_.Wins }; Descending = $true }, `
    @{ Expression = { $_.Losses }; Ascending = $true }, `
    @{ Expression = { $_.Weapon }; Ascending = $true })
foreach ($row in $orderedStandings) {
    $standingRank++
    $standings.Add([pscustomobject]([ordered]@{
        Rank    = $standingRank
        Weapon  = $row.Weapon
        Played  = $row.Played
        Wins    = $row.Wins
        Losses  = $row.Losses
        Draws   = $row.Draws
        WinRate = $row.WinRate
    }))
}

# --- 6. Write JSON manifest and Markdown report ----------------------------------

$generatedAt = [DateTime]::UtcNow.ToString('yyyy-MM-ddTHH:mm:ssZ', $InvariantCulture)
$totalHuntSeconds = [math]::Round($huntStopwatch.Elapsed.TotalSeconds, 2)
$totalWins = 28 - $drawCount

$manifest = [pscustomobject]([ordered]@{
    schema           = 'season1_28_best_seeds/v1'
    generatedAtUtc   = $generatedAt
    binary           = 'target/release/sim-cli.exe'
    ultimates        = 'on'
    seedCount        = $SeedCount
    startSeed        = $StartSeed
    endSeed          = $endSeed
    matchupCount     = $ranked.Count
    idealWindowSecs  = @($IdealMinSecs, $IdealMaxSecs)
    idealPickCount   = $idealPickCount
    totalHuntSeconds = $totalHuntSeconds
    draws            = $drawCount
    standings        = [object[]]$standings.ToArray()
    matches          = [object[]]$ranked.ToArray()
})

$manifestJson = $manifest | ConvertTo-Json -Depth 8
Write-Utf8File -Path $bestSeedsPath -Content ($manifestJson + "`r`n")

$md = New-Object System.Collections.Generic.List[string]
$md.Add('# Season 1 - 28 Unique 1v1 Best Seeds')
$md.Add('')
$md.Add(('- Generated: {0}' -f $generatedAt))
$md.Add(('- Binary: `target/release/sim-cli.exe` (release)'))
$md.Add(('- Seed hunt: {0} consecutive seeds per matchup, range `{1}..{2}`' -f $SeedCount, $StartSeed, $endSeed))
$md.Add('- Ultimates: `on`')
$md.Add(('- Duration target: {0}-{1} s (ideal-window seed preferred; canonical rank-1 fallback when none exists)' -f (Format-Number $IdealMinSecs 'F0'), (Format-Number $IdealMaxSecs 'F0')))
$md.Add(('- Ideal-window picks: {0}/{1}' -f $idealPickCount, $ranked.Count))
$md.Add(('- Total hunt time: {0} s' -f (Format-Number $totalHuntSeconds 'F2')))
$md.Add('')
$md.Add('## Matchups (sorted by Clutch Drama Score)')
$md.Add('')
$md.Add('| Rank | Matchup | Best Seed | Score | Duration | Winner | Parry | Hits | Class |')
$md.Add('|---:|---|---:|---:|---:|---|---:|---:|---|')
foreach ($match in $ranked) {
    $md.Add(('| {0} | {1} | {2} | {3} | {4} | {5} | {6} | {7} | {8} |' -f `
        $match.Rank,
        $match.Matchup,
        $match.BestSeed,
        (Format-Number $match.Score 'F2'),
        $match.DurationLabel,
        $match.Winner,
        $match.Parries,
        $match.Hits,
        $match.Classification))
}
$md.Add('')
$md.Add('## Provisional standings (wins across all 28 matches)')
$md.Add('')
$md.Add('| Rank | Weapon | Played | Wins | Losses | Draws | Win Rate |')
$md.Add('|---:|---|---:|---:|---:|---:|---:|')
foreach ($row in $standings) {
    $md.Add(('| {0} | {1} | {2} | {3} | {4} | {5} | {6}% |' -f `
        $row.Rank,
        $row.Weapon,
        $row.Played,
        $row.Wins,
        $row.Losses,
        $row.Draws,
        (Format-Number $row.WinRate 'F1')))
}
$md.Add('')
$md.Add(('- Total wins awarded: {0}/28 (draws: {1})' -f $totalWins, $drawCount))
$md.Add('- Note: each weapon appears in exactly 7 of the 28 unique matchups.')
$md.Add('')
$md.Add('## Notes')
$md.Add('')
$md.Add('- Best seed = highest-ranked hunter seed inside the 35.0-45.0 s window; if the batch has none, the canonical rank-1 seed is used and `IdealDuration` is `false` in the JSON.')
$md.Add('- Ranking across matchups: Score desc, ideal duration first, parries desc, seed asc, matchup asc.')
$md.Add('- Scores come from `sim-core` `clutch_score`; seeds are fully deterministic and reproducible with the recorded `startSeed`/`seedCount`.')
$md.Add('')

Write-Utf8File -Path $reportPath -Content ($md -join "`r`n")

# --- 7. Print the top 10 summary --------------------------------------------------

Write-Host ''
Write-Host '== Top 10 matchups by score =='
Write-Host ('{0,4} | {1,-42} | {2,6} | {3,6} | {4,8} | {5,-18} | {6,5} | {7,4}' -f 'RANK', 'MATCHUP', 'SEED', 'SCORE', 'DURATION', 'WINNER', 'PARRY', 'HIT')
Write-Host ('{0}' -f ('-' * 116))
$topCount = [Math]::Min(10, $ranked.Count)
for ($ti = 0; $ti -lt $topCount; $ti++) {
    $match = $ranked[$ti]
    Write-Host ('{0,4} | {1,-42} | {2,6} | {3,6} | {4,8} | {5,-18} | {6,5} | {7,4}' -f `
        $match.Rank,
        $match.Matchup,
        $match.BestSeed,
        (Format-Number $match.Score 'F2'),
        $match.DurationLabel,
        $match.Winner,
        $match.Parries,
        $match.Hits)
}

Write-Host ''
Write-Host ("Wrote {0}" -f $bestSeedsPath)
Write-Host ("Wrote {0}" -f $reportPath)

# --- 8. Optional: render the top N matchups as 9:16 MP4 ---------------------------

$renderFailures = New-Object System.Collections.Generic.List[string]
if ($RenderTop -gt 0) {
    $ffmpeg = Get-Command ffmpeg -ErrorAction SilentlyContinue
    if ($null -eq $ffmpeg) {
        throw 'RenderTop > 0 requires ffmpeg on PATH.'
    }

    $renderDir = Join-Path $outDir 'season1'
    if (-not (Test-Path -LiteralPath $renderDir -PathType Container)) {
        New-Item -ItemType Directory -Path $renderDir -Force | Out-Null
    }

    Write-Host ''
    Write-Host ("== Rendering top {0} matchup(s) at {1} into {2} ==" -f $RenderTop, $Aspect, $renderDir)

    for ($ri = 0; $ri -lt $RenderTop; $ri++) {
        $match = $ranked[$ri]
        $fileName = ('{0:D2}_{1}_vs_{2}_seed{3}.mp4' -f $match.Rank, $match.Left, $match.Right, $match.BestSeed)
        $videoPath = Join-Path $renderDir $fileName
        $cliArgs = @(
            'render',
            '--left', $match.Left,
            '--right', $match.Right,
            '--seed', [string]$match.BestSeed,
            '--aspect', $Aspect,
            '--ultimates', 'on',
            '--out', $videoPath
        )

        Write-Host ('[{0}/{1}] {2} seed={3} -> {4}' -f ($ri + 1), $RenderTop, $match.Matchup, $match.BestSeed, $videoPath)
        try {
            $renderOutput = Invoke-SimCli -Exe $simCli -Arguments $cliArgs -MaxAttempts ($Retries + 1)
            Write-Host ('    {0}' -f (($renderOutput.Trim() -split "`r?`n")[-1]))
        }
        catch {
            $renderFailures.Add(('{0}: {1}' -f $match.Matchup, $_.Exception.Message))
            Write-Warning ('render failed for {0}' -f $match.Matchup)
        }
    }

    if ($renderFailures.Count -gt 0) {
        throw ("{0} of {1} render(s) failed:`n{2}" -f $renderFailures.Count, $RenderTop, ($renderFailures -join "`n"))
    }
}

# --- 9. Cleanup ----------------------------------------------------------------

if (-not $KeepRawReports) {
    if (Test-Path -LiteralPath $rawDir) {
        Remove-Item -LiteralPath $rawDir -Recurse -Force
    }
}
else {
    Write-Host ("Raw hunt reports kept in {0}" -f $rawDir)
}

Write-Host ''
Write-Host 'Season 1 hunt complete.'
