#Requires -Version 5.1
<#
.SYNOPSIS
    Pull / push the Physics AI Studio repo through the local tunnel proxy.

.DESCRIPTION
    Collapses the manual tunnel workflow into a single command:

      * Start / verify the local proxy tunnel (default 127.0.0.1:8788).
      * Fetch + pull over HTTPS through that proxy.
      * Push over SSH on port 443 (ssh.github.com) through the same proxy,
        using C:\Users\<user>\.ssh\connect.exe as the SSH ProxyCommand.

    No credentials are stored, printed, or prompted for. The tunnel is the only
    route to github.com on this machine.

    Whenever the action finishes (success OR failure) the tunnel is stopped
    again, so no proxy is ever left listening behind the user's back. Pass
    -KeepTunnel to opt out (e.g. when chaining several commands by hand).

.PARAMETER Action
    Start  : start (or reuse) the tunnel and verify GitHub is reachable.
    Stop   : stop the tunnel and confirm the port is closed.
    Status : tunnel health + branch + ahead/behind + working tree summary.
    Pull   : fast-forward pull through the tunnel (-Rebase to rebase instead).
    Push   : guard against a stale base, then push over SSH :443 via the tunnel.
    Sync   : Pull followed by Push.

.PARAMETER Rebase
    Use `git pull --rebase` instead of `--ff-only` for Action = Pull / Sync.

.PARAMETER KeepTunnel
    Skip the automatic tunnel shutdown that normally runs after every action.
    Use only when you deliberately want the proxy to stay up (the default is
    to stop it, so `127.0.0.1:8788` is never left listening).

.EXAMPLE
    powershell -ExecutionPolicy Bypass -File .agents/skills/git-tunnel-sync/scripts/git-tunnel.ps1 -Action Sync

.EXAMPLE
    .\.agents\skills\git-tunnel-sync\scripts\git-tunnel.ps1 -Action Status

.NOTES
    Override defaults with env vars:
      PHYSICS_AI_TUNNEL_PORT    (default 8788)
      PHYSICS_AI_TUNNEL_SCRIPT  (default D:\TOOLS\CUI\scripts\tunnel.ps1)
      PHYSICS_AI_SSH_KEY        (default $HOME\.ssh\id_ed25519_physcraft)
      PHYSICS_AI_CONNECT_EXE    (default $HOME\.ssh\connect.exe)
#>
[CmdletBinding()]
param(
    [ValidateSet('Start', 'Stop', 'Status', 'Pull', 'Push', 'Sync')]
    [string]$Action = 'Status',

    [switch]$Rebase,

    # Opt out of the automatic tunnel shutdown that runs after every action.
    [switch]$KeepTunnel
)

$ErrorActionPreference = 'Stop'

# --------------------------------------------------------------- configuration
$TunnelPort = if ($env:PHYSICS_AI_TUNNEL_PORT) { [int]$env:PHYSICS_AI_TUNNEL_PORT } else { 8788 }
$TunnelScript = if ($env:PHYSICS_AI_TUNNEL_SCRIPT) { $env:PHYSICS_AI_TUNNEL_SCRIPT } else { 'D:\TOOLS\CUI\scripts\tunnel.ps1' }
$SshKeyPath = if ($env:PHYSICS_AI_SSH_KEY) { $env:PHYSICS_AI_SSH_KEY } else { Join-Path $HOME '.ssh\id_ed25519_physcraft' }
$ConnectExe = if ($env:PHYSICS_AI_CONNECT_EXE) { $env:PHYSICS_AI_CONNECT_EXE } else { Join-Path $HOME '.ssh\connect.exe' }
$ProxyUrl = "http://127.0.0.1:$TunnelPort"

# --------------------------------------------------------------------- logging
function Write-Step { param([string]$Message) Write-Host "==> $Message" -ForegroundColor Cyan }
function Write-Ok { param([string]$Message) Write-Host "    $Message" -ForegroundColor Green }
function Write-Note { param([string]$Message) Write-Host "    $Message" -ForegroundColor DarkGray }
function Write-Warn { param([string]$Message) Write-Host "    $Message" -ForegroundColor Yellow }

# ------------------------------------------------------------------- primitives
function Get-RepoRoot {
    $dir = $PSScriptRoot
    while ($dir) {
        if (Test-Path -LiteralPath (Join-Path $dir '.git')) { return $dir }
        $parent = Split-Path -Parent $dir
        if (-not $parent -or $parent -eq $dir) { break }
        $dir = $parent
    }
    return (Get-Location).Path
}

function Invoke-Git {
    param(
        [Parameter(Mandatory)][string[]]$GitArguments,
        [switch]$AllowFailure
    )
    # git writes progress/remote lines to stderr; Windows PowerShell would turn those
    # into terminating ErrorRecords while $ErrorActionPreference is 'Stop'.
    $previous = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    try {
        $raw = & git @GitArguments 2>&1
        $code = $LASTEXITCODE
    }
    finally {
        $ErrorActionPreference = $previous
    }
    $lines = @($raw | ForEach-Object { $_.ToString() })
    if (-not $AllowFailure -and $code -ne 0) {
        $lines | ForEach-Object { Write-Note $_ }
        throw "git $($GitArguments -join ' ') failed (exit $code)"
    }
    return [pscustomobject]@{ ExitCode = $code; Lines = $lines }
}

function Get-CurrentBranch {
    # symbolic-ref also works on an unborn branch (fresh `git init`, before the first commit),
    # where `rev-parse --abbrev-ref HEAD` fails on older Git versions.
    $r = Invoke-Git -GitArguments @('symbolic-ref', '--short', 'HEAD') -AllowFailure
    if ($r.ExitCode -eq 0) {
        return ($r.Lines | Where-Object { $_ } | Select-Object -First 1).Trim()
    }
    $r = Invoke-Git -GitArguments @('rev-parse', '--abbrev-ref', 'HEAD')
    return ($r.Lines | Where-Object { $_ } | Select-Object -First 1).Trim()
}

function Get-OriginInfo {
    $r = Invoke-Git -GitArguments @('remote', 'get-url', 'origin')
    $url = ($r.Lines | Where-Object { $_ } | Select-Object -First 1).Trim()
    if ($url -notmatch 'github\.com[:/]+(?<owner>[^/]+)/(?<repo>[^/]+?)(?:\.git)?/*$') {
        throw "Unsupported origin URL (expected a github.com remote): $url"
    }
    return [pscustomobject]@{
        Url   = $url
        Owner = $Matches.owner
        Repo  = $Matches.repo
        Slug  = "$($Matches.owner)/$($Matches.repo)"
    }
}

function Get-Count {
    param([Parameter(Mandatory)][string]$Range)
    $r = Invoke-Git -GitArguments @('rev-list', '--count', $Range) -AllowFailure
    if ($r.ExitCode -ne 0) { return $null }
    return [int](($r.Lines | Where-Object { $_ } | Select-Object -First 1).Trim())
}

# ----------------------------------------------------------------------- tunnel
function Test-TunnelPort {
    $probe = [Net.Sockets.TcpClient]::new()
    try {
        return ($probe.ConnectAsync('127.0.0.1', $TunnelPort).Wait(500) -and $probe.Connected)
    }
    catch { return $false }
    finally { $probe.Dispose() }
}

function Test-ProxyReachability {
    $curl = Get-Command curl.exe -ErrorAction SilentlyContinue
    if (-not $curl) { return $null }
    $code = & $curl.Source -sS --proxy $ProxyUrl --max-time 20 -o NUL -w '%{http_code}' 'https://github.com/' 2>&1
    return (($code | Out-String).Trim())
}

function Start-TunnelIfNeeded {
    if (Test-TunnelPort) {
        Write-Ok "tunnel already listening on 127.0.0.1:$TunnelPort"
        return
    }
    if (-not (Test-Path -LiteralPath $TunnelScript)) {
        throw "Tunnel script not found: $TunnelScript (override with `$env:PHYSICS_AI_TUNNEL_SCRIPT)"
    }
    Write-Step 'starting tunnel'
    & $TunnelScript -NoBrowser | ForEach-Object { Write-Note $_ }
    for ($i = 0; $i -lt 25; $i++) {
        Start-Sleep -Milliseconds 300
        if (Test-TunnelPort) { Write-Ok "tunnel ready on 127.0.0.1:$TunnelPort"; return }
    }
    throw "Tunnel did not open 127.0.0.1:$TunnelPort - inspect D:\TOOLS\CUI\.local\client.stderr.log"
}

function Stop-Tunnel {
    if (-not (Test-TunnelPort)) { Write-Ok "127.0.0.1:$TunnelPort already closed"; return }
    if (-not (Test-Path -LiteralPath $TunnelScript)) { throw "Tunnel script not found: $TunnelScript" }
    Write-Step 'stopping tunnel'
    & $TunnelScript -Stop | ForEach-Object { Write-Note $_ }
    for ($i = 0; $i -lt 20; $i++) {
        Start-Sleep -Milliseconds 250
        if (-not (Test-TunnelPort)) { Write-Ok "127.0.0.1:$TunnelPort closed"; return }
    }
    Write-Warn "127.0.0.1:$TunnelPort is still open - close the tunnel browser manually"
}

# ------------------------------------------------------------------------- pull
function Invoke-Pull {
    Start-TunnelIfNeeded
    $branch = Get-CurrentBranch
    $mode = if ($Rebase) { '--rebase' } else { '--ff-only' }
    Write-Step "pulling origin/$branch ($mode) through $ProxyUrl"
    $pull = Invoke-Git -GitArguments @('-c', "http.proxy=$ProxyUrl", 'pull', $mode, 'origin', $branch) -AllowFailure
    $pull.Lines | ForEach-Object { Write-Note $_ }
    if ($pull.ExitCode -ne 0) {
        throw 'pull failed - rerun with -Action Pull -Rebase if local and remote history diverged'
    }
    Write-Ok "up to date with origin/$branch"
}

# ------------------------------------------------------------------------- push
function Install-ConnectHelperIfNeeded {
    if (Test-Path -LiteralPath $ConnectExe) { return }
    $candidates = @(
        'C:\Program Files\Git\mingw64\bin\connect.exe',
        'C:\Program Files\Git\usr\bin\connect.exe',
        'C:\Program Files (x86)\Git\mingw64\bin\connect.exe'
    ) | Where-Object { Test-Path -LiteralPath $_ }
    $source = $candidates | Select-Object -First 1
    if (-not $source) {
        throw 'connect.exe not found - install Git for Windows or set PHYSICS_AI_CONNECT_EXE'
    }
    $parent = Split-Path -Parent $ConnectExe
    if (-not (Test-Path -LiteralPath $parent)) { New-Item -ItemType Directory -Path $parent -Force | Out-Null }
    Copy-Item -LiteralPath $source -Destination $ConnectExe -Force
    Write-Ok "installed connect.exe helper -> $ConnectExe"
}

function Invoke-Push {
    Start-TunnelIfNeeded
    Install-ConnectHelperIfNeeded

    if (-not (Test-Path -LiteralPath $SshKeyPath)) {
        throw "SSH key not found: $SshKeyPath (register the matching public key on GitHub)"
    }

    $branch = Get-CurrentBranch
    $origin = Get-OriginInfo

    Write-Step "fetching origin/$branch"
    $fetch = Invoke-Git -GitArguments @('-c', "http.proxy=$ProxyUrl", 'fetch', 'origin', '--prune') -AllowFailure
    if ($fetch.ExitCode -ne 0) {
        $fetch.Lines | ForEach-Object { Write-Note $_ }
        throw 'fetch failed - tunnel is up but GitHub is unreachable; retry or restart the tunnel'
    }

    $behind = Get-Count -Range "HEAD..origin/$branch"
    if ($null -ne $behind -and $behind -gt 0) {
        Write-Warn "origin/$branch has $behind commit(s) you do not have"
        throw 'push aborted - run Action=Pull first (never force-push shared history)'
    }

    $ahead = Get-Count -Range "origin/$branch..HEAD"
    if ($ahead -eq 0) { Write-Ok 'nothing to push - branch already matches origin'; return }

    $key = $SshKeyPath -replace '\\', '/'
    $connect = $ConnectExe -replace '\\', '/'
    $sshCommand = "ssh -i '$key' -o IdentitiesOnly=yes -o StrictHostKeyChecking=accept-new -o 'ProxyCommand=$connect -H 127.0.0.1:$TunnelPort %h %p'"
    $pushUrl = "ssh://git@ssh.github.com:443/$($origin.Slug).git"

    Write-Step "pushing $ahead commit(s) over SSH :443 through $ProxyUrl"
    $env:GIT_SSH_COMMAND = $sshCommand
    $env:GIT_TERMINAL_PROMPT = '0'
    $env:GCM_INTERACTIVE = 'never'
    try {
        $push = Invoke-Git -GitArguments @('-c', "core.sshCommand=$sshCommand", 'push', $pushUrl, "${branch}:$branch") -AllowFailure
    }
    finally {
        Remove-Item Env:GIT_SSH_COMMAND -ErrorAction SilentlyContinue
        Remove-Item Env:GIT_TERMINAL_PROMPT -ErrorAction SilentlyContinue
        Remove-Item Env:GCM_INTERACTIVE -ErrorAction SilentlyContinue
    }

    if ($push.ExitCode -ne 0) {
        $push.Lines | ForEach-Object { Write-Note $_ }
        throw 'push failed - check that the SSH key is registered on the GitHub account that owns the repo'
    }
    $push.Lines | Where-Object { $_ -match '->' } | ForEach-Object { Write-Ok $_ }

    Invoke-Git -GitArguments @('-c', "http.proxy=$ProxyUrl", 'fetch', 'origin') -AllowFailure | Out-Null
    Write-Ok "origin/$branch is now up to date"
}

# ----------------------------------------------------------------------- status
function Show-Status {
    $tunnelUp = Test-TunnelPort
    Write-Step ('tunnel: ' + $(if ($tunnelUp) { "listening on 127.0.0.1:$TunnelPort" } else { 'DOWN - run -Action Start' }))
    if ($tunnelUp) {
        $reach = Test-ProxyReachability
        if ($reach -eq '200') { Write-Ok "github via tunnel: HTTP $reach" }
        elseif ($reach) { Write-Warn "github via tunnel: $reach" }
    } else {
        Write-Warn "git fetch/pull will fail until the tunnel is started"
    }

    $origin = Get-OriginInfo
    $branch = Get-CurrentBranch
    Write-Step "repo: $($origin.Slug)"
    Write-Ok "branch: $branch"

    $status = Invoke-Git -GitArguments @('status', '--short', '--branch') -AllowFailure
    $header = $status.Lines | Where-Object { $_ } | Select-Object -First 1
    $changes = @($status.Lines | Select-Object -Skip 1 | Where-Object { $_ })
    Write-Ok "working tree: $($changes.Count) changed path(s)  |  $header"
    $changes | Select-Object -First 15 | ForEach-Object { Write-Note $_ }
    if ($changes.Count -gt 15) { Write-Warn "... and $($changes.Count - 15) more" }

    if ($tunnelUp) {
        $fetch = Invoke-Git -GitArguments @('-c', "http.proxy=$ProxyUrl", 'fetch', 'origin', '--quiet') -AllowFailure
        if ($fetch.ExitCode -eq 0) {
            $counts = Invoke-Git -GitArguments @('rev-list', '--left-right', '--count', "origin/$branch...HEAD") -AllowFailure
            if ($counts.ExitCode -eq 0) {
                $parts = (($counts.Lines | Where-Object { $_ } | Select-Object -First 1).Trim() -split '\s+')
                Write-Ok "ahead: $($parts[1])   behind: $($parts[0])"
            }
        }
        else {
            Write-Warn 'could not refresh origin (proxy hiccup) - counts may be stale'
        }
    }
}

# ------------------------------------------------------------------ entrypoint
if (-not (Get-Command git -ErrorAction SilentlyContinue)) {
    throw 'git is not on PATH - install Git for Windows first'
}

$repoRoot = Get-RepoRoot
Push-Location -LiteralPath $repoRoot
try {
    switch ($Action) {
        'Start' { Start-TunnelIfNeeded }
        'Stop' { Stop-Tunnel }
        'Status' { Show-Status }
        'Pull' { Invoke-Pull }
        'Push' { Invoke-Push }
        'Sync' {
            Invoke-Pull
            Invoke-Push
        }
    }
}
finally {
    Pop-Location
    # Always leave the machine with the tunnel closed, even when the action failed.
    # The user never wants a stray proxy left listening after a sync command.
    if (-not $KeepTunnel) {
        try { Stop-Tunnel }
        catch { Write-Warn "automatic tunnel cleanup failed: $($_.Exception.Message)" }
    }
}
