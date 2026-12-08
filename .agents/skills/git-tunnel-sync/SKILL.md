---
name: git-tunnel-sync
description: Pulls and pushes the Physics AI Studio repository through the local tunnel proxy at 127.0.0.1:8788 — HTTPS for fetch/pull and SSH over port 443 for push. Always stops the tunnel again when the command finishes, so no proxy is left listening. Use when syncing this repo with GitHub, when git reports proxy/CONNECT/credential/timeout failures, when the tunnel is down, or when the user asks to pull or push through the tunnel. Do not use for history surgery (interactive rebase, reset --hard, filter-branch) or for repositories other than physics-ai-studio.
---

# Git Sync Through the Local Tunnel

This machine cannot reach `github.com` directly. Every network hop to GitHub —
`git clone`, `fetch`, `pull`, `push`, `cargo` — must go through the local
proxy tunnel on **`127.0.0.1:8788`**.

The tunnel is a local HTTP CONNECT proxy (`D:\TOOLS\CUI\scripts\tunnel.ps1`).
Git uses it through **two different transports**, and mixing them up is the #1
cause of failures:

| Operation | Transport | How the tunnel is used |
|---|---|---|
| `fetch` / `pull` | HTTPS | `git -c http.proxy=http://127.0.0.1:8788` |
| `push` | SSH **port 443** (`ssh.github.com`) | `connect.exe -H 127.0.0.1:8788 %h %p` as `ProxyCommand` |

Plain `git push` over HTTPS **cannot work**: GitHub requires an interactive
credential prompt, which is unavailable (and would need a token in chat).
Plain `ssh git@github.com` **cannot work** either: port 22 is blocked. Always
push over SSH on port 443 through the proxy.

---

## 1. One Command (preferred)

```powershell
# health: tunnel + proxy reachability + branch + ahead/behind + dirty files
powershell -NoProfile -ExecutionPolicy Bypass -File .agents/skills/git-tunnel-sync/scripts/git-tunnel.ps1 -Action Status

# start tunnel only (idempotent; stopped again when the command returns)
powershell -NoProfile -ExecutionPolicy Bypass -File .agents/skills/git-tunnel-sync/scripts/git-tunnel.ps1 -Action Start

# fast-forward pull through the tunnel
powershell -NoProfile -ExecutionPolicy Bypass -File .agents/skills/git-tunnel-sync/scripts/git-tunnel.ps1 -Action Pull

# push through the tunnel (aborts if origin is ahead)
powershell -NoProfile -ExecutionPolicy Bypass -File .agents/skills/git-tunnel-sync/scripts/git-tunnel.ps1 -Action Push

# pull then push
powershell -NoProfile -ExecutionPolicy Bypass -File .agents/skills/git-tunnel-sync/scripts/git-tunnel.ps1 -Action Sync

# diverged history
powershell -NoProfile -ExecutionPolicy Bypass -File .agents/skills/git-tunnel-sync/scripts/git-tunnel.ps1 -Action Pull -Rebase

# keep the tunnel up afterwards (opt out of the automatic shutdown)
powershell -NoProfile -ExecutionPolicy Bypass -File .agents/skills/git-tunnel-sync/scripts/git-tunnel.ps1 -Action Sync -KeepTunnel
```

Exit code `0` means success; anything else prints a coloured failure reason.
`Push` refuses to run when the branch is behind (`push aborted - run Action=Pull first`)
so shared history is never force-pushed by accident.

**The tunnel is always stopped when the command finishes** — on success, on
failure, and after `Status` — so `127.0.0.1:8788` is never left listening. The
script starts the proxy only for the duration of the action. Pass `-KeepTunnel`
only when you deliberately want the proxy left running (e.g. chaining several
raw `git` commands by hand).

---

## 2. Manual Fallback (if the helper script is unavailable)

```powershell
# 1) tunnel must be alive first
D:\TOOLS\CUI\scripts\tunnel.ps1 -NoBrowser

# 2) pull over HTTPS through the proxy
git -c http.proxy=http://127.0.0.1:8788 pull --ff-only

# 3) push over SSH :443 through the same proxy
$ssh = "ssh -i 'C:/Users/rexi/.ssh/id_ed25519_physcraft' -o IdentitiesOnly=yes " +
       "-o 'ProxyCommand=C:/Users/rexi/.ssh/connect.exe -H 127.0.0.1:8788 %h %p' " +
       "-o StrictHostKeyChecking=accept-new"
git -c "core.sshCommand=$ssh" push ssh://git@ssh.github.com:443/RexiJuliansyah/physics-ai-studio.git main:main

# 4) stop the tunnel when done (the helper script does this automatically)
D:\TOOLS\CUI\scripts\tunnel.ps1 -Stop
```

Rules for the manual path:

* Use **forward slashes** inside `-i` / `ProxyCommand` values. Backslashes are
  parsed as escapes by `ssh`.
* Never let git fall back to `https://…` for `push` — it will fail with
  `could not read Username for 'https://github.com'`.
* `git` writing to stderr makes Windows PowerShell surface `NativeCommandError`.
  That is noise, not a failure — judge the result by `$LASTEXITCODE` and by the
  `old..new  main -> main` line.

---

## 3. Persistent Setup (already done — do not repeat)

Everything below survives a reboot. Only the **tunnel process** is not a Windows
service and must be started again after every restart. The helper script starts
it on demand for each action and stops it again when the action finishes, so no
stray proxy is left listening between syncs.

| Item | Value |
|---|---|
| SSH key (no passphrase) | `C:\Users\rexi\.ssh\id_ed25519_physcraft` |
| Public key fingerprint | `SHA256:/qpXQiDjeJjiSRVcsXqpVYI4x/Y852/yrgWh6/x1++I` |
| Key owner | `rexijuliansyah14@gmail.com` (`RexiJuliansyah` on GitHub) |
| SSH proxy helper | `C:\Users\rexi\.ssh\connect.exe` |
| Remote | `https://github.com/RexiJuliansyah/physics-ai-studio.git` |
| Repo-local `http.proxy` | `http://127.0.0.1:8788` |
| Tunnel proxy port | `8788` (`D:\TOOLS\CUI\.env` → `LOCAL_PORT`) |

Re-run setup only if: the repo is re-cloned, `connect.exe` is deleted, the SSH
key is removed, or the machine/user changes.

```powershell
# full re-setup, if ever needed
Copy-Item 'C:\Program Files\Git\mingw64\bin\connect.exe' "$HOME\.ssh\connect.exe" -Force
git config --local http.proxy http://127.0.0.1:8788
git config --local user.name  "Rexi Juliansyah"
git config --local user.email "rexijuliansyah14@gmail.com"
```

---

## 4. Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| `Unable to connect to relay host, errno=10061` | tunnel is down | `-Action Start` (or `tunnel.ps1 -NoBrowser`) |
| `CONNECT tunnel failed, response 502` | tunnel alive but upstream refused that host | retry; if it persists, check the tunnel upstream and try again later |
| `schannel: timed out sending data` | tunnel half-dead after sleep/network switch | `tunnel.ps1 -Stop` then start again |
| `could not read Username for 'https://github.com'` | HTTPS push attempted | push to `ssh://git@ssh.github.com:443/...` instead |
| `Permission denied (publickey)` | key not registered / wrong key | verify with `ssh-keygen -lf $HOME\.ssh\id_ed25519_physcraft.pub`, re-add to GitHub → Settings → SSH keys |
| `! [rejected] ... fetch first` | origin moved ahead | `-Action Pull` (or `-Rebase`), then `-Action Push` |
| `non-fast-forward` after pull | local history diverged | `-Action Pull -Rebase`, resolve conflicts, then push |
| `connect.exe not found` | helper deleted | script auto-copies it from Git for Windows |
| Port `8788` still open after `-Stop` | foreground client or browser | close the tunnel Firefox window, re-run `-Stop` |

Useful probes:

```powershell
Get-NetTCPConnection -LocalAddress 127.0.0.1 -LocalPort 8788 -State Listen
curl.exe -sS --proxy http://127.0.0.1:8788 -o NUL -w "github: %{http_code}`n" https://github.com/
git config --local --list --show-origin
```

---

## 5. Non-Negotiable Rules

1. **Never** ask the user to paste a Personal Access Token, password, or private
   key into the conversation. Authentication is the registered SSH key only.
2. **Never** commit credentials, `.env` files, build output (`target/`), or
   tunnel PID/log files. Add them to `.gitignore` for this repo.
3. **Never** `git push --force` / `--force-with-lease` on `main` unless the user
   explicitly requests a history rewrite.
4. `pull` before `push`. If `Push` reports the branch is behind, stop and pull.
5. Always verify the result with `-Action Status` (expect `ahead: 0 behind: 0`)
   or by comparing `git rev-parse --short HEAD` against `git rev-parse --short origin/main`.
6. Store no proxy or key settings in the global git config; keep them repo-local
   so other projects keep working normally.
7. **Always stop the tunnel when the action is done.** The helper does this
   automatically (after success, failure, or `Status`); never leave
   `127.0.0.1:8788` listening and never ask the user to close it by hand. Only
   use `-KeepTunnel` when you are deliberately chaining raw commands.
