#Requires -Version 5.1
<#
.SYNOPSIS
    Configures local Git hook protection and (when repository is Public or on GitHub Pro)
    applies GitHub server-side Repository Rulesets protecting 'main' and 'dev'.
#>
param(
    [string]$Repo = "wehhew/moonbit-corpus",
    [switch]$LocalOnly
)

$ErrorActionPreference = "Stop"

Write-Host "[1/2] Activating local Git pre-push hook (.githooks)..." -ForegroundColor Cyan
git config core.hooksPath .githooks
if ($LASTEXITCODE -ne 0) { throw "Failed to set core.hooksPath" }
Write-Host "  -> Local pre-push protection active for 'main' and 'dev'." -ForegroundColor Green

if ($LocalOnly) {
    Write-Host "[2/2] Skipped server-side GitHub Ruleset (--LocalOnly specified)." -ForegroundColor Yellow
    exit 0
}

Write-Host "[2/2] Applying GitHub Repository Ruleset for 'main' and 'dev' on $Repo..." -ForegroundColor Cyan

$rulesetPayload = @{
    name = "protect-main-and-dev"
    target = "branch"
    enforcement = "active"
    conditions = @{
        ref_name = @{
            include = @("refs/heads/main", "refs/heads/dev")
            exclude = @()
        }
    }
    rules = @(
        @{ type = "deletion" },
        @{ type = "non_fast_forward" },
        @{
            type = "pull_request"
            parameters = @{
                dismiss_stale_reviews_on_push = $false
                require_code_owner_review = $false
                require_last_push_approval = $false
                required_approving_review_count = 0
                required_review_thread_resolution = $true
            }
        }
    )
} | ConvertTo-Json -Depth 10

$tmpFile = [System.IO.Path]::GetTempFileName()
try {
    [System.IO.File]::WriteAllText($tmpFile, $rulesetPayload, (New-Object System.Text.UTF8Encoding($false)))
    $prevPref = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    $output = gh api --method POST "repos/$Repo/rulesets" --input $tmpFile 2>&1
    $rc = $LASTEXITCODE
    $ErrorActionPreference = $prevPref

    if ($rc -eq 0) {
        Write-Host "  -> GitHub server-side Ruleset 'protect-main-and-dev' enabled successfully!" -ForegroundColor Green
    } else {
        $msg = ($output | Out-String)
        if ($msg -match "Upgrade to GitHub Pro or make this repository public") {
            Write-Host "  -> Notice: Repository '$Repo' is currently Private on GitHub Free (HTTP 403)." -ForegroundColor Yellow
            Write-Host "     Local .githooks/pre-push is ACTIVE. Re-run this script after switching '$Repo' to Public or upgrading to Pro." -ForegroundColor Yellow
        } else {
            throw "gh api failed (exit $rc): $msg"
        }
    }
} finally {
    Remove-Item -Force $tmpFile -ErrorAction SilentlyContinue
}
