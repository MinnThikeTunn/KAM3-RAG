<#
.SYNOPSIS
    KAM³-RAG Google Colab CLI compute operator (Windows PowerShell 5.1 compatible).
.DESCRIPTION
    Wraps `colab` CLI commands for reproducible session provisioning, dependency installation,
    hardware/model smoke testing, file syncing, and safe teardown.
.EXAMPLE
    .\scripts\colab\colab_ops.ps1 up -Gpu T4
    .\scripts\colab\colab_ops.ps1 install
    .\scripts\colab\colab_ops.ps1 probe
    .\scripts\colab\colab_ops.ps1 status
    .\scripts\colab\colab_ops.ps1 stop
#>

param(
    [Parameter(Mandatory = $true, Position = 0)]
    [ValidateSet("up", "install", "sync-src", "sync-all", "setup-assets", "probe", "status", "stop", "pull-probe", "run-script", "pull-results")]
    [string]$Action,

    [string]$Session = "kam3_rag",
    [ValidateSet("T4", "L4", "G4", "A100", "H100", "CPU")]
    [string]$Gpu = "T4",
    [string]$HfToken = "",
    [string]$Script = "",
    [string]$ResultDir = ""
)

$ErrorActionPreference = "Stop"
$OutputEncoding = New-Object System.Text.UTF8Encoding($false)
$RepoRoot = Resolve-Path (Join-Path $PSScriptRoot "..\..")
$RemoteRoot = "/content/kam3-rag"

function Invoke-Colab {
    param([string[]]$ArgsList)
    Write-Host ">> colab $($ArgsList -join ' ')" -ForegroundColor Cyan
    & colab @ArgsList
    if ($LASTEXITCODE -ne 0) {
        throw "colab command failed with exit code $LASTEXITCODE"
    }
}

switch ($Action) {
    "up" {
        if ($Gpu -eq "CPU") {
            Invoke-Colab @("new", "-s", $Session)
        } else {
            Invoke-Colab @("new", "-s", $Session, "--gpu", $Gpu)
        }
        Invoke-Colab @("status", "-s", $Session)
    }

    "install" {
        $reqFile = Join-Path $RepoRoot "requirements-colab.txt"
        Invoke-Colab @("install", "-s", $Session, "-r", $reqFile)
        Invoke-Colab @("restart-kernel", "-s", $Session)
        $initScript = Join-Path $PSScriptRoot "init_workspace.py"
        Invoke-Colab @("exec", "-s", $Session, "-f", $initScript)
        $cfgFile = Join-Path $RepoRoot "configs\compute.yaml"
        Invoke-Colab @("upload", "-s", $Session, $cfgFile, "$RemoteRoot/configs/compute.yaml")
    }

    "probe" {
        $cfgFile = Join-Path $RepoRoot "configs\compute.yaml"
        $probeScript = Join-Path $RepoRoot "scripts\colab\probe_compute.py"
        Invoke-Colab @("upload", "-s", $Session, $cfgFile, "$RemoteRoot/configs/compute.yaml")

        $execArgs = @("exec", "-s", $Session, "--timeout", "0", "-f", $probeScript)
        if ($HfToken -ne "") {
            $execArgs += @("--env", "HF_TOKEN=$HfToken")
        }
        Invoke-Colab $execArgs

        $localOut = Join-Path $RepoRoot "results\compute_smoke_test"
        New-Item -ItemType Directory -Force -Path $localOut | Out-Null
        Invoke-Colab @("download", "-s", $Session, "$RemoteRoot/results/compute_smoke_test/environment.txt", (Join-Path $localOut "environment.txt"))
        Invoke-Colab @("download", "-s", $Session, "$RemoteRoot/results/compute_smoke_test/probe_report.json", (Join-Path $localOut "probe_report.json"))
    }

    "pull-probe" {
        $localOut = Join-Path $RepoRoot "results\compute_smoke_test"
        New-Item -ItemType Directory -Force -Path $localOut | Out-Null
        Invoke-Colab @("download", "-s", $Session, "$RemoteRoot/results/compute_smoke_test/environment.txt", (Join-Path $localOut "environment.txt"))
        Invoke-Colab @("download", "-s", $Session, "$RemoteRoot/results/compute_smoke_test/probe_report.json", (Join-Path $localOut "probe_report.json"))
    }

    "sync-src" {
        $cfgFile = Join-Path $RepoRoot "configs\compute.yaml"
        Invoke-Colab @("upload", "-s", $Session, $cfgFile, "$RemoteRoot/configs/compute.yaml")
        $pkgDir = Join-Path $RepoRoot "src\kam3_rag"
        Get-ChildItem -Path $pkgDir -Recurse -Filter "*.py" | ForEach-Object {
            $rel = $_.FullName.Substring($pkgDir.Length + 1).Replace('\', '/')
            Invoke-Colab @("upload", "-s", $Session, $_.FullName, "$RemoteRoot/src/kam3_rag/$rel")
        }
    }

    "sync-all" {
        $cfgDir = Join-Path $RepoRoot "configs"
        Get-ChildItem -Path $cfgDir -Filter "*.yaml" | ForEach-Object {
            Invoke-Colab @("upload", "-s", $Session, $_.FullName, "$RemoteRoot/configs/$($_.Name)")
        }
        $pkgDir = Join-Path $RepoRoot "src\kam3_rag"
        Get-ChildItem -Path $pkgDir -Recurse -Filter "*.py" | ForEach-Object {
            $rel = $_.FullName.Substring($pkgDir.Length + 1).Replace('\', '/')
            Invoke-Colab @("upload", "-s", $Session, $_.FullName, "$RemoteRoot/src/kam3_rag/$rel")
        }
        $pyproject = Join-Path $RepoRoot "pyproject.toml"
        Invoke-Colab @("upload", "-s", $Session, $pyproject, "$RemoteRoot/pyproject.toml")
    }

    "run-script" {
        if ($Script -eq "") { throw "Provide -Script <path>" }
        $scriptPath = if ([System.IO.Path]::IsPathRooted($Script)) { $Script } else { Join-Path $RepoRoot $Script }
        $execArgs = @("exec", "-s", $Session, "--timeout", "0", "-f", $scriptPath)
        if ($HfToken -ne "") {
            $execArgs += @("--env", "HF_TOKEN=$HfToken")
        }
        Invoke-Colab $execArgs
    }

    "pull-results" {
        if ($ResultDir -eq "") { throw "Provide -ResultDir <name>" }
        $tarRemote = "/tmp/$ResultDir.tar.gz"
        $tarLocal = Join-Path $RepoRoot "results\$ResultDir.tar.gz"
        $tmpPy = [System.IO.Path]::Combine([System.IO.Path]::GetTempPath(), "kamrag_tar_$ResultDir.py")
        $pyCode = "import tarfile`nt=tarfile.open('$tarRemote','w:gz')`nt.add('$RemoteRoot/results/$ResultDir', arcname='$ResultDir')`nt.close()`nprint('tarred $ResultDir')"
        [System.IO.File]::WriteAllText($tmpPy, $pyCode, (New-Object System.Text.UTF8Encoding($false)))
        try {
            Invoke-Colab @("exec", "-s", $Session, "-f", $tmpPy)
        } finally {
            if (Test-Path $tmpPy) { Remove-Item $tmpPy -Force }
        }
        Invoke-Colab @("download", "-s", $Session, $tarRemote, $tarLocal)
        & tar -xzf $tarLocal -C (Join-Path $RepoRoot "results")
        if ($LASTEXITCODE -ne 0) { throw "Failed to extract $tarLocal" }
        Remove-Item $tarLocal -Force
    }

    "setup-assets" {
        $cfgFile = Join-Path $RepoRoot "configs\compute.yaml"
        Invoke-Colab @("upload", "-s", $Session, $cfgFile, "$RemoteRoot/configs/compute.yaml")
        $pkgDir = Join-Path $RepoRoot "src\kam3_rag"
        Get-ChildItem -Path $pkgDir -Recurse -Filter "*.py" | ForEach-Object {
            $rel = $_.FullName.Substring($pkgDir.Length + 1).Replace('\', '/')
            Invoke-Colab @("upload", "-s", $Session, $_.FullName, "$RemoteRoot/src/kam3_rag/$rel")
        }
        $pyproject = Join-Path $RepoRoot "pyproject.toml"
        Invoke-Colab @("upload", "-s", $Session, $pyproject, "$RemoteRoot/pyproject.toml")

        $execArgs = @("exec", "-s", $Session, "--timeout", "0", "-c", "cd $RemoteRoot && pip install -e . --no-deps && kam3-rag setup --dataset all --seed 42")
        if ($HfToken -ne "") {
            $execArgs += @("--env", "HF_TOKEN=$HfToken")
        }
        Invoke-Colab $execArgs

        $localIdsHotpot = Join-Path $RepoRoot "data\manifests\hotpotqa"
        $localIds2Wiki = Join-Path $RepoRoot "data\manifests\2wikimultihopqa"
        New-Item -ItemType Directory -Force -Path $localIdsHotpot, $localIds2Wiki | Out-Null

        Invoke-Colab @("download", "-s", $Session, "$RemoteRoot/data/processed/hotpotqa/sample_ids.json", (Join-Path $localIdsHotpot "sample_ids.json"))
        Invoke-Colab @("download", "-s", $Session, "$RemoteRoot/data/processed/2wikimultihopqa/sample_ids.json", (Join-Path $localIds2Wiki "sample_ids.json"))
    }

    "status" {
        Invoke-Colab @("sessions")
        & colab status -s $Session
        Invoke-Colab @("usage")
    }

    "stop" {
        Invoke-Colab @("stop", "-s", $Session)
    }
}
