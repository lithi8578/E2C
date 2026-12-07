<#
.SYNOPSIS
    在 Google Colab T4 上背景執行 E2C Phase 4 多模型評比，並在本機即時顯示進度。

.DESCRIPTION
    遠端以 nohup 背景執行 run_phase4_colab.sh，輸出寫進 /content/E2C/run.log；
    本腳本每隔幾秒抓一次新增的 log 行印出來，跑完自動下載結果。
    因為遠端是背景執行，`colab exec` 不會再遇到「30 秒沒有輸出就逾時」的問題。

    想在另一個分頁看即時輸出（真正的即時串流）：
        colab ssh -s e2c
        tail -f /content/E2C/run.log        # 看評比進度
        watch -n 2 nvidia-smi               # 看 GPU 使用量

.EXAMPLE
    # 先煙霧測試：只跑 20 句、不單獨跑 partB，跑完保留 session
    .\scripts\run_phase4_colab.ps1 -Limit 20 -SkipPartB -KeepSession

    # 正式跑全量（開新 T4，跑完自動關機）
    .\scripts\run_phase4_colab.ps1

    # 重用剛剛保留的 session
    .\scripts\run_phase4_colab.ps1 -ReuseSession
#>
[CmdletBinding()]
param(
    [string]$Session = "e2c",
    [string]$Gpu = "T4",
    [switch]$ReuseSession,
    [switch]$KeepSession,
    [int]$Limit = 0,
    [switch]$SkipPartB,
    [int]$PollSeconds = 15,
    [int]$MaxHours = 3
)

$ErrorActionPreference = "Stop"
[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false)

$ProjectRoot = Split-Path -Parent $PSScriptRoot
Set-Location $ProjectRoot
$SessionArgs = @("-s", $Session)
$RemoteDir = "/content/E2C"

Write-Host "=== E2C Phase 4 Colab ($Gpu) 背景執行腳本 ===" -ForegroundColor Cyan
Write-Host "專案目錄: $ProjectRoot   session: $Session   Limit: $Limit   SkipPartB: $SkipPartB"

# 1. Check `uv` and `colab` CLI
$uvCmd = Get-Command uv -ErrorAction SilentlyContinue
if (-not $uvCmd -and (Test-Path "$env:USERPROFILE\.local\bin\uv.exe")) {
    $env:Path = "$env:USERPROFILE\.local\bin;$env:Path"
    $uvCmd = Get-Command uv -ErrorAction SilentlyContinue
}
$colabCmd = Get-Command colab -ErrorAction SilentlyContinue
if (-not $colabCmd) {
    if ($uvCmd) {
        Write-Host ">>> 未找到 colab 指令，使用 uv 安裝 google-colab-cli ..." -ForegroundColor Yellow
        & uv tool install google-colab-cli
        if ($LASTEXITCODE -ne 0) { throw "uv tool install google-colab-cli 失敗" }
        $env:Path = "$env:USERPROFILE\.local\bin;$env:Path"
        $colabCmd = Get-Command colab -ErrorAction SilentlyContinue
    }
    if (-not $colabCmd) { throw "找不到 colab 指令。請先執行：uv tool install google-colab-cli" }
}

# 2. Pack e2c/, scripts/, data/dev.jsonl, data/partB/dev.jsonl（POSIX 路徑、.sh 轉 LF）
$ZipPath = Join-Path $ProjectRoot "e2c_colab.zip"
Write-Host ">>> 打包專案與 dev 資料集（不含模型與 test.jsonl）-> $ZipPath" -ForegroundColor Cyan
$PackPy = @'
import sys, zipfile
from pathlib import Path

root = Path(sys.argv[1])
zip_path = Path(sys.argv[2])
include_dirs = ["e2c", "scripts"]
include_files = ["data/dev.jsonl", "data/partB/dev.jsonl"]
count = 0
with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
    for d in include_dirs:
        base = root / d
        if not base.exists():
            continue
        for p in sorted(base.rglob("*")):
            if not p.is_file() or "__pycache__" in p.parts or p.suffix in {".pyc", ".ps1"}:
                continue
            data = p.read_bytes()
            if p.suffix == ".sh":
                data = data.replace(b"\r\n", b"\n")
            zf.writestr(p.relative_to(root).as_posix(), data)
            count += 1
    for rel in include_files:
        p = root / rel
        if p.exists():
            zf.write(p, arcname=Path(rel).as_posix())
            count += 1
print(f"Packed {count} files ({zip_path.stat().st_size / 1024.0:.1f} KB) -> {zip_path.name}")
'@
if ($uvCmd) { $PackPy | & uv run --no-project python - $ProjectRoot $ZipPath }
else        { $PackPy | & py - $ProjectRoot $ZipPath }
if ($LASTEXITCODE -ne 0) { throw "打包 e2c_colab.zip 失敗" }

# 執行一段遠端 bash，回傳輸出字串陣列（過濾掉 colab CLI 自己的提示行）
function Invoke-Remote([string]$Bash, [int]$Timeout = 120) {
    $code = "%%bash`n" + $Bash
    $prev = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try {
        $out = $code | & colab exec @SessionArgs --timeout $Timeout 2>&1 | ForEach-Object { "$_" }
        $script:RemoteExit = $LASTEXITCODE
    } finally {
        $ErrorActionPreference = $prev
    }
    return @($out | Where-Object { $_ -notmatch '^\[colab\]' })
}

# 3. Provision Colab GPU session (unless -ReuseSession)
if (-not $ReuseSession) {
    Write-Host ">>> 開啟 Colab $Gpu 遠端執行階段 (session=$Session)..." -ForegroundColor Cyan
    & colab new @SessionArgs --gpu $Gpu
    if ($LASTEXITCODE -ne 0) { throw "colab new 失敗（可能是免費 T4 額度暫時滿載或尚未登入）" }
} else {
    Write-Host ">>> 重用既有 Colab 執行階段：$Session" -ForegroundColor Yellow
}

$ResultsDir = Join-Path $ProjectRoot "results"
New-Item -ItemType Directory -Force -Path $ResultsDir | Out-Null
$CacheDir = Join-Path $ProjectRoot "cache"
$CachePath = Join-Path $CacheDir "llama_cpp_cuda.tgz"
$Succeeded = $false

try {
    # 4. Upload zip
    Write-Host ">>> 上傳 e2c_colab.zip 至遠端 /content/e2c_colab.zip ..." -ForegroundColor Cyan
    & colab upload @SessionArgs $ZipPath "/content/e2c_colab.zip"
    if ($LASTEXITCODE -ne 0) { throw "colab upload 失敗" }

    # 若本機有上次編好的 CUDA 版 llama-cpp-python，一併上傳，遠端就不用再編譯
    if (Test-Path $CachePath) {
        Write-Host ">>> 上傳編譯快取 $CachePath（免重新編譯）..." -ForegroundColor Cyan
        & colab upload @SessionArgs $CachePath "/content/llama_cpp_cuda.tgz"
        if ($LASTEXITCODE -ne 0) { Write-Warning "上傳編譯快取失敗，遠端會改成現場編譯" }
    }

    # 5. 以背景方式啟動 run_phase4_colab.sh（立刻返回，不受 exec 逾時影響）
    $RunPartB = if ($SkipPartB) { "0" } else { "1" }
    $Launch = @'
set -e
mkdir -p __DIR__
unzip -oq /content/e2c_colab.zip -d __DIR__
cd __DIR__
rm -f run.log run.done
LIMIT=__LIMIT__ RUN_PARTB=__PARTB__ setsid nohup bash -c 'bash scripts/run_phase4_colab.sh; echo $? > __DIR__/run.done' > run.log 2>&1 < /dev/null &
echo "LAUNCHED pid=$!"
'@
    $Launch = $Launch.Replace("__DIR__", $RemoteDir).Replace("__LIMIT__", "$Limit").Replace("__PARTB__", $RunPartB)
    $launchOut = Invoke-Remote $Launch 120
    $launchOut | ForEach-Object { Write-Host $_ }
    if (-not ($launchOut -match "LAUNCHED")) { throw "遠端背景啟動失敗" }

    Write-Host ""
    Write-Host "=== 已在 Colab 背景啟動。想看真正即時的輸出，開另一個 pwsh 分頁執行：===" -ForegroundColor Green
    Write-Host "    colab ssh -s $Session"
    Write-Host "    tail -f $RemoteDir/run.log        # 評比進度"
    Write-Host "    watch -n 2 nvidia-smi             # GPU 使用量"
    Write-Host "（本分頁每 $PollSeconds 秒同步一次 log；按 Ctrl+C 會連同遠端工作一起關閉，除非加了 -KeepSession）" -ForegroundColor DarkGray
    Write-Host ""

    # 6. 輪詢 log 直到 run.done 出現
    $offset = 1
    $failures = 0
    $deadline = (Get-Date).AddHours($MaxHours)
    $exitCode = $null
    while ((Get-Date) -lt $deadline) {
        Start-Sleep -Seconds $PollSeconds
        $poll = @'
f=__DIR__/run.log
n=$(wc -l < "$f" 2>/dev/null || echo 0)
if [ "$n" -ge __OFF__ ]; then sed -n "__OFF__,${n}p" "$f"; fi
echo "__LINES__ $n"
if [ -f __DIR__/run.done ]; then echo "__DONE__ $(cat __DIR__/run.done)"; fi
'@
        $poll = $poll.Replace("__DIR__", $RemoteDir).Replace("__OFF__", "$offset")
        $lines = Invoke-Remote $poll 60
        if ($script:RemoteExit -ne 0 -or -not ($lines -match '^__LINES__')) {
            $failures++
            Write-Warning "同步 log 失敗（第 $failures 次），稍後重試..."
            if ($failures -ge 10) { throw "連續 10 次無法連上遠端，停止輪詢" }
            continue
        }
        $failures = 0
        foreach ($l in $lines) {
            if ($l -match '^__LINES__ (\d+)') { $offset = [int]$Matches[1] + 1 }
            elseif ($l -match '^__DONE__ (\d+)') { $exitCode = [int]$Matches[1] }
            else { Write-Host $l }
        }
        if ($null -ne $exitCode) { break }
    }
    if ($null -eq $exitCode) { throw "超過 $MaxHours 小時仍未完成" }

    # 7. 下載 log、編譯快取（若這次有現場編譯）與結果
    & colab download @SessionArgs "$RemoteDir/run.log" (Join-Path $ResultsDir "phase4_run.log")
    if (-not (Test-Path $CachePath)) {
        New-Item -ItemType Directory -Force -Path $CacheDir | Out-Null
        $prev = $ErrorActionPreference; $ErrorActionPreference = "Continue"
        & colab download @SessionArgs "$RemoteDir/llama_cpp_cuda.tgz" $CachePath 2>&1 | Out-Null
        $ErrorActionPreference = $prev
        if (Test-Path $CachePath) { Write-Host ">>> 已存下編譯快取：$CachePath（下次免編譯）" -ForegroundColor Green }
    }
    if ($exitCode -ne 0) {
        throw "遠端 run_phase4_colab.sh 失敗（exit $exitCode），完整紀錄已下載到 results/phase4_run.log"
    }
    Write-Host ">>> 下載評比結果回本地 results/ ..." -ForegroundColor Cyan
    & colab download @SessionArgs "$RemoteDir/results/phase4_dev_leaderboard.json" (Join-Path $ResultsDir "phase4_dev_leaderboard.json")
    if ($LASTEXITCODE -ne 0) { Write-Warning "下載 phase4_dev_leaderboard.json 失敗" }
    if (-not $SkipPartB) {
        & colab download @SessionArgs "$RemoteDir/results/phase4_partb_dev_leaderboard.json" (Join-Path $ResultsDir "phase4_partb_dev_leaderboard.json")
        if ($LASTEXITCODE -ne 0) { Write-Warning "下載 phase4_partb_dev_leaderboard.json 失敗" }
    }
    $Succeeded = $true
    Write-Host "`n=== Phase 4 完成！報告已存至 $ResultsDir ===" -ForegroundColor Green
}
finally {
    if (-not $KeepSession) {
        Write-Host ">>> 關閉 Colab 遠端執行階段以節省 GPU 額度..." -ForegroundColor Yellow
        & colab stop $Session
    } else {
        Write-Host ">>> 已保留遠端執行階段 '$Session'。用完記得：colab stop $Session" -ForegroundColor Yellow
        if (-not $Succeeded) {
            Write-Host "    遠端工作可能仍在跑，可再執行：colab ssh -s $Session  然後  tail -f $RemoteDir/run.log"
        }
    }
}
