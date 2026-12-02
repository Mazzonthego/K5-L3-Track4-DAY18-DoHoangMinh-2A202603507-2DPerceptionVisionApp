# Chup anh app Streamlit (che do demo) bang Edge headless.
# Dung sau khi da khoi dong Streamlit trong WSL (scripts/35_errors_app.sh).
$ErrorActionPreference = "Stop"
$LAB = "E:\Vinuni\TRACK-04\K5-L3-Track4-DAY18-DoHoangMinh-2A202603507-2DPerceptionVisionApp"
$edge = "C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
if (-not (Test-Path $edge)) { $edge = "C:\Program Files\Google\Chrome\Application\chrome.exe" }
$out = Join-Path $LAB "docs\demo\demo-app.png"
$tmp = "C:\Users\LENOVO\AppData\Local\Temp\opencode\edge-profile"
New-Item -ItemType Directory -Force -Path $tmp | Out-Null

& $edge --headless=new --disable-gpu --hide-scrollbars --no-first-run `
  --user-data-dir="$tmp" --window-size=1600,1500 --virtual-time-budget=20000 `
  --screenshot="$out" "http://localhost:8501/?demo=1" 2>&1 | Out-Null

if (Test-Path $out) {
  $f = Get-Item $out
  Write-Output "OK $($f.FullName) $($f.Length) bytes"
} else {
  Write-Output "FAIL: khong tao duoc $out"
}
