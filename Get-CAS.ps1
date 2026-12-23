# Character Art Studio one-step download: fetches the release parts, verifies them, rebuilds the installer and runs it.
#   powershell -ExecutionPolicy Bypass -File .\Get-CAS.ps1
param([string]$Dir = "$PWD\CharacterArtStudio-Setup", [string]$Tag = "v3.1")
$ErrorActionPreference = 'Stop'
$base = "https://github.com/unaveragetech/character-art-studio-promo/releases/download/$Tag"
New-Item -ItemType Directory -Force $Dir | Out-Null
function Get-File($name) { & curl.exe -L --fail --retry 5 -C - -o (Join-Path $Dir $name) "$base/$name"; if ($LASTEXITCODE -ne 0 -and $LASTEXITCODE -ne 33) { throw "download failed: $name" } }
Invoke-WebRequest "$base/SHA256SUMS.txt" -OutFile "$Dir\SHA256SUMS.txt" -UseBasicParsing
$sums = Get-Content "$Dir\SHA256SUMS.txt" | ForEach-Object { $h, $n = $_ -split '\s+', 2; [pscustomobject]@{ Hash = $h; Name = $n.Trim() } }
foreach ($f in $sums) {
  $p = Join-Path $Dir $f.Name
  if ((Test-Path $p) -and (Get-FileHash $p).Hash -eq $f.Hash) { continue }
  Write-Host "Downloading $($f.Name)"; Get-File $f.Name
  if ((Get-FileHash $p).Hash -ne $f.Hash) { Remove-Item $p; throw "checksum mismatch for $($f.Name); run the script again" }
}
$pak = Join-Path $Dir 'CharacterArtStudio.pak'
Write-Host 'Joining parts...'
$out = [IO.File]::Create($pak)
try { foreach ($f in ($sums | Where-Object Name -like '*.pak.*' | Sort-Object Name)) { $in = [IO.File]::OpenRead((Join-Path $Dir $f.Name)); try { $in.CopyTo($out, 8MB) } finally { $in.Dispose() } } }
finally { $out.Dispose() }
$sums | Where-Object Name -like '*.pak.*' | ForEach-Object { Remove-Item (Join-Path $Dir $_.Name) }
Start-Process (Join-Path $Dir 'CharacterArtStudio.exe')
