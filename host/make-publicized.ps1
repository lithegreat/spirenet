# Regenerates host\publicized\sts2.dll (compile-time reference only) from the pinned host\game\sts2.dll.
$ErrorActionPreference = 'Stop'
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
dotnet run --project "$here\tools\Publicizer\Publicizer.csproj" -c Release -- `
  "$here\game\sts2.dll" "$here\publicized\sts2.dll" `
  --expect-sha256 395dc11003ea6abed934d9ce13cec62c151715b30399a0d7805978a4e3bdbbf0
if ($LASTEXITCODE -ne 0) { throw "Publicizer failed with exit code $LASTEXITCODE" }
