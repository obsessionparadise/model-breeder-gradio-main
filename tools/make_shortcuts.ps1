<#
  Model Breeder - creates shortcuts that carry the icons.
  (A .bat file cannot hold an icon of its own - Windows only allows icons on shortcuts.)

  Run by the launcher after the first install, or by hand:
    powershell -ExecutionPolicy Bypass -File tools\make_shortcuts.ps1 -Root . [-Desktop]
  Shortcuts are placed in the Model Breeder folder; -Desktop also puts the main one on the Desktop.
  Nothing outside those two places is touched.
#>
param(
    [Parameter(Mandatory = $true)][string]$Root,
    [switch]$Desktop
)
$ErrorActionPreference = 'Stop'
$Root = (Resolve-Path -LiteralPath $Root).Path
$assets = Join-Path $Root 'assets'
$shell = New-Object -ComObject WScript.Shell

function New-Link($folder, $name, $target, $arguments, $icon, $description) {
    $path = Join-Path $folder ($name + '.lnk')
    $lnk = $shell.CreateShortcut($path)
    $lnk.TargetPath = $target
    $lnk.Arguments = $arguments
    $lnk.WorkingDirectory = $Root
    $lnk.Description = $description
    $iconFile = Join-Path $assets $icon
    if (Test-Path -LiteralPath $iconFile) { $lnk.IconLocation = $iconFile + ',0' }
    $lnk.Save()
    Write-Host ("Created: " + $path)
}

$cmd = Join-Path $env:SystemRoot 'System32\cmd.exe'
$main  = '/c ""' + (Join-Path $Root 'webui.bat') + '""'
$check = '/c ""' + (Join-Path $Root 'check-system.bat') + '""'

New-Link $Root 'Model Breeder' $cmd $main 'model-breeder.ico' 'Start Model Breeder'
New-Link $Root 'Check System' $cmd $check 'check-system.ico' 'Check that this PC is ready for Model Breeder'
$user = Join-Path $Root 'webui-user.bat'
if (Test-Path -LiteralPath $user) {
    New-Link $Root 'Launch Settings' (Join-Path $env:SystemRoot 'System32\notepad.exe') ('"' + $user + '"') 'settings.ico' 'Edit webui-user.bat (start-up options)'
}
if ($Desktop) {
    New-Link ([Environment]::GetFolderPath('Desktop')) 'Model Breeder' $cmd $main 'model-breeder.ico' 'Start Model Breeder'
}
