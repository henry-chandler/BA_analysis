param(
  [Parameter(Mandatory=$true)][string]$Exe,
  [Parameter(Mandatory=$true)][string]$Xml,
  [Parameter(Mandatory=$true)][string]$Out,
  [Parameter(Mandatory=$true)][string]$Err
)

# Force XML to be one argv token (handles spaces/long paths)
$arg = '"' + $Xml + '"'

$p = Start-Process -FilePath $Exe `
                   -ArgumentList $arg `
                   -RedirectStandardOutput $Out `
                   -RedirectStandardError  $Err `
                   -WindowStyle Hidden `
                   -PassThru

[Console]::Out.WriteLine($p.Id)
