# Exercise the production dependency walker with a controlled dumpbin graph.
# The DLLs are fixture bytes; native Windows import/launch remains a CI gate.
$ErrorActionPreference = 'Stop'
$fixture = Join-Path ([IO.Path]::GetTempPath()) ("pack windows " + [guid]::NewGuid())
$oldSystemRoot = $env:SystemRoot
try {
    $source = Join-Path $fixture 'source'
    $output = Join-Path $fixture 'output'
    $env:SystemRoot = Join-Path $fixture 'Windows'
    $system = Join-Path $env:SystemRoot 'System32'
    $vendor = Join-Path $fixture 'Windows Vendor'
    New-Item -ItemType Directory -Force -Path $source, $system, $vendor | Out-Null
    foreach ($name in @('app.exe', 'ggml-cpu-x64.dll')) {
        Set-Content -LiteralPath (Join-Path $source $name) -Value $name
    }
    foreach ($name in @('KERNEL32.dll', 'OS-child.dll', 'MSVCP140.dll', 'VCRUNTIME140_1.dll')) {
        Set-Content -LiteralPath (Join-Path $system $name) -Value $name
    }
    $pathOnly = Join-Path $system 'path-only'
    New-Item -ItemType Directory -Path $pathOnly | Out-Null
    Set-Content -LiteralPath (Join-Path $pathOnly 'SHELL32.dll') -Value 'SHELL32.dll'
    foreach ($name in @('vendor.dll', 'vendor-child.dll', 'cudart64_12.dll')) {
        Set-Content -LiteralPath (Join-Path $vendor $name) -Value $name
    }
    function Invoke-DumpbinFixture {
        param($Option, $FilePath)
        switch ([IO.Path]::GetFileName($FilePath)) {
            'app.exe' { 'KERNEL32.dll'; 'SHELL32.dll'; 'vendor.dll'; 'MSVCP140.dll'; 'VCRUNTIME140_1.dll' }
            'vendor.dll' { 'vendor-child.dll' }
            'KERNEL32.dll' { 'OS-child.dll' }
        }
    }
    function Get-Command {
        param($Name, $ErrorAction)
        if ($Name -eq 'dumpbin') {
            return [pscustomobject]@{Source = 'Invoke-DumpbinFixture'}
        }
        if ($Name -eq 'SHELL32.dll') {
            # Exercise the PATH fallback, not just explicit search directories.
            return [pscustomobject]@{Source = (Join-Path $pathOnly $Name)}
        }
        return $null
    }
    # Resolve system imports through both an explicit search and PATH, while a
    # similarly named vendor directory remains outside the Windows boundary.
    & (Join-Path $PSScriptRoot 'pack_windows.ps1') -SourceFolder $source -OutputFolder $output `
        -DependencySearchPaths @($system, $vendor) -Recursive
    foreach ($name in @('KERNEL32.dll', 'SHELL32.dll', 'OS-child.dll')) {
        if (Test-Path (Join-Path $output $name)) { throw "Bundled target-OS DLL: $name" }
    }
    if (-not (Test-Path (Join-Path $system 'KERNEL32.dll')) -or
        -not (Test-Path (Join-Path $pathOnly 'SHELL32.dll'))) { throw 'Deleted source OS DLLs' }
    foreach ($name in @('vendor.dll', 'vendor-child.dll', 'MSVCP140.dll', 'VCRUNTIME140_1.dll', 'ggml-cpu-x64.dll', 'cudart64_12.dll')) {
        if ((Get-Content (Join-Path $output $name)).Trim() -ne $name) { throw "Missing runtime: $name" }
    }
    Write-Host 'Windows dependency packaging contracts passed'
} finally {
    $env:SystemRoot = $oldSystemRoot
    Remove-Item -LiteralPath $fixture -Recurse -Force -ErrorAction SilentlyContinue
}
