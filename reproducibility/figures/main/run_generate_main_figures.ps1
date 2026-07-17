$ErrorActionPreference = "Stop"
Set-Location -LiteralPath $PSScriptRoot
python generate_main_figures.py
