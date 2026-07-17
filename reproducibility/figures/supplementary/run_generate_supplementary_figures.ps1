$ErrorActionPreference = "Stop"
Set-Location -LiteralPath $PSScriptRoot
python generate_supplementary_figures.py
