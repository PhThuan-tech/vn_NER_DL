# Run the BiLSTM-CRF experiments one after another (PowerShell). ASCII only on purpose (PowerShell 5.1 + UTF-8 issues).
#
# Run from the REPO ROOT with the .venv activated. Add -DryRun first to only PRINT the commands.
#
#   Stage 1: compare 4 configs x 3 seeds = 12 runs (~55 min on GPU)
#            word / syllable, each with and without PhoW2V
#   Stage 2: on the config you picked (by mean val F1): the full model again ("baseline") plus the ablations --no-char
#            and --no-crf, x 3 seeds = up to 9 runs. Use -Variants to choose, e.g. -Variants baseline,no-char
#   Stage 3: score TEST once, from the saved best checkpoints of the config you picked (3 evaluations, ~1 min)
#
# Examples:
#   powershell -ExecutionPolicy Bypass -File scripts\run_bilstm_grid.ps1 -Stage 1 -DryRun
#   powershell -ExecutionPolicy Bypass -File scripts\run_bilstm_grid.ps1 -Stage 1 -Wandb
#   powershell -ExecutionPolicy Bypass -File scripts\run_bilstm_grid.ps1 -Stage 2 -Level word -Wandb
#   powershell -ExecutionPolicy Bypass -File scripts\run_bilstm_grid.ps1 -Stage 2 -Level syllable -Variants baseline -Wandb
#   powershell -ExecutionPolicy Bypass -File scripts\run_bilstm_grid.ps1 -Stage 3 -Level word -PhoW2V
#
# Stage 1 and 2 never touch the test set. Only stage 3 does, and evaluate.py refuses to score a run's test twice.
param(
    [ValidateSet(1, 2, 3)][int]$Stage = 1,
    [int[]]$Seeds = @(42, 43, 44),
    [ValidateSet("word", "syllable")][string]$Level = "word",   # used by stage 2 and 3
    [switch]$PhoW2V,                                            # used by stage 2 and 3: the picked config uses PhoW2V
    [ValidateSet("baseline", "no-char", "no-crf")][string[]]$Variants = @("baseline", "no-char", "no-crf"),   # stage 2 only
    [switch]$Wandb,                                             # log runs to W&B (needs WANDB_API_KEY in .env)
    [switch]$DryRun                                             # only print the commands
)

$ErrorActionPreference = "Stop"

# PhoW2V file for each token level (download: bash scripts/download_phow2v.sh)
$Emb = @{
    "word"     = "data/embeddings/word2vec_vi_words_100dims.zip"
    "syllable" = "data/embeddings/word2vec_vi_syllables_100dims.zip"
}

function Invoke-Step([string[]]$ModuleArgs) {
    Write-Host ""
    Write-Host ">> python -m $($ModuleArgs -join ' ')" -ForegroundColor Cyan
    if ($DryRun) { return }
    & python -X utf8 -m @ModuleArgs
    if ($LASTEXITCODE -ne 0) { throw "Command failed (exit code $LASTEXITCODE). Stopping." }
}

function Train-Args([string]$Lvl, [int]$Seed, [bool]$UseW2V, [string[]]$Extra) {
    $a = @("src.bilstm_crf.train", "--level", $Lvl, "--seed", $Seed)
    if ($UseW2V) { $a += @("--pretrained-emb", $Emb[$Lvl]) }
    $a += $Extra
    if ($Wandb) { $a += "--wandb" }
    return , $a
}

if ($Stage -eq 1) {
    foreach ($lvl in @("word", "syllable")) {
        foreach ($w2v in @($false, $true)) {
            foreach ($seed in $Seeds) {
                Invoke-Step (Train-Args $lvl $seed $w2v @())
            }
        }
    }
}
elseif ($Stage -eq 2) {
    # "baseline" = the full model (no flag). Re-running it here keeps the comparison fair: same code, same epoch cap, same logging.
    $flags = @{ "baseline" = @(); "no-char" = @("--no-char"); "no-crf" = @("--no-crf") }
    foreach ($v in $Variants) {
        foreach ($seed in $Seeds) {
            Invoke-Step (Train-Args $Level $seed $PhoW2V.IsPresent $flags[$v])
        }
    }
}
else {
    # Run names must match what train.py generates: bilstm-crf-<level>[-w2v]-seed<seed>
    $variant = ""
    if ($PhoW2V) { $variant = "-w2v" }
    foreach ($seed in $Seeds) {
        Invoke-Step @("src.bilstm_crf.evaluate", "--run", "bilstm-crf-$Level$variant-seed$seed", "--split", "test")
    }
}

Write-Host ""
Write-Host "Done." -ForegroundColor Green
