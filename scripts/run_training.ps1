# Runs the current training in this window, then restarts OneDrive if it was stopped.
#
# Start it by double-clicking start_training.bat in the project folder, or with:
#   powershell -NoExit -ExecutionPolicy Bypass -File D:\Projects\yolo-human-detection\scripts\run_training.ps1
#
# Closing this window stops training. Starting it again continues from the last finished epoch.
#
# Current run: our drone model keeps learning, now from drone photos AND ground-level photos (COCO),
# so it finds people from above and from the ground.
# It finished on 2026-11-03 (all 25 epochs) and became models\yolo26n_person_v2.pt.
# To train again, change $runName to a new name first; otherwise it tries to continue the finished run.
# (The first run, yolo26n_960, trained on drone photos only. It became models\yolo26n_drone_person.pt.)

$runName = 'yolo26n_mixed_960'
$newRunArgs = @(
    '--model', 'models\yolo26n_drone_person.pt',
    '--data', 'configs\mixed_person.yaml',
    '--epochs', '25',
    '--patience', '8',
    '--name', $runName
)

$project = Split-Path -Parent $PSScriptRoot
Set-Location $project
$Host.UI.RawUI.WindowTitle = 'YOLO training - do not close'

Write-Host ''
Write-Host "Training: $runName (drone + ground-level photos, 960 px, up to 25 epochs)." -ForegroundColor Cyan
Write-Host 'This takes about 5 hours. Keep the laptop plugged in with the lid open.' -ForegroundColor Cyan
Write-Host 'Closing this window stops training (starting again continues where it stopped).' -ForegroundColor Yellow
Write-Host ''

$last = Join-Path $project "runs\train\$runName\weights\last.pt"
if (Test-Path $last) {
    Write-Host 'Found a saved run, continuing from the last finished epoch.' -ForegroundColor Cyan
    & "$project\.venv\Scripts\python.exe" -I scripts\train.py --resume $last
} else {
    & "$project\.venv\Scripts\python.exe" -I scripts\train.py @newRunArgs
}
$code = $LASTEXITCODE

# OneDrive may have been shut down to free memory for training; start it again.
$oneDrive = Join-Path $env:LOCALAPPDATA 'Microsoft\OneDrive\OneDrive.exe'
if ((Test-Path $oneDrive) -and -not (Get-Process OneDrive -ErrorAction SilentlyContinue)) {
    Start-Process $oneDrive -ArgumentList '/background'
    Write-Host 'OneDrive restarted.'
}

Write-Host ''
if ($code -eq 0) {
    Write-Host 'Training finished. You can close this window.' -ForegroundColor Green
} else {
    Write-Host "Training stopped with an error (code $code). Scroll up to see why." -ForegroundColor Red
}
