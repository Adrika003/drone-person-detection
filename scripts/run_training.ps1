# Runs the current training in this window, then restarts OneDrive if it was stopped.
#
# Start it by double-clicking start_training.bat in the project folder, or with:
#   powershell -NoExit -ExecutionPolicy Bypass -File D:\Projects\yolo-human-detection\scripts\run_training.ps1
#
# Closing this window stops training. Starting it again continues from the last finished epoch.
#
# Current run: v3. It starts from our v2 model and trains twice as long (50 epochs) on the same drone and
# ground-level photos. About a quarter of the training photos are shown in black-and-white, because the drone
# footage may be black-and-white. When it finishes, compare it with v2 before using it.
# To train again, change $runName to a new name first; otherwise it tries to continue the finished run.
# Earlier runs: yolo26n_960 (drone photos only) became models\yolo26n_drone_person.pt (v1);
# yolo26n_mixed_960 (drone + ground-level, 25 epochs) became models\yolo26n_person_v2.pt (v2).

$runName = 'yolo26n_v3_960'
$gray = '0.25'
$newRunArgs = @(
    '--model', 'models\yolo26n_person_v2.pt',
    '--data', 'configs\mixed_person.yaml',
    '--epochs', '50',
    '--patience', '15',
    '--gray', $gray,
    '--name', $runName
)

$project = Split-Path -Parent $PSScriptRoot
Set-Location $project
$Host.UI.RawUI.WindowTitle = 'YOLO training - do not close'

Write-Host ''
Write-Host "Training: $runName (drone + ground-level photos, some in black-and-white, 960 px, up to 50 epochs)." -ForegroundColor Cyan
Write-Host 'This takes about 7-8 hours. Keep the laptop plugged in with the lid open.' -ForegroundColor Cyan
Write-Host 'Closing this window stops training (starting again continues where it stopped).' -ForegroundColor Yellow
Write-Host ''

$last = Join-Path $project "runs\train\$runName\weights\last.pt"
if (Test-Path $last) {
    Write-Host 'Found a saved run, continuing from the last finished epoch.' -ForegroundColor Cyan
    & "$project\.venv\Scripts\python.exe" -I scripts\train.py --resume $last --gray $gray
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
