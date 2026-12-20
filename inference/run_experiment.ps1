param(
    [ValidateSet("cifar10-smoke", "flowers", "captured")]
    [string]$Dataset = "cifar10-smoke",
    [string]$CapturedDatasetRoot,
    [ValidateSet("iid", "label_skew")]
    [string]$Partition = "iid",
    [int[]]$Seeds = @(42, 43, 44),
    [int]$SplitSeed = 42,
    [int]$Rounds = 3,
    [double]$TargetAccuracy = 0,
    [string]$DeviceSerial,
    [switch]$PrepareOnly
)

$ErrorActionPreference = "Stop"
$inferenceRoot = $PSScriptRoot
$projectRoot = Split-Path -Parent $inferenceRoot
$datasetRoot = Join-Path $inferenceRoot "data\$Dataset"
$venvPython = Join-Path $inferenceRoot ".venv\Scripts\python.exe"
$pythonExe = if (Test-Path $venvPython) { $venvPython } else { "python" }
$adbExe = (Get-Command adb -ErrorAction SilentlyContinue).Source
if ([string]::IsNullOrWhiteSpace($adbExe)) {
    $sdkAdb = Join-Path $env:LOCALAPPDATA "Android\Sdk\platform-tools\adb.exe"
    if (Test-Path $sdkAdb) {
        $adbExe = $sdkAdb
    } else {
        throw "Android platform-tools (adb) were not found on PATH or in the default Android SDK."
    }
}
$deviceDatasetRoot = "/sdcard/Android/data/com.fyp.collaborite/files/inference/data/$Dataset"
$deviceResultsRoot = "/sdcard/Android/data/com.fyp.collaborite/files/inference/results"
$localResultsRoot = Join-Path $inferenceRoot "results"

if ($Rounds -lt 1) {
    throw "Rounds must be at least one."
}
if ($TargetAccuracy -lt 0 -or $TargetAccuracy -gt 1) {
    throw "TargetAccuracy must be 0 (disabled) or a value from 0 to 1."
}
if ($Seeds.Count -eq 0) {
    throw "Provide at least one training seed."
}
if (@($Seeds | Select-Object -Unique).Count -ne $Seeds.Count) {
    throw "Training seeds must be unique."
}

if ($pythonExe -eq "python" -and -not (Get-Command python -ErrorAction SilentlyContinue)) {
    throw "Python was not found on PATH."
}
& $pythonExe -c "import matplotlib, PIL"
if ($LASTEXITCODE -ne 0) {
    throw "Install the evaluation dependencies with: $pythonExe -m pip install -r `"$inferenceRoot\requirements.txt`""
}

$metadataPath = Join-Path $datasetRoot "metadata.json"
if ($Dataset -eq "captured") {
    if ([string]::IsNullOrWhiteSpace($CapturedDatasetRoot)) {
        throw "Provide -CapturedDatasetRoot for Dataset 'captured'."
    }
    if ($Partition -ne "iid") {
        throw "Captured phone comparisons require -Partition iid."
    }
    if ($Seeds.Count -ne 1) {
        throw "Captured phone comparisons require exactly one seed per physical run."
    }
    $datasetRoot = (Resolve-Path $CapturedDatasetRoot).Path
    $metadataPath = $null
    $capturedInfo = @{}
    Get-Content (Join-Path $datasetRoot "run_info.txt") | ForEach-Object {
        $key, $value = $_ -split "=", 2
        $capturedInfo[$key] = $value
    }
    if ($capturedInfo["run_id"] -notmatch "^[A-Za-z0-9._-]{1,80}$") {
        throw "Captured dataset run_info.txt has an invalid or missing run ID."
    }
    if ($capturedInfo["local_epochs_per_round"] -ne "1") {
        throw "Captured dataset must record one local epoch per round."
    }
    $SplitSeed = [int]$capturedInfo["split_seed"]
    if ($Seeds[0] -ne $SplitSeed) {
        throw "For a matched run, the sole -Seeds value must equal the captured split seed ($SplitSeed)."
    }
    $Rounds = [int]$capturedInfo["max_rounds"]
} else {
    $needsPreparation = -not (Test-Path (Join-Path $datasetRoot "manifest.tsv"))
    if (-not $needsPreparation -and (Test-Path $metadataPath)) {
        $currentMetadata = Get-Content $metadataPath -Raw | ConvertFrom-Json
        $needsPreparation = $currentMetadata.seed -ne $SplitSeed -or
            $currentMetadata.preparation_version -ne 3
    }
    if ($needsPreparation) {
        & $pythonExe (Join-Path $inferenceRoot "prepare_datasets.py") --dataset $Dataset --seed $SplitSeed
        if ($LASTEXITCODE -ne 0) {
            throw "Dataset preparation failed."
        }
    }
}

if ([string]::IsNullOrWhiteSpace($DeviceSerial)) {
    $devices = @(
        & $adbExe devices |
            Select-Object -Skip 1 |
            Where-Object { $_ -match "^\S+\s+device$" } |
            ForEach-Object { ($_ -split "\s+")[0] }
    )
    if ($devices.Count -ne 1) {
        throw "Specify -DeviceSerial. Connected devices: $($devices -join ', ')"
    }
    $DeviceSerial = $devices[0]
}
$adbArgs = @("-s", $DeviceSerial)

if ([string]::IsNullOrWhiteSpace($env:JAVA_HOME)) {
    $androidStudioJdk = "C:\Program Files\Android\Android Studio\jbr"
    if (Test-Path $androidStudioJdk) {
        $env:JAVA_HOME = $androidStudioJdk
    } else {
        throw "Set JAVA_HOME to a JDK used by Android Gradle."
    }
}
$env:PATH = "$env:JAVA_HOME\bin;$env:PATH"

& (Join-Path $projectRoot "gradlew.bat") -p $projectRoot `
    "-Pandroid.injected.device.serial=$DeviceSerial" installDebug installDebugAndroidTest
if ($LASTEXITCODE -ne 0) {
    throw "Debug app installation/build failed."
}

$bootstrapOutput = & $adbExe @adbArgs shell am instrument -w `
    -e class com.fyp.collaborite.inference.FederatedInferenceExperimentTest#initializeExternalDatasetStorage `
    -e dataset $Dataset `
    com.fyp.collaborite.test/androidx.test.runner.AndroidJUnitRunner 2>&1
$bootstrapOutput | ForEach-Object { Write-Host $_ }
if ($LASTEXITCODE -ne 0 -or ($bootstrapOutput -join "`n") -notmatch "OK \(1 test\)") {
    throw "Could not initialize app-owned external dataset storage."
}

& $adbExe @adbArgs push (Join-Path $datasetRoot "manifest.tsv") "$deviceDatasetRoot/manifest.tsv"
if ($LASTEXITCODE -ne 0) {
    throw "Could not copy the dataset manifest to the device."
}
& $adbExe @adbArgs push (Join-Path $datasetRoot "images") $deviceDatasetRoot
if ($LASTEXITCODE -ne 0) {
    throw "Could not copy dataset images to the device."
}
if (Test-Path (Join-Path $datasetRoot "features")) {
    & $adbExe @adbArgs push (Join-Path $datasetRoot "features") $deviceDatasetRoot
    if ($LASTEXITCODE -ne 0) {
        throw "Could not copy saved training features to the device."
    }
    if ($Dataset -eq "captured") {
        & $adbExe @adbArgs push `
            (Join-Path $datasetRoot "phone_fedavg_weights.ckpt") `
            "$deviceDatasetRoot/phone_fedavg_weights.ckpt"
        if ($LASTEXITCODE -ne 0) {
            throw "Could not copy the final two-phone FedAvg model to the evaluator device."
        }
    }
}

if ($PrepareOnly) {
    Write-Host "Dataset prepared on device $DeviceSerial at $deviceDatasetRoot"
    return
}

New-Item -ItemType Directory -Force -Path $localResultsRoot | Out-Null
foreach ($seed in $Seeds) {
    $resultTag = "$Dataset-$Partition-seed$seed"
    if ($Dataset -eq "captured") {
        $resultTag = "captured-$($capturedInfo['run_id'])-$Partition-seed$seed"
    }
    $deviceResultRoot = "$deviceResultsRoot/$resultTag"
    $instrumentationArguments = @(
        "-e", "class",
        "com.fyp.collaborite.inference.FederatedInferenceExperimentTest#runDatasetExperiment",
        "-e", "datasetRoot", $deviceDatasetRoot,
        "-e", "dataset", $Dataset,
        "-e", "partition", $Partition,
        "-e", "seed", $seed,
        "-e", "splitSeed", $SplitSeed,
        "-e", "rounds", $Rounds
    )
    if ($Dataset -eq "captured") {
        $instrumentationArguments += @("-e", "resultTag", $resultTag)
    }
    if ($Dataset -eq "captured") {
        $instrumentationArguments += @(
            "-e", "federatedWeightsPath",
            "$deviceDatasetRoot/phone_fedavg_weights.ckpt"
        )
    }
    $instrumentationArguments += "com.fyp.collaborite.test/androidx.test.runner.AndroidJUnitRunner"
    $experimentOutput = & $adbExe @adbArgs shell am instrument -w @instrumentationArguments 2>&1
    $experimentOutput | ForEach-Object { Write-Host $_ }
    if ($LASTEXITCODE -ne 0 -or ($experimentOutput -join "`n") -notmatch "OK \(1 test\)") {
        throw "Android inference experiment failed for seed $seed; inspect the instrumentation test output."
    }

    & $adbExe @adbArgs pull $deviceResultRoot $localResultsRoot
    if ($LASTEXITCODE -ne 0) {
        throw "Could not retrieve results for seed $seed from the device."
    }
}

$plotArguments = @(
    (Join-Path $inferenceRoot "plot_results.py"),
    $localResultsRoot,
    "--dataset", $Dataset,
    "--partition", $Partition,
    "--seeds"
)
if (-not [string]::IsNullOrWhiteSpace($metadataPath)) {
    $plotArguments += @("--metadata", $metadataPath)
}
$plotArguments += $Seeds
if ($TargetAccuracy -gt 0) {
    $plotArguments += @(
        "--target-accuracy",
        $TargetAccuracy.ToString([System.Globalization.CultureInfo]::InvariantCulture)
    )
}
& $pythonExe @plotArguments
if ($LASTEXITCODE -ne 0) {
    throw "Plot generation failed."
}

Write-Host "Experiment complete: $localResultsRoot"
