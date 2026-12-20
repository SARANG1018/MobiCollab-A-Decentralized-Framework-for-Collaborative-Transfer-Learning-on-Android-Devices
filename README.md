# MobiCollab: Collaborative On-Device Transfer Learning for Android

MobiCollab is an Android app prototype for training an image classifier on nearby phones. The phones share model weights and example counts through Google Nearby Connections; the current training flow does not send captured photos.

> **Research status:** The app and measurement workflow are implemented, but no real two-phone results have been collected. This repository does not show that the approach is faster, more accurate, or more private than another method.

## Overview

Nearby Android devices capture labeled examples and train a classifier using TensorFlow Lite. When a user starts a sync, the phones exchange model weights and the number of examples used for training. Each phone combines the weights, giving more influence to the phone that trained on more examples.

![Connection Screen](imgs/connection.png)

### Research snapshot

- **What it does:** Nearby Android phones learn from labeled photos on the phones. During training, phones exchange model weights and sample counts, not the photos.
- **Current task:** The app predicts one of four labels (`1`–`4`). Decide what each label means before collecting photos, and use the same meanings on both phones.
- **Possible paper question:** How does training together on two phones compare with training one model on the combined examples?
- **What is known so far:** The app and measurement tools are implemented. No real two-phone results have been collected, so we cannot yet say whether the shared model is more accurate or faster.

## System Architecture

The workflow below shows how phones train and sync. Nearby Connections handles the phone-to-phone connection; each phone combines the model weights itself. There is no central training server.

```mermaid
flowchart LR
	subgraph ANDROID[Android layer]
		A[Device A]
		B[Device B]
		C[Device C]
		CAP[CameraX + Jetpack Compose<br/>capture labeled samples]
		A --> CAP
		B --> CAP
		C --> CAP
	end

	subgraph ML[ML layer]
		DATA[Local dataset<br/>stored on each device]
		TRAIN[TensorFlow Lite<br/>local transfer learning]
		SAVE[Trainable checkpoint<br/>+ local sample count]
		AVG[Weighted FedAvg<br/>runs on every device]
		MODEL[Updated local model]
		DATA --> TRAIN --> SAVE
		AVG --> MODEL
	end

	subgraph DIST[Distributed layer]
		P2P[Google Nearby Connections<br/>P2P_STAR discovery]
		EXCHANGE[Exchange model checkpoints<br/>and sample counts]
		P2P --> EXCHANGE
	end

	CAP --> DATA
	SAVE <--> P2P
	EXCHANGE --> AVG
	MODEL --> RESULT[Android inference<br/>classification result]
	MODEL -. next round .-> TRAIN

	style ANDROID fill:#F1FAFC,stroke:#2F7E8A,stroke-width:2px,color:#173B4D
	style ML fill:#FCF7E8,stroke:#C9963E,stroke-width:2px,color:#493A1F
	style DIST fill:#FFF1EA,stroke:#C56A45,stroke-width:2px,color:#4A2A22
	classDef device fill:#DDF3F0,stroke:#2F7E8A,stroke-width:1.5px,color:#173B4D
	classDef model fill:#F5E9C8,stroke:#C9963E,stroke-width:1.5px,color:#493A1F
	classDef network fill:#F8DCCE,stroke:#C56A45,stroke-width:1.5px,color:#4A2A22
	classDef result fill:#E5F1D6,stroke:#708C4A,stroke-width:1.5px,color:#2F4520
	class A,B,C,CAP device
	class DATA,TRAIN,SAVE,AVG,MODEL model
	class P2P,EXCHANGE network
	class RESULT result
	linkStyle default stroke:#334155,stroke-width:1.8px
```

**In short:** Each phone keeps its photos and trains locally. When the phones
sync, they exchange model weights and the number of examples used. Each phone
then combines the weights, giving more influence to the phone that trained on
more examples.

## Features

- Nearby-device discovery and peer connections using Google Nearby Connections
- CameraX capture of examples for four classifier labels
- TensorFlow Lite image classification and on-phone training
- Manual checkpoint synchronization and sample-count-weighted FedAvg
- On-device classification after training
- Optional research runs that save local samples and record measurements

![Training Interface](imgs/training.png)

## Technical Stack

- **Language**: Kotlin
- **UI Framework**: Jetpack Compose with Material 3
- **ML Framework**: TensorFlow Lite 2.9.0
- **P2P Communication**: Google Nearby Connections API
- **Camera**: CameraX
- **Build System**: Gradle with Kotlin DSL

The app's Android configuration is **min SDK 29**, **target SDK 34**, and
**compile SDK 34**. Although the TensorFlow Lite GPU artifact is included as a
dependency, the current interpreter setup does not attach a GPU delegate; do not
describe the reported implementation as GPU-accelerated.

## Implementation Details

### Peer discovery and synchronization

1. Devices advertise and discover peers using the Nearby Connections `P2P_STAR` strategy and the app service ID.
2. In the regular app flow, captured training examples stay in memory. In the research flow, each phone also saves its photos, labels, assigned data split, rotation, capture time, and file checksums in app-specific storage.
3. The user starts local training and later taps **Sync**. The app pauses active training, saves the model checkpoint, and sends it with the local sample count to connected peers.
4. A device waits for connected peers to reply (up to 60 seconds); a timeout aborts synchronization rather than aggregating a partial set.
5. Each device that receives the expected peer checkpoints computes a sample-count-weighted average locally and injects the result into its model.

The training messages contain model weights and sample counts, not the captured
photos. Research messages also identify the run, phone, data split, training
rounds, and model version so that mismatched runs can be rejected. Photos stay
on each phone during training, but model updates are shared. This is not a
formal privacy guarantee; the app does not use differential privacy or secure
aggregation.

![Image Capture Categories](imgs/capt_img_catg_1.png)
![Image Capture Categories](imgs/capt_img_catg_2.png)

### On-device learning

The app loads its TensorFlow Lite model from
`app/src/main/assets/model.tflite`. It corrects each image's rotation and size,
then trains the final four-label classifier using features extracted by the
model.

**Training behavior:**

- In the regular app flow, Train requires at least 20 locally collected samples.
- Samples are shuffled and processed in batches of up to 20.
- Training continues until paused (Sync pauses it); the UI reports average batch loss.
- The research flow runs one local training pass each time **Train 1 epoch** is
  pressed. Complete the configured number of rounds before the final
  evaluation and export.
- Research photos are split by label using a seed: about 70% for training,
  15% for validation, and 15% for testing. Each phone needs examples of every label in
  all three groups and at least 20 training examples. Collecting 20 photos per
  label per phone is a practical starting point.
- The research flow evaluates validation examples after successful syncs and
  evaluates the phone's test examples at the end. After the run, the comparison
  tool scores the two-phone model on the combined test set.

**Prediction:** The app prepares a camera frame, runs it through the model, and
shows the highest-scoring label.

## Project Structure

```
app/src/main/java/com/fyp/collaborite/
├── ConnectionActivity.kt          # Training and peer UI
├── ColCameraView.kt               # Camera capture and class labels
├── distributed/wifi/WifiKtsManager.kt # Nearby transport and FedAvg orchestration
├── ml_model/ImageTrainer.kt       # TFLite training, inference, and weight operations
└── inference/                     # Dataset manifest reader, metrics, and evaluator
```

For the complete source layout and dependency versions, see the
[app source tree](app/src/main/java/com/fyp/collaborite/) and
[app/build.gradle.kts](app/build.gradle.kts).

## Build and install

You need Android Studio, Android SDK 34, a supported JDK, and two Android
phones (API 29 or later) for the full phone-to-phone experiment. An emulator
can run the software tests, but it cannot replace two physical phones.

Clone the repository and open its folder in Android Studio:

```powershell
git clone https://github.com/SARANG1018/MobiCollab-A-Decentralized-Framework-for-Collaborative-Transfer-Learning-on-Android-Devices.git
cd MobiCollab-A-Decentralized-Framework-for-Collaborative-Transfer-Learning-on-Android-Devices
```

If `app/src/main/assets/model.tflite` is missing, the Gradle build downloads
the TensorFlow Lite model. Build the debug app from the repository folder:

```powershell
.\gradlew.bat :app:assembleDebug
```

Install the debug app on both phones from Android Studio. Grant the requested
camera, Bluetooth, nearby-device, Wi-Fi, and location permissions.

## Testing the project

Run these commands from the folder where you cloned this repository.

### Kotlin unit tests

```powershell
.\gradlew.bat :app:testDebugUnitTest
```

These check the data-split rules, evaluation metrics, manifest validation, and
research messages.

### Android tests

Start an emulator or connect an Android phone with USB debugging enabled. Check
that it appears in `adb devices -l`, then run:

```powershell
.\gradlew.bat :app:connectedDebugAndroidTest
```

These tests check that the model returns four valid scores, separately loaded
models start with matching trainable weights, one training pass changes the
weights and returns a finite loss, and research captures and measurement logs
can be saved. They do not measure performance or verify communication between
two physical phones.

The comparison test needs the two phone exports. It is started by
`inference\run_experiment.ps1` in step 5 below; running the Android test command
by itself does not run that comparison.

### Python helper tests

Set up the helper tools once:

```powershell
py -m venv .\inference\.venv
.\inference\.venv\Scripts\python.exe -m pip install -r .\inference\requirements.txt
```

Then check the phone-export merge and graph scripts:

```powershell
.\inference\.venv\Scripts\python.exe -m unittest discover -s inference -p "test_*.py" -v
```

These checks use temporary test files, not results from the phones. The Python
helper tests and Kotlin unit tests passed during preparation of this workflow.
The Android test suite also passed on an emulator; its two data-comparison
tests are skipped unless the experiment script supplies data. These checks do
not replace the two-phone experiment below.

## Run the two-phone experiment

This experiment compares the model produced by the two phones with a model
trained on one phone using the combined training examples from both. The
captured photos stay on the phones during the collaborative training. They are
copied to one phone only afterward so both models can be checked against the
same test examples.

### Before you start

- Use two physical Android phones with the same app version and model.
- Enable Bluetooth, Wi-Fi, camera access, and any permissions the app requests.
- Enable USB debugging and connect both phones to the computer; you will need
  this to copy the results and run the one-phone comparison.
- Decide what labels `1`–`4` mean. Use that same label-to-class mapping on both
  phones, and write it down.
- Use the same run ID, split seed, and round count on both phones. Use phone ID
  `0` for the coordinator and `1` for the other phone.
- The split seed is the number used to assign photos to training, validation,
  and test. Write it down; you will need it for the one-phone comparison.
- Collect a balanced set of photos for each label on each phone. Each phone
  must have examples from every label in its training, validation, and test
  splits. Twenty photos per label per phone is a practical starting point.

### 1. Connect and configure the phones

1. Open the app on both phones. Enter the same room code under **Start
   Discovery**, tap **submit**, then tap **Connect** beside the other phone.
   Wait until both show the connection.
2. On the Connection screen, fill in the research run ID, phone ID, split seed,
   and maximum rounds on each phone. The run ID, split seed, and round count
   must match. Set phone IDs to `0` and `1`, then tap
   **Configure research run**.
3. Capture the labeled photos on both phones. The app assigns each photo to
   training, validation, or test. Use validation photos to check progress;
   never use test photos for training or round-by-round decisions.

### 2. Train and sync each round

1. On phone 0, tap **Start shared clock** just before the first round.
2. On both phones, tap **Train 1 epoch**. Wait until each phone reports that
   the local epoch is complete, then tap **Sync** on both.
3. Wait until both phones show that the round completed successfully. On phone
   0, tap **Record shared round complete**.
4. Repeat the train, sync, and record steps until you have completed the
   configured number of rounds. Then tap **Stop shared clock** on phone 0.

The shared clock is started and stopped by a person; there is no automatic
two-phone timing barrier. It can include the time taken to coordinate button
presses. Keep the two per-phone timing logs too, and describe the shared time
as coordinator-recorded elapsed time.

### 3. Evaluate and export each phone

On both phones, tap **Evaluate held-out test and export**. The app saves the
phone's photos, labels, split assignments, model checkpoint, and run details
under:

`Android/data/com.fyp.collaborite/files/research_runs/<run-id>/client-<id>/baseline_export`

Do not edit either export. Use a new run ID and split seed for each repeat.
The exports contain the study photos; keep them private and do not commit them
or the generated CSVs and graphs to Git.

### 4. Copy and check the phone exports

From PowerShell in the cloned repository folder, first find the phone serials:

```powershell
adb devices -l
```

Replace the example run ID and serial values below with yours:

```powershell
$runId = "phone-run-42"
$phone0 = "REPLACE_WITH_PHONE_0_SERIAL"
$phone1 = "REPLACE_WITH_PHONE_1_SERIAL"
$evaluator = "REPLACE_WITH_EVALUATOR_SERIAL"
$splitSeed = 42
New-Item -ItemType Directory -Force ".\inference\phone_exports\$runId" | Out-Null
adb -s $phone0 pull "/sdcard/Android/data/com.fyp.collaborite/files/research_runs/${runId}/client-0/baseline_export" ".\inference\phone_exports\${runId}\client-0"
adb -s $phone1 pull "/sdcard/Android/data/com.fyp.collaborite/files/research_runs/${runId}/client-1/baseline_export" ".\inference\phone_exports\${runId}\client-1"
.\inference\.venv\Scripts\python.exe .\inference\merge_phone_runs.py --client-0 ".\inference\phone_exports\$runId\client-0" --client-1 ".\inference\phone_exports\$runId\client-1" --output ".\inference\phone_exports\$runId\merged"
```

The merge stops with an error if the run settings do not match, files are
missing or damaged, labels or splits are incomplete, the same photo appears
twice, or the two phones ended with different checkpoints. Keep the original
phone exports; they are the record of the run.

### 5. Compare the two-phone and one-phone models

Connect one Android phone to the computer and use it to run the one-phone
comparison. Make sure `$splitSeed` matches the seed used in the app:

```powershell
.\inference\run_experiment.ps1 -Dataset captured -CapturedDatasetRoot ".\inference\phone_exports\${runId}\merged" -Partition iid -Seeds $splitSeed -DeviceSerial $evaluator
```

The script uses the merged photos and the split seed and round count recorded
by the app. Both models start from the same bundled model and are scored on the
same combined test photos. In `inference\results\metrics.csv`, compare the
`phone_fedavg` row with the `pooled` row for the final test results. Keep the
resulting files in `inference\results\`. This comparison copies the photos to
the computer and evaluator phone after collaborative training; document that
separately from the phone-to-phone training process.

### 6. Save the phone logs and make graphs

Copy both phones' timing logs to the computer. Phone 0's log includes the
shared-clock markers; each phone's log also includes its own training and sync
measurements.

```powershell
adb -s $phone0 pull "/sdcard/Android/data/com.fyp.collaborite/files/inference/results/live_metrics-${runId}-client-0.csv" ".\inference\results\live-${runId}-client-0.csv"
adb -s $phone1 pull "/sdcard/Android/data/com.fyp.collaborite/files/inference/results/live_metrics-${runId}-client-1.csv" ".\inference\results\live-${runId}-client-1.csv"
.\inference\.venv\Scripts\python.exe .\inference\plot_results.py .\inference\results --dataset captured --partition iid --seeds $splitSeed --target-accuracy 0.6 --live-metrics ".\inference\results\live-${runId}-client-0.csv" ".\inference\results\live-${runId}-client-1.csv"
```

The plots compare validation progress over time. Use the final scores from the
combined, untouched test set when reporting final accuracy and loss. Repeat the
whole procedure with a new run ID and split seed before drawing conclusions
from the results. The time-to-target plot and paired data tables are saved in
`inference\results\`.

### What the measurements mean

- **Accuracy:** how often the model chose the correct label.
- **Cross-entropy loss:** how much probability the model gives the correct
  label; lower is better.
- **Macro F1:** a summary that gives each label equal importance.
- **Training and sync time:** how long each phone spent training and exchanging
  model weights. The app-payload byte counts do not include all radio overhead.
- **Time to target accuracy:** how long it took to reach a chosen validation
  score. Phone time is measured by a manual shared clock; one-phone time comes
  from its evaluator run. Since the timers are started and measured
  differently, do not report their difference as an exact speedup.
- **Inference latency:** the time for the model to classify an already-loaded
  image. It does not include taking the photo or loading it from storage.

### What the results can and cannot show

No physical-phone results are included in this repository yet. The measurement
workflow records training and sync time, payload size, model scores, and
inference time. It does not measure battery use, energy, temperature, or total
radio traffic. The manually operated shared clock can include operator delay.
Do not claim that the two-phone approach is faster or more accurate until the
physical experiments have been repeated and the results checked.

## Details to record for a paper

The app records some measurements automatically, but you will need to record
these study details yourself:

| Record this | Why it matters |
|---|---|
| What each label means and where the photos came from | Readers need to know what the classifier was asked to recognize. Check permission and licensing before sharing photos. |
| Phone models, Android versions, app build, and network conditions | These can affect training time and connection speed. |
| Number of photos for each label on each phone | This shows what data each phone trained and tested on. |
| Run ID, split seed, and number of training rounds | These settings are needed to repeat a run. |
| Test accuracy, cross-entropy loss, and per-label results | These show how well the final models performed on examples not used during training. |
| Training time, sync time, and bytes sent and received | These show the time and communication cost of training together. Keep in mind that byte counts do not include all radio overhead. |
| Results from several complete runs | One run is not enough to tell whether a difference is reliable. |
| Battery use, energy, temperature, or memory, if you plan to discuss them | The current workflow does not measure these. |

No physical-phone results are included yet. Do not claim that the two-phone
approach is faster, more accurate, more scalable, or guarantees privacy until
you have evidence for those claims.

## Ask an AI assistant to suggest publication venues

After you have real results, provide this README and your experiment records to
an AI assistant. Ask it to:

- Review what the project actually contributes and point out missing evidence.
- Check recent related papers and the current official conference, workshop,
  and journal calls for papers. Ask it to link sources and state when it
  checked them.
- Suggest a short list of suitable venues and explain the fit and remaining
  work for each.
- Ask about your deadline, preferred publication type, subject area, and any
  publication fees before making a final recommendation.

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
