# MobiCollab: Collaborative On-Device Transfer Learning for Android

MobiCollab is an Android prototype for nearby devices to adapt an image classifier locally and exchange model checkpoints over Google Nearby Connections. Each device performs sample-weighted model aggregation; the current image-training flow does not send captured images.

> **Research status:** The repository describes an implemented software prototype, not a completed empirical study. The project author reports that the app works end to end on devices, but this repository does not report reproducible accuracy, latency, communication, energy, or multi-device scale measurements. Do not treat implementation details as evidence of research novelty or performance.

## Overview

Nearby Android devices capture labeled examples, compute bottleneck features, and train a local classifier with TensorFlow Lite. When a user initiates synchronization, devices exchange model checkpoints and local sample counts through Nearby Connections. Each participating device computes a sample-count-weighted average of the received model weights and injects the result into its local model.

![Connection Screen](imgs/connection.png)

### Research snapshot

- **Problem setting:** Adapt an image classifier using examples collected on nearby Android devices without sending those captured images to a central training service.
- **Implemented approach:** On-device transfer learning with a TensorFlow Lite personalization model, peer-to-peer checkpoint exchange, and sample-count-weighted FedAvg.
- **Current task:** The camera UI exposes four labels (`1`–`4`); this is not a binary-classification-only implementation.
- **Candidate research question:** What are the accuracy, synchronization-time, communication, and device-resource trade-offs of collaborative on-device adaptation on commodity Android devices, compared with clearly specified baselines?
- **Contribution status:** A working systems prototype is a candidate contribution. Novelty, effectiveness, privacy guarantees, and scalability have not been established by the evidence in this repository.

## System Architecture

The workflow below shows the implemented training and synchronization path. Nearby Connections uses the `P2P_STAR` strategy for transport; model aggregation runs on the participating devices, with no separate central training server.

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

**How to read it:** Images are used locally to create training examples and
bottleneck features. On synchronization, devices send checkpoints and sample
counts, not captured images. Each participating device applies weighted FedAvg
to the local and received weights.

## Features

- Nearby-device discovery and peer connections using Google Nearby Connections
- CameraX capture of examples for four classifier labels
- Local bottleneck extraction and TensorFlow Lite classifier training
- Manual checkpoint synchronization and sample-count-weighted FedAvg
- On-device classification after training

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
2. The user captures examples locally. The app extracts bottleneck features and retains the resulting labeled training samples in memory on that device.
3. The user starts local training and later taps **Sync**. The app pauses active training, saves the model checkpoint, and sends it with the local sample count to connected peers.
4. A device waits for connected peers to reply (up to 60 seconds); a timeout aborts synchronization rather than aggregating a partial set.
5. Each device that receives the expected peer checkpoints computes a sample-count-weighted average locally and injects the result into its model.

The current training payload path exchanges model checkpoints and sample counts,
not captured images or raw training samples. This is data locality, not a formal
privacy guarantee: model updates leave each device, and the repository does not
implement differential privacy or secure aggregation.

![Image Capture Categories](imgs/capt_img_catg_1.png)
![Image Capture Categories](imgs/capt_img_catg_2.png)

### On-device learning

The app loads the TensorFlow Lite Model Personalization model from
`app/src/main/assets/model.tflite`. For each captured image it applies rotation,
square crop/pad, resize to the model input dimensions, and normalization. The
model's bottleneck output is represented in the implementation as
`1 × 7 × 7 × 1280` features. The trainable model has four class outputs.

**Training behavior:**

- The Train action requires at least 20 locally collected samples.
- Samples are shuffled and processed in batches of up to 20.
- Training continues until paused (Sync pauses it); the UI reports average batch loss.
- The app does not calculate a held-out test metric during this process.

**Inference:** A camera frame is preprocessed by the same helper and passed to
the model; the UI displays the highest-scoring class label.

## Project Structure

```
app/src/main/java/com/fyp/collaborite/
├── ConnectionActivity.kt          # Training and peer UI
├── ColCameraView.kt               # Camera capture and class labels
├── distributed/wifi/WifiKtsManager.kt # Nearby transport and FedAvg orchestration
├── ml_model/ImageTrainer.kt       # TFLite training, inference, and weight operations
└── inference/                     # Dataset manifest reader, metrics, and evaluator
```

For the complete source layout and exact dependency versions, see the
[app source tree](app/src/main/java/com/fyp/collaborite/) and
[app/build.gradle.kts](app/build.gradle.kts).

## Reproducible local evaluation

The `inference/` tools run the bundled TFLite model against labeled images on
an Android emulator or a connected Android phone. Kotlin performs preprocessing,
training, inference, and metric calculation; Python prepares datasets and plots
the CSV results. Raw datasets and generated results are ignored by Git.

### Datasets

- **CIFAR-10 smoke subset:** airplane, automobile, bird, and cat; 40 training,
  10 validation, and 10 test images per class. The validation images come from
  the CIFAR-10 training split; test images come from its separate test split.
  These are the first four CIFAR-10 label IDs and the images are only 32×32.
  Use this dataset to validate the pipeline, not as the
  primary evidence for a paper. Cite Krizhevsky, *Learning Multiple Layers of
  Features from Tiny Images* (2009), as requested on the official
  [CIFAR-10 page](https://www.cs.toronto.edu/~kriz/cifar.html).
- **TensorFlow Flowers subset:** daisy, dandelion, roses, and sunflowers; 80
  training, 20 validation, and 50 test images per class. `tulips` is excluded
  because the app's classifier has four outputs. The fixed class mapping and
  split seed are recorded in `metadata.json`; the original archive's
  `LICENSE.txt` is preserved beside the prepared dataset. The images are
  identified there as CC BY 2.0; retain the photographer attribution when
  redistributing or publishing images. See the TensorFlow
  [dataset description](https://www.tensorflow.org/datasets/catalog/tf_flowers).
  This is a deliberately bounded subset: the model retains a 62,720-float
  bottleneck vector for each training image, so larger cohorts can exceed the
  app process's memory limit.

Both datasets are downloaded and prepared locally; they are not checked into
the repository. The manifest has a fixed label index, split, client, partition,
and relative image path for each sample. `SplitSeed` fixes the train/validation/
test assignment; `Seeds` varies the deterministic training order while keeping
that split fixed.

### Compared conditions and meaning of each metric

For each fixed split, the instrumentation experiment runs the same test examples
through four conditions:

1. **Untrained:** the model's initial state.
2. **Local-only:** two independently trained clients, each evaluated on the
   shared test set. The CSV has one row per client.
3. **FedAvg simulation:** those clients train locally for each round, then the
   test harness averages their trainable weights by sample count and applies the
   result to both. This is an offline algorithm simulation, not a networked
   round.
4. **Pooled-data reference:** one model trains on the union of both clients'
   training data. It is a centralized reference, not a deployed system.

All conditions use the same bundled model and number of training rounds.
`iid` assigns half of every class to each client. `label_skew` assigns 90% of
classes 0–1 to client 0 and 90% of classes 2–3 to client 1. After each round,
the runner checks the separate validation images; it uses the test images only
for the final score.

`metrics.csv` reports:

- **Accuracy:** fraction of test predictions whose top-scoring class matches
  the label.
- **Mean cross-entropy:** average `-ln(p_true)` on the test examples; lower is
  better. A score of zero is clipped to `1e-7` so the result remains finite.
- **Macro precision, recall, and F1:** class-wise scores averaged equally across
  the four classes, so frequent/easy classes do not dominate.
- **Inference p50/p95:** median and 95th-percentile latency after one warm-up
  call, measured around the Android helper's preprocessing and TFLite
  classification call. It excludes image-file decoding, model loading,
  training, and network transfer.

The run also writes raw predictions, confusion matrices, training loss, and
`round_metrics.csv`. That round-by-round file contains the validation score and
elapsed training/update time after each round. Add `-TargetAccuracy 0.6` to
write the first round that reaches 60% validation accuracy. This measures the
single evaluator device running the comparison; FedAvg clients run one after
the other in this test, so this is **not** a multi-phone speed result.

The app also records completed training time, sync time, payload bytes sent and
received, and validation scores after successful syncs when the Flowers
validation set is present on the phone. These rows are saved in the app's
`inference/results/live_metrics.csv`. Byte counts are app payload sizes, not
radio-level network overhead. Each phone reports its own active round
(local-training duration plus its sync duration); this is not a shared
start-to-finish wall-clock measurement across both phones. `plot_results.py` exports PNG/PDF graphs. With
multiple seeds, the comparison summary shows mean and sample standard
deviation across seeds; this is not a confidence range across phones or data
splits. Each `run_info.txt` records the Android model/build, app version,
model-asset hash, split seed, and training seed.

### Run on Windows

From the repository root:

```powershell
cd .\Collaborite
py -m venv .\inference\.venv
.\inference\.venv\Scripts\python.exe -m pip install -r .\inference\requirements.txt
adb devices -l
.\inference\run_experiment.ps1 -Dataset cifar10-smoke -Partition iid -Seeds 42 -SplitSeed 42 -Rounds 1
```

To check a 60% validation-accuracy target in the comparison:

```powershell
.\inference\run_experiment.ps1 -Dataset cifar10-smoke -Partition iid -Seeds 42,43,44,45 -SplitSeed 42 -Rounds 3 -TargetAccuracy 0.6
```

The script requires exactly one connected device unless `-DeviceSerial` is
provided. To run on a teammate's phone, enable USB debugging, connect it, and
pass the serial shown by `adb devices -l`. Results and figures are placed under
`inference\results\`. Repeat with `-Partition label_skew` to evaluate the
uneven-data partition.

### Measuring an actual phone-to-phone sync

The round comparison above runs its simulated clients on one device. To record
the real app's training and sync activity, first prepare the Flowers validation
images on **each** phone:

```powershell
.\inference\run_experiment.ps1 -Dataset flowers -DeviceSerial <SERIAL> -PrepareOnly
```

Then use the app on both phones: collect examples for the same four labels,
tap **Train**, and tap **Sync** on both. After a successful sync, the app checks
the prepared Flowers validation images. Pull each phone's records using its
own output name:

```powershell
adb -s <SERIAL_A> pull /sdcard/Android/data/com.fyp.collaborite/files/inference/results/live_metrics.csv .\inference\results\phone-a.csv
adb -s <SERIAL_B> pull /sdcard/Android/data/com.fyp.collaborite/files/inference/results/live_metrics.csv .\inference\results\phone-b.csv
.\inference\.venv\Scripts\python.exe .\inference\plot_results.py .\inference\results --dataset flowers --partition iid --target-accuracy 0.6 --live-metrics .\inference\results\phone-a.csv .\inference\results\phone-b.csv --live-only
```

The live file reports training time, sync time, payload sizes, and the model's
validation score after each successful sync. Keep both phones' files: the
phones may have different speeds and may not finish a round at the same time.
The accuracy target is only reported after a completed round; the app does not
stop training automatically when that target is reached. For the Flowers
score to mean what the labels say, assign the four capture buttons to daisy,
dandelion, roses, and sunflowers in that order.

### Evidence boundaries

The comparison harness runs on one Android process. Its FedAvg timing is not
real multi-phone timing. The app's live records are designed to measure actual
phone training, sync, payload size, and validation score, but no physical-phone
results are included yet. Live phone runs report validation metrics at each
successful sync; they do not yet report a final held-out test score for the
phone-trained model. Neither tool measures battery use or radio-level network
overhead. For a paper, repeat runs on phones, record device and Android versions
and network conditions, and keep the original CSV files.

## Build and Run

### Prerequisites

- Android Studio with Android SDK 34 and a JDK supported by the project Gradle/Android Gradle Plugin versions
- At least two physical Android devices (API 29+) to exercise nearby peer communication; an emulator alone cannot validate this workflow

### Setup

1. Clone the repository:
```bash
git clone https://github.com/SARANG1018/MobiCollab-A-Decentralized-Framework-for-Collaborative-Transfer-Learning-on-Android-Devices.git
cd MobiCollab-A-Decentralized-Framework-for-Collaborative-Transfer-Learning-on-Android-Devices
```

2. Open project in Android Studio

3. If `app/src/main/assets/model.tflite` is absent, the Gradle build downloads the TensorFlow Lite Model Personalization model.

4. Build the project:
```bash
./gradlew build
```

On Windows, use `.\gradlew.bat build`. Install the app on multiple physical
devices for peer-to-peer testing.

### Required Permissions

- Camera
- Bluetooth scan, advertise, and connect
- Nearby Wi-Fi devices and Wi-Fi state/change access
- Fine/coarse location permissions declared by the app

## Usage

1. Launch the app on each device and grant the requested permissions.
2. Enter the same numeric room code on the devices and submit to start advertising/discovery.
3. Connect the devices from the peer list.
4. Open the camera and capture labeled examples. The UI provides four capture labels (icons); verify their meanings for your experiment and record them explicitly.
5. Capture at least 20 examples per device before tapping **Train**.
6. Tap **Sync** on all devices participating in the round. Allow up to 60 seconds for connected peers to respond.
7. Test the updated model with new images. For research evaluation, keep test examples separate from all training examples and report the split and protocol.

![Model Inference 1](imgs/test1.png)
![Model Inference 2](imgs/test2.png)

## Research readiness and evidence gaps

The following details are **not established by the repository**. Fill them from
your experiment records before using this README as a paper-submission profile:

| Evidence needed | Current status |
|---|---|
| Dataset/source, licensing, collection procedure, class definitions | CIFAR-10 smoke subset and a four-class CC BY 2.0 Flowers subset are scripted; CIFAR-10 reuse terms and a domain-specific dataset study remain unresolved |
| Number/model of physical devices, OS versions, and hardware variation | Not reported |
| Per-device sample counts and IID/non-IID partition protocol | Offline two-client partitions are scripted; physical-client protocol remains unmeasured |
| Train/validation/test split, leakage controls, and random seeds | Deterministic local splits and training seeds are recorded; the offline evaluator uses validation during training and reserves test images for the final score; physical-client protocol remains unmeasured |
| Accuracy, precision/recall/F1, per-class results, and uncertainty across runs | Offline CSVs include classification metrics and confusion matrices; live phone logs include validation accuracy, cross-entropy, macro-F1, and inference latency; repeated phone runs and statistical analysis are still needed |
| Local-only and other appropriate baseline results | Untrained, local-only, simulated FedAvg, and pooled-data conditions are implemented; results are not yet a completed study |
| Synchronization duration, payload bytes, and failed rounds | App recording is implemented; collect and check real-phone CSVs |
| CPU/memory, battery/energy, thermal behavior, and physical-phone inference latency | No physical-phone results are included; the current collected timing runs used an emulator |
| Reproducible experiment scripts, raw result tables, and statistical analysis | Local scripts, raw CSV output, and descriptive multi-seed plots are implemented; physical measurements and statistical study are still required |

The evaluation harness is a local algorithmic comparison, not a reproducible
multi-device benchmark. In particular, `Phase3FederatedAveragingTest` explicitly
remains a TODO stub; `Phase2WeightTransmissionTest` simulates transfer by copying
a file rather than exercising the network. A paper should report independently
run experiments, not infer successful evaluation from these local conditions.

Avoid claiming that this implementation is more accurate, faster, more scalable,
or formally privacy-preserving than alternatives unless controlled experimental
evidence supports the claim.

## Prompt for an LLM to assess publication venues

When asking an LLM to recommend a conference, workshop, or journal, provide this
README plus the completed experiment details and ask it to:

- First assess the work's actual contribution and evidence; do not assume novelty or infer missing results.
- Search for recent related work and the **current official** aims/scope, call for papers, submission format, and deadlines for candidate venues. Cite direct sources and state the date checked.
- Rank a short list by fit, clearly separating full conferences, workshops, and journals; explain what makes each suitable and what evidence or scope is missing.
- Identify additional experiments or framing changes needed for a credible submission.
- Ask for author constraints (field, region, timeline, publication type, fees/open access) if they would change the recommendation.

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
