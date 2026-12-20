package com.fyp.collaborite.distributed.wifi

import android.util.Log
import android.os.SystemClock
import java.io.IOException
import java.io.FileInputStream
import java.security.MessageDigest
import java.util.Locale
import androidx.compose.runtime.mutableStateListOf
import androidx.compose.runtime.mutableStateMapOf
import androidx.compose.runtime.mutableStateOf
import com.fyp.collaborite.ConnectionActivity
import com.fyp.collaborite.inference.DatasetManifest
import com.fyp.collaborite.inference.InferenceEvaluator
import com.fyp.collaborite.inference.LiveExperimentTelemetry
import com.fyp.collaborite.inference.ResearchRunDataset
import com.fyp.collaborite.inference.ResearchRunSample
import com.google.android.gms.nearby.Nearby
import com.google.android.gms.nearby.connection.AdvertisingOptions
import com.google.android.gms.nearby.connection.ConnectionInfo
import com.google.android.gms.nearby.connection.ConnectionLifecycleCallback
import com.google.android.gms.nearby.connection.ConnectionResolution
import com.google.android.gms.nearby.connection.ConnectionsClient
import com.google.android.gms.nearby.connection.DiscoveredEndpointInfo
import com.google.android.gms.nearby.connection.DiscoveryOptions
import com.google.android.gms.nearby.connection.EndpointDiscoveryCallback
import com.google.android.gms.nearby.connection.Payload
import com.google.android.gms.nearby.connection.PayloadCallback
import com.google.android.gms.nearby.connection.PayloadTransferUpdate
import com.google.android.gms.nearby.connection.Strategy
import org.tensorflow.lite.examples.modelpersonalization.TransferLearningHelper
import java.io.File
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.delay
import kotlinx.coroutines.withContext
import java.util.concurrent.locks.ReentrantLock


class WifiKtsManager(val activity: ConnectionActivity) {
    lateinit var myCodeName:String
    val packageName="com.fyp.collaborite"
    val peers= mutableStateListOf<String>()
    val sampleCount= mutableStateOf<Int>(0)

    val finalVal= mutableStateOf(0)
    val connectedPeers= mutableStateListOf<String>()
    var peerMap= mutableStateMapOf<String,DiscoveredEndpointInfo>()

    // training state
    private val MIN_SAMPLES_FOR_TRAINING = 20
    private var isTraining = false

    // federated learning sync state
    val syncStatus = mutableStateOf("Not synced")
    private val receivedPeerWeights = mutableMapOf<String, File>()
    private val peerSampleCounts = mutableMapOf<String, Int>()
    private val peerWeightTimestamps = mutableMapOf<String, Long>()
    private var isSyncing = false
    private var waitingForPeers = false
    private var currentSyncGeneration = 0
    private val weightsLock = ReentrantLock()
    private var telemetry = LiveExperimentTelemetry(activity.applicationContext)
    private val measurementLock = Any()
    private var measurementRound = 0
    private var localTrainingElapsedNanos = 0L
    private var cumulativeActiveElapsedNanos = 0L
    private var activeSyncMeasurement: ActiveSyncMeasurement? = null
    private var researchDataset: ResearchRunDataset? = null
    private var researchRunId: String? = null
    private var researchClientId: String? = null
    private var researchSplitSeed = 42
    private var researchMaxRounds = 5
    private var researchModelAssetSha256 = ""
    private var researchFeaturesLoaded = false
    private var researchEpochReadyForSync = false
    private var researchHasTrained = false
    private var sharedRunStartedAtNanos: Long? = null
    private var sharedRunClockCompleted = false
    private var lastCompletedResearchRound = 0
    private var lastRecordedSharedRound = 0
    val researchSampleSummary = mutableStateOf("Research run not configured")
    val isResearchConfigured: Boolean
        get() = researchDataset != null
    val isResearchCoordinator: Boolean
        get() = researchClientId == "0"
    val researchTrainingButtonLabel: String
        get() = if (isResearchConfigured) "Train 1 epoch" else "Train"

    private data class ActiveSyncMeasurement(
        val round: Int,
        val startedAtNanos: Long,
        var localTrainingNanos: Long,
        val peerCount: Int,
        var txPayloadBytesAttempted: Long = 0,
        var rxPayloadBytesReceived: Long = 0,
        var syncDurationNanos: Long = 0,
        var cumulativeActiveNanos: Long = 0
    )

    private val checkpointDir: File by lazy {
        File(activity.filesDir, "federated_checkpoints").apply {
            if (!exists()) {
                mkdirs()
                Log.d("WIFI", "Created checkpoint directory: $absolutePath")
            }
        }
    }

    fun configureResearchRun(
        runId: String,
        clientId: String,
        splitSeed: Int,
        maxRounds: Int
    ) {
        require(clientId == "0" || clientId == "1") {
            "For a two-phone experiment, client IDs must be 0 and 1"
        }
        require(maxRounds > 0) { "Maximum rounds must be positive" }
        check(!isTraining && !isSyncing && !researchHasTrained) {
            "Start a new run before changing configuration after training begins"
        }
        if (researchRunId == runId && researchClientId == clientId &&
            researchSplitSeed == splitSeed && researchMaxRounds == maxRounds
        ) {
            return
        }

        val modelHash = modelAssetSha256()
        val dataset = ResearchRunDataset(
            context = activity.applicationContext,
            runId = runId,
            clientId = clientId,
            splitSeed = splitSeed,
            maxRounds = maxRounds,
            modelAssetSha256 = modelHash
        )
        researchDataset = dataset
        researchRunId = runId
        researchClientId = clientId
        researchSplitSeed = splitSeed
        researchMaxRounds = maxRounds
        researchModelAssetSha256 = modelHash
        researchFeaturesLoaded = false
        researchEpochReadyForSync = false
        measurementRound = 1
        localTrainingElapsedNanos = 0L
        cumulativeActiveElapsedNanos = 0L
        sharedRunStartedAtNanos = null
        researchHasTrained = false
        sharedRunClockCompleted = false
        lastCompletedResearchRound = 0
        lastRecordedSharedRound = 0
        transferLearningHelper.clearTrainingSamples()
        telemetry = LiveExperimentTelemetry(
            context = activity.applicationContext,
            outputFile = File(
                activity.getExternalFilesDir(null) ?: activity.filesDir,
                "inference/results/live_metrics-$runId-client-$clientId.csv"
            ),
            runId = runId,
            clientId = clientId,
            splitSeed = splitSeed
        )
        sampleCount.value = dataset.samples().count { it.split == "train" }
        updateResearchSampleSummary(dataset)
    }

    fun addResearchCapture(
        bitmap: android.graphics.Bitmap,
        className: String,
        rotationDegrees: Int,
        captureRequestedAtNanos: Long
    ): ResearchRunSample {
        val dataset = checkNotNull(researchDataset) {
            "Configure a research run before capturing research samples"
        }
        check(!researchHasTrained && !isTraining && !isSyncing) {
            "Captured samples cannot be changed after training starts"
        }
        val classIndex = className.toIntOrNull()?.minus(1)
            ?: throw IllegalArgumentException("Invalid capture class: $className")
        val added = transferLearningHelper.extractTrainingFeatures(bitmap, rotationDegrees)
            ?: throw IllegalStateException("Could not extract training features from the image")
        val sample = dataset.addCapture(
            bitmap = bitmap,
            rotationDegrees = rotationDegrees,
            labelIndex = classIndex,
            bottleneck = added.bottleneck
        )
        researchFeaturesLoaded = false
        sampleCount.value = dataset.samples().count { it.split == "train" }
        telemetry.recordCapture(
            sampleId = sample.sampleId,
            labelIndex = sample.labelIndex,
            split = sample.split,
            captureToReadyNanos =
                SystemClock.elapsedRealtimeNanos() - captureRequestedAtNanos,
            featureExtractionNanos = added.featureExtractionNanos
        )
        updateResearchSampleSummary(dataset)
        return sample
    }

    fun startSharedRunClock() {
        check(isResearchCoordinator) { "Client 0 must operate the shared run clock" }
        val dataset = checkNotNull(researchDataset) { "Configure the research run first" }
        check(sharedRunStartedAtNanos == null && !sharedRunClockCompleted) {
            "The shared run clock has already been used"
        }
        check(lastCompletedResearchRound == 0 && !researchHasTrained) {
            "Start the shared clock before the first training round"
        }
        check(!isTraining && !isSyncing) { "Wait for training and synchronization to stop" }
        dataset.requireCompleteSplits()
        sharedRunStartedAtNanos = SystemClock.elapsedRealtimeNanos()
        syncStatus.value = "Shared run clock started"
    }

    fun recordSharedRoundComplete() {
        check(isResearchCoordinator) { "Client 0 must record shared round times" }
        val startedAt = checkNotNull(sharedRunStartedAtNanos) {
            "Start the shared run clock first"
        }
        check(lastCompletedResearchRound > 0) {
            "Complete a successful sync round on both phones first"
        }
        check(lastCompletedResearchRound == lastRecordedSharedRound + 1) {
            "Record each successful shared round exactly once and in order"
        }
        telemetry.recordSharedRound(
            round = lastCompletedResearchRound,
            elapsedNanos = SystemClock.elapsedRealtimeNanos() - startedAt
        )
        lastRecordedSharedRound = lastCompletedResearchRound
        syncStatus.value = "Recorded shared round $lastCompletedResearchRound"
    }

    fun finishResearchRun() {
        val dataset = checkNotNull(researchDataset) { "Configure the research run first" }
        check(!isTraining && !isSyncing) { "Wait for training and synchronization to finish" }
        check(lastCompletedResearchRound == researchMaxRounds) {
            "Complete all $researchMaxRounds research rounds before final evaluation"
        }
        if (isResearchCoordinator) {
            check(sharedRunClockCompleted) {
                "Stop the shared clock after recording every round and before final evaluation"
            }
        }
        dataset.requireCompleteSplits()
        if (!researchFeaturesLoaded) reloadResearchTrainingSamples(dataset)
        val report = InferenceEvaluator(transferLearningHelper)
            .evaluate(dataset.manifestEntries("test").asSequence())
        val metrics = report.classification
        telemetry.recordFinalTest(
            round = lastCompletedResearchRound,
            sampleCount = metrics.sampleCount,
            accuracy = metrics.accuracy,
            meanCrossEntropy = metrics.meanCrossEntropy,
            macroF1 = metrics.macroF1,
            latencyP50Ms = report.latencyP50Ms,
            latencyP95Ms = report.latencyP95Ms,
            cumulativeActiveNanos = cumulativeActiveElapsedNanos
        )
        val checkpoint = File(dataset.root, "final_weights.ckpt")
        check(transferLearningHelper.saveWeights(checkpoint.absolutePath)) {
            "Could not save final research model weights"
        }
        val exportRoot = File(dataset.root, "baseline_export")
        dataset.exportDataset(exportRoot, lastCompletedResearchRound)
        File(exportRoot, "final_weights.ckpt").writeBytes(checkpoint.readBytes())
        syncStatus.value = "Final held-out test recorded"
    }

    fun finishSharedRunClock() {
        check(isResearchCoordinator) { "Client 0 must stop the shared run clock" }
        check(!isTraining && !isSyncing) { "Wait for training and synchronization to stop" }
        val startedAt = checkNotNull(sharedRunStartedAtNanos) {
            "Start the shared run clock first"
        }
        check(lastCompletedResearchRound == researchMaxRounds) {
            "Complete all $researchMaxRounds research rounds before stopping the shared clock"
        }
        check(lastRecordedSharedRound == researchMaxRounds) {
            "Record every shared round before stopping the shared clock"
        }
        val elapsedNanos = SystemClock.elapsedRealtimeNanos() - startedAt
        telemetry.recordSharedRunComplete(lastCompletedResearchRound, elapsedNanos)
        sharedRunStartedAtNanos = null
        sharedRunClockCompleted = true
        syncStatus.value = "Shared run clock stopped"
    }

    fun exportResearchDataset() {
        val dataset = checkNotNull(researchDataset) { "Configure the research run first" }
        dataset.exportDataset(File(dataset.root, "baseline_export"))
        syncStatus.value = "Research dataset exported to ${dataset.root}/baseline_export"
    }

    private fun reloadResearchTrainingSamples(dataset: ResearchRunDataset) {
        transferLearningHelper.clearTrainingSamples()
        dataset.loadFeatures("train").forEach { (sample, features) ->
            transferLearningHelper.addBottleneckSample(
                features,
                (sample.labelIndex + 1).toString()
            )
        }
        sampleCount.value = transferLearningHelper.getSampleCount()
        researchFeaturesLoaded = true
    }

    private fun updateResearchSampleSummary(dataset: ResearchRunDataset) {
        val counts = dataset.samples().groupingBy { it.split }.eachCount()
        researchSampleSummary.value =
            "Run ${dataset.runId}, client ${dataset.clientId}: " +
                "${counts["train"] ?: 0} train, " +
                "${counts["validation"] ?: 0} validation, " +
                "${counts["test"] ?: 0} test"
    }

    private fun modelAssetSha256(): String {
        val digest = MessageDigest.getInstance("SHA-256")
        activity.assets.open("model.tflite").use { input ->
            val buffer = ByteArray(8192)
            while (true) {
                val count = input.read(buffer)
                if (count < 0) break
                digest.update(buffer, 0, count)
            }
        }
        return digest.digest().joinToString("") {
            "%02x".format(Locale.ROOT, it.toInt() and 0xff)
        }
    }

    public lateinit var transferLearningHelper: TransferLearningHelper;
    init {
        transferLearningHelper = TransferLearningHelper(
            context=activity.applicationContext,
            classifierListener = activity
        )
        transferLearningHelper.trainingEpochListener = ::recordTrainingEpoch
    }

    // Manually start training (triggered by Train button)
    fun startTrainingManually() {
        if (researchDataset != null) {
            startResearchEpoch()
            return
        }

        val currentSamples = transferLearningHelper.getSampleCount()

        if (currentSamples < MIN_SAMPLES_FOR_TRAINING) {
            Log.e("WIFI", "Not enough samples to train: $currentSamples/$MIN_SAMPLES_FOR_TRAINING")
            android.widget.Toast.makeText(
                activity,
                "Need at least $MIN_SAMPLES_FOR_TRAINING samples (currently: $currentSamples)",
                android.widget.Toast.LENGTH_SHORT
            ).show()
            return
        }

        if (isSyncing) {
            android.widget.Toast.makeText(activity, "Wait for sync to finish", android.widget.Toast.LENGTH_SHORT).show()
            return
        }

        if (isTraining) {
            Log.w("WIFI", "Training already in progress")
            android.widget.Toast.makeText(activity, "Training already running", android.widget.Toast.LENGTH_SHORT).show()
            return
        }

        synchronized(measurementLock) {
            measurementRound++
            localTrainingElapsedNanos = 0L
        }
        Log.d("WIFI", "Starting training with $currentSamples samples...")
        isTraining = true

        try {
            transferLearningHelper.startTraining()
            Log.d("WIFI", "Training started successfully")
            android.widget.Toast.makeText(activity, "Training started!", android.widget.Toast.LENGTH_SHORT).show()

        } catch (e: Exception) {
            Log.e("WIFI", "Failed to start training: ${e.message}", e)
            isTraining = false
            android.widget.Toast.makeText(activity, "Training failed: ${e.message}", android.widget.Toast.LENGTH_LONG).show()
        }
    }

    private fun startResearchEpoch() {
        val dataset = checkNotNull(researchDataset)
        if (measurementRound > researchMaxRounds) {
            android.widget.Toast.makeText(
                activity,
                "The configured $researchMaxRounds-round budget is complete",
                android.widget.Toast.LENGTH_LONG
            ).show()
            return
        }
        if (isTraining || isSyncing || researchEpochReadyForSync) {
            android.widget.Toast.makeText(
                activity,
                "Finish the current epoch and sync before starting another",
                android.widget.Toast.LENGTH_LONG
            ).show()
            return
        }
        try {
            dataset.requireCompleteSplits()
        } catch (error: IllegalArgumentException) {
            android.widget.Toast.makeText(activity, error.message, android.widget.Toast.LENGTH_LONG)
                .show()
            return
        }
        if (!researchFeaturesLoaded) reloadResearchTrainingSamples(dataset)
        val currentSamples = transferLearningHelper.getSampleCount()
        if (currentSamples < MIN_SAMPLES_FOR_TRAINING) {
            android.widget.Toast.makeText(
                activity,
                "Need at least $MIN_SAMPLES_FOR_TRAINING training samples",
                android.widget.Toast.LENGTH_LONG
            ).show()
            return
        }
        if (connectedPeers.isEmpty()) {
            android.widget.Toast.makeText(
                activity,
                "Connect the two phones before a research round",
                android.widget.Toast.LENGTH_LONG
            ).show()
            return
        }

        val round = measurementRound
        val seed = researchSplitSeed.toLong() +
            (round - 1) * 10_000L + (researchClientId?.toLongOrNull() ?: 0L)
        researchHasTrained = true
        isTraining = true
        CoroutineScope(Dispatchers.IO).launch {
            try {
                transferLearningHelper.trainOneEpoch(seed)
                withContext(Dispatchers.Main) {
                    isTraining = false
                    researchEpochReadyForSync = true
                    syncStatus.value = "Round $round: one local epoch complete"
                }
            } catch (error: Exception) {
                Log.e("ResearchMetrics", "Research training failed in round $round", error)
                withContext(Dispatchers.Main) {
                    isTraining = false
                    syncStatus.value = "Research training failed"
                    android.widget.Toast.makeText(
                        activity,
                        "Research training failed: ${error.message}",
                        android.widget.Toast.LENGTH_LONG
                    ).show()
                }
            }
        }
    }

    private fun recordTrainingEpoch(durationNanos: Long, sampleCount: Int, loss: Float) {
        synchronized(measurementLock) {
            if (measurementRound == 0) measurementRound = 1
            localTrainingElapsedNanos += durationNanos
        }
        telemetry.recordTrainingEpoch(durationNanos, sampleCount, loss)
    }

    private fun beginSyncMeasurement() {
        synchronized(measurementLock) {
            if (measurementRound == 0) measurementRound = 1
            activeSyncMeasurement = ActiveSyncMeasurement(
                round = measurementRound,
                startedAtNanos = SystemClock.elapsedRealtimeNanos(),
                localTrainingNanos = localTrainingElapsedNanos,
                peerCount = connectedPeers.size
            )
        }
    }

    private fun updateSyncTrainingMeasurement() {
        synchronized(measurementLock) {
            activeSyncMeasurement?.localTrainingNanos = localTrainingElapsedNanos
        }
    }

    private fun recordOutgoingPayload(payloadBytes: Long, peerCount: Int) {
        synchronized(measurementLock) {
            activeSyncMeasurement?.let {
                it.txPayloadBytesAttempted += payloadBytes * peerCount
            }
        }
    }

    private fun recordIncomingPayload(payloadBytes: Long) {
        synchronized(measurementLock) {
            activeSyncMeasurement?.rxPayloadBytesReceived =
                (activeSyncMeasurement?.rxPayloadBytesReceived ?: 0L) + payloadBytes
        }
    }

    private fun finishSyncMeasurement(outcome: String) {
        val durationNanos = SystemClock.elapsedRealtimeNanos()
        val measurement = synchronized(measurementLock) {
            activeSyncMeasurement?.also {
                activeSyncMeasurement = null
                val syncDurationNanos = durationNanos - it.startedAtNanos
                cumulativeActiveElapsedNanos += it.localTrainingNanos + syncDurationNanos
                it.syncDurationNanos = syncDurationNanos
                it.cumulativeActiveNanos = cumulativeActiveElapsedNanos
                if (measurementRound == it.round) localTrainingElapsedNanos = 0L
            }
        } ?: return
        telemetry.recordSyncRound(
            round = measurement.round,
            syncDurationNanos = measurement.syncDurationNanos,
            localTrainingNanos = measurement.localTrainingNanos,
            txPayloadBytesAttempted = measurement.txPayloadBytesAttempted,
            rxPayloadBytesReceived = measurement.rxPayloadBytesReceived,
            peerCount = measurement.peerCount,
            cumulativeActiveNanos = measurement.cumulativeActiveNanos,
            outcome = outcome
        )
    }

    private fun recordLiveValidationMetrics() {
        val runDataset = researchDataset
        if (runDataset != null) {
            val examples = runDataset.manifestEntries("validation")
            require(examples.isNotEmpty()) { "Research validation split is empty" }
            val report = InferenceEvaluator(transferLearningHelper).evaluate(examples.asSequence())
            val scores = report.classification
            telemetry.recordValidation(
                round = measurementRound,
                sampleCount = scores.sampleCount,
                accuracy = scores.accuracy,
                meanCrossEntropy = scores.meanCrossEntropy,
                macroF1 = scores.macroF1,
                latencyP50Ms = report.latencyP50Ms,
                latencyP95Ms = report.latencyP95Ms,
                cumulativeActiveNanos = cumulativeActiveElapsedNanos
            )
            return
        }

        val datasetRoot = File(
            activity.getExternalFilesDir(null) ?: activity.filesDir,
            "inference/data/flowers"
        )
        val manifest = File(datasetRoot, "manifest.tsv")
        if (!manifest.isFile) {
            Log.i("ResearchMetrics", "No Flowers validation set found; live accuracy was not recorded.")
            return
        }

        try {
            val examples = DatasetManifest.read(datasetRoot, manifest)
                .filter { it.split == "validation" && it.partition == "iid" }
                .sortedBy { it.sampleId }
            require(examples.isNotEmpty()) { "Flowers validation split is empty" }
            val report = InferenceEvaluator(transferLearningHelper).evaluate(examples.asSequence())
            val (round, cumulativeNanos) = synchronized(measurementLock) {
                measurementRound to cumulativeActiveElapsedNanos
            }
            val scores = report.classification
            telemetry.recordValidation(
                round = round,
                sampleCount = scores.sampleCount,
                accuracy = scores.accuracy,
                meanCrossEntropy = scores.meanCrossEntropy,
                macroF1 = scores.macroF1,
                latencyP50Ms = report.latencyP50Ms,
                latencyP95Ms = report.latencyP95Ms,
                cumulativeActiveNanos = cumulativeNanos
            )
        } catch (error: IOException) {
            Log.e("ResearchMetrics", "Could not read the Flowers validation set.", error)
        } catch (error: IllegalArgumentException) {
            Log.e("ResearchMetrics", "Flowers validation data is invalid.", error)
        } catch (error: IllegalStateException) {
            Log.e("ResearchMetrics", "Could not evaluate the synced model.", error)
        }
    }

    // stop training, send weights, wait for peers, run fedavg, inject result
    fun syncWeightsWithPeers() {
        if (isSyncing) {
            android.widget.Toast.makeText(activity, "Sync already in progress", android.widget.Toast.LENGTH_SHORT).show()
            return
        }
        if (researchDataset != null && isTraining) {
            android.widget.Toast.makeText(
                activity,
                "Wait for the fixed local epoch to finish",
                android.widget.Toast.LENGTH_LONG
            ).show()
            return
        }
        if (researchDataset != null && !researchEpochReadyForSync) {
            android.widget.Toast.makeText(
                activity,
                "Train one fixed local epoch before syncing",
                android.widget.Toast.LENGTH_LONG
            ).show()
            return
        }

        beginSyncMeasurement()

        // pause training if running
        if (isTraining) {
            transferLearningHelper.pauseTraining()
            isTraining = false
        }

        isSyncing = true
        currentSyncGeneration++  // FIX #2: Increment generation for this sync attempt
        val mySyncGen = currentSyncGeneration
        syncStatus.value = "Sending weights..."
        
        // FIX #7: Use lock to prevent race condition when clearing weights during payload reception
        weightsLock.lock()
        try {
            receivedPeerWeights.clear()
            peerSampleCounts.clear()
            peerWeightTimestamps.clear()
        } finally {
            weightsLock.unlock()
        }

        // send weights to all peers
        val sent = sendModelWeights()
        updateSyncTrainingMeasurement()
        if (!sent && connectedPeers.isNotEmpty()) {
            syncStatus.value = "Send failed"
            isSyncing = false
            finishSyncMeasurement("send_failed")
            return
        }

        if (connectedPeers.isEmpty()) {
            // no peers - just keep local weights
            syncStatus.value = "No peers connected"
            isSyncing = false
            finishSyncMeasurement("no_peers")
            android.widget.Toast.makeText(activity, "No peers to sync with", android.widget.Toast.LENGTH_SHORT).show()
            return
        }

        // wait for peer weights to arrive
        waitingForPeers = true
        syncStatus.value = "Waiting for ${connectedPeers.size} peer(s)..."

        CoroutineScope(Dispatchers.IO).launch {
            val timeout = 60_000L // 60 seconds
            val startTime = System.currentTimeMillis()

            while (receivedPeerWeights.size < connectedPeers.size) {
                if (System.currentTimeMillis() - startTime > timeout) {
                    Log.w("WIFI", "Timeout waiting for peers. Got ${receivedPeerWeights.size}/${connectedPeers.size}")
                    
                    // FIX #1: Abort instead of continuing with partial data
                    waitingForPeers = false
                    // FIX #2: Only abort if this is still the current sync generation
                    if (mySyncGen == currentSyncGeneration) {
                        isSyncing = false
                        syncStatus.value = "Sync timed out (${receivedPeerWeights.size}/${connectedPeers.size} replied)"
                        finishSyncMeasurement("timeout")
                        CoroutineScope(Dispatchers.Main).launch {
                            android.widget.Toast.makeText(
                                activity,
                                "Sync timed out: only ${receivedPeerWeights.size}/${connectedPeers.size} peers responded",
                                android.widget.Toast.LENGTH_LONG
                            ).show()
                        }
                    }
                    return@launch
                }
                delay(500)
            }

            waitingForPeers = false
            // FIX #2: Only perform FedAvg if this is still the current sync generation
            if (mySyncGen == currentSyncGeneration) {
                performFedAvgAndInject()
            }
        }
    }

    // run federated averaging with local + received peer weights
    private fun performFedAvgAndInject() {
        try {
            syncStatus.value = "Running FedAvg..."

            // extract local weights
            val localWeights = transferLearningHelper.extractWeights(checkpointDir.absolutePath)
            if (localWeights == null) {
                Log.e("WIFI", "Failed to extract local weights")
                syncStatus.value = "FedAvg failed: local extract error"
                isSyncing = false
                finishSyncMeasurement("local_weight_read_failed")
                return
            }

            val allWeights = mutableListOf(localWeights)
            val allSampleCounts = mutableListOf(transferLearningHelper.getSampleCount())

            // FIX #7: Use lock to prevent race condition when iterating over weights during payload reception
            weightsLock.lock()
            try {
                // extract each peer's weights from their checkpoint files
                for ((peerId, peerFile) in receivedPeerWeights) {
                    try {
                        // FIX #4: Validate sample count exists for this peer
                        if (!peerSampleCounts.containsKey(peerId)) {
                            Log.w("WIFI", "Skipping peer $peerId: missing sample count")
                            continue
                        }

                        // FIX #5: Check if weights are stale (older than 5 minutes from sync start)
                        val weightAge = System.currentTimeMillis() - (peerWeightTimestamps[peerId] ?: 0L)
                        val staleThresholdMs = 5 * 60 * 1000L  // 5 minutes
                        if (weightAge > staleThresholdMs) {
                            Log.w("WIFI", "Skipping peer $peerId: weights are stale (${weightAge / 1000}s old)")
                            continue
                        }

                        // restore peer checkpoint into model temporarily
                        val restoreOk = transferLearningHelper.restoreWeights(peerFile.absolutePath)
                        if (!restoreOk) {
                            Log.e("WIFI", "Failed to restore peer $peerId checkpoint")
                            continue
                        }

                        val peerWeights = transferLearningHelper.extractWeights(checkpointDir.absolutePath)
                        if (peerWeights != null) {
                            allWeights.add(peerWeights)
                            allSampleCounts.add(peerSampleCounts[peerId]!!)  // Now safe to use ! since we validated
                        }
                    } catch (e: Exception) {
                        Log.e("WIFI", "Error extracting peer $peerId weights: ${e.message}")
                    }
                }
            } finally {
                weightsLock.unlock()
            }

            Log.d("WIFI", "FedAvg: ${allWeights.size} participants")

            if (allWeights.size < 2) {
                // restore our own weights back since we may have overwritten them
                val localCkpt = File(checkpointDir, "local_weights.ckpt").absolutePath
                transferLearningHelper.restoreWeights(localCkpt)
                syncStatus.value = "FedAvg skipped: not enough peers"
                isSyncing = false
                finishSyncMeasurement("not_enough_peers")
                return
            }

            // run federated averaging
            val averaged = transferLearningHelper.performFederatedAveraging(allWeights, allSampleCounts)
            if (averaged == null) {
                Log.e("WIFI", "FedAvg returned null")
                val localCkpt = File(checkpointDir, "local_weights.ckpt").absolutePath
                transferLearningHelper.restoreWeights(localCkpt)
                syncStatus.value = "FedAvg failed"
                isSyncing = false
                finishSyncMeasurement("averaging_failed")
                return
            }

            // inject averaged weights into the model
            val injected = transferLearningHelper.setWeights(averaged, checkpointDir.absolutePath)
            if (!injected) {
                Log.e("WIFI", "Failed to inject averaged weights")
                syncStatus.value = "FedAvg inject failed"
                isSyncing = false
                finishSyncMeasurement("weight_injection_failed")
                return
            }

            finishSyncMeasurement("success")
            syncStatus.value = "Checking validation images..."
            recordLiveValidationMetrics()
            if (researchDataset != null) {
                lastCompletedResearchRound = measurementRound
                researchEpochReadyForSync = false
                measurementRound++
            }
            syncStatus.value = "Synced ✓ (${allWeights.size} devices)"
            isSyncing = false

            CoroutineScope(Dispatchers.Main).launch {
                android.widget.Toast.makeText(
                    activity,
                    "FedAvg done! ${allWeights.size} devices averaged",
                    android.widget.Toast.LENGTH_SHORT
                ).show()
            }

            Log.d("WIFI", "FedAvg complete. ${allWeights.size} devices averaged.")

        } catch (e: Exception) {
            Log.e("WIFI", "FedAvg error: ${e.message}", e)
            syncStatus.value = "FedAvg error"
            isSyncing = false
            finishSyncMeasurement("error")
        }
    }

    fun sendModelWeights(): Boolean {
        if (connectedPeers.isEmpty()) {
            Log.d("WIFI", "No connected peers to send weights to")
            return false
        }

        // FIX #3: Add retry logic with exponential backoff
        val maxRetries = 3
        var lastException: Exception? = null

        for (attempt in 1..maxRetries) {
            try {
                // Step 1: Save current model weights to checkpoint file
                val checkpointPath = File(checkpointDir, "local_weights.ckpt").absolutePath
                val saveSuccess = transferLearningHelper.saveWeights(checkpointPath)

                if (!saveSuccess) {
                    Log.e("WIFI", "Attempt $attempt: Failed to save weights to checkpoint")
                    lastException = Exception("Failed to save weights")
                    if (attempt < maxRetries) {
                        Thread.sleep(100L * attempt)  // Simple backoff
                        continue
                    }
                    return false
                }

                // Step 2: Read checkpoint file as byte array
                val checkpointFile = File(checkpointPath)
                if (!checkpointFile.exists()) {
                    Log.e("WIFI", "Attempt $attempt: Checkpoint file not found after save")
                    lastException = Exception("Checkpoint file not found")
                    if (attempt < maxRetries) {
                        Thread.sleep(100L * attempt)
                        continue
                    }
                    return false
                }

                val weightBytes = checkpointFile.readBytes()
                val sampleCount = transferLearningHelper.getSampleCount()

                val payload = researchRunId?.let { runId ->
                    ResearchWeightPayloadCodec.encode(
                        ResearchWeightPayload(
                            runId = runId,
                            clientId = checkNotNull(researchClientId),
                            splitSeed = researchSplitSeed,
                            maxRounds = researchMaxRounds,
                            modelAssetSha256 = researchModelAssetSha256,
                            round = measurementRound,
                            sampleCount = sampleCount,
                            weights = weightBytes
                        )
                    )
                } ?: java.nio.ByteBuffer.allocate(4 + weightBytes.size)
                    .order(java.nio.ByteOrder.BIG_ENDIAN)
                    .putInt(sampleCount)
                    .put(weightBytes)
                    .array()

                Log.d("WIFI", "Attempt $attempt: Sending ${payload.size} bytes (4 header + ${weightBytes.size} weights, $sampleCount samples)")
                recordOutgoingPayload(payload.size.toLong(), connectedPeers.size)

                connectionsClient.sendPayload(
                    connectedPeers,
                    Payload.fromBytes(payload)
                ).addOnCompleteListener { task ->
                    if (task.isSuccessful) {
                        Log.d("WIFI", "Model weights sent successfully to ${connectedPeers.size} peer(s)")
                    } else if (task.exception != null) {
                        Log.e("WIFI", "Failed to send weights: ${task.exception!!.message}")
                    }
                }

                return true

            } catch (e: Exception) {
                Log.e("WIFI", "Attempt $attempt: Error sending model weights: ${e.message}")
                lastException = e
                if (attempt < maxRetries) {
                    val backoffMs = 100L * (1 shl (attempt - 1))  // Exponential: 100ms, 200ms, 400ms
                    Log.d("WIFI", "Retrying in ${backoffMs}ms...")
                    Thread.sleep(backoffMs)
                }
            }
        }

        Log.e("WIFI", "Failed to send weights after $maxRetries attempts: ${lastException?.message}")
        return false
    }

    private val STRATEGY = Strategy.P2P_STAR
    val endpointDiscoveryCallback = object : EndpointDiscoveryCallback() {
        override fun onEndpointFound(endpointId: String, info: DiscoveredEndpointInfo) {
            Log.d("WIFI","Client Found")
            Log.d("WIFI",endpointId)
            Log.d("WIFI",info.toString())
            peers.add(endpointId)


            peerMap.put(endpointId,info)


        }

        override fun onEndpointLost(endpointId: String) {
            peers.remove(endpointId);
            connectedPeers.remove(endpointId);
            peerMap.remove(endpointId);
        }
    }
    fun xstartAdvertising(codeName: String) {
        myCodeName = "TA$codeName"
        val options = AdvertisingOptions.Builder().setStrategy(STRATEGY).build()
        connectionsClient.startAdvertising(
            myCodeName,
            packageName,
            connectionLifecycleCallback,
            options
        ).addOnCompleteListener {
            if (it.isSuccessful) {
                Log.d("WIFI", "KT Advertising")
            } else if (it.exception != null) {
                Log.d("WIFI", "Exception Occured Advertising:${it.exception!!.message}")
            }
        }
    }

    fun connectPeer(endpointId: String) {
        connectionsClient.requestConnection(myCodeName, endpointId, connectionLifecycleCallback).addOnCompleteListener {
            if(it.isSuccessful){
                Log.d("WIFI","Requested Connection")
                connectedPeers.add(endpointId)
            }else if(it.exception!=null){
                Log.d("WIFI","Exception Occured Requesting:${it.exception!!.message}")
            }

        }
    }
    fun xstartDiscovery() {
        val options = DiscoveryOptions.Builder().setStrategy(STRATEGY).build()
        connectionsClient.startDiscovery(packageName, endpointDiscoveryCallback, options).addOnCompleteListener {
            if (it.isSuccessful) {
                Log.d("WIFI", "KT Discovery Successful")
            } else if (it.exception != null) {
                Log.d("WIFI", "Exception Occured Discovery:${it.exception!!.message}")
            }
        }
    }

    val connectionLifecycleCallback = object : ConnectionLifecycleCallback() {
        override fun onConnectionInitiated(endpointId: String, info: ConnectionInfo) {
            Log.d("WIFI", "Connection Accepted ${info.endpointName}")
            connectionsClient.acceptConnection(endpointId, payloadCallback)
        }
        private val payloadCallback: PayloadCallback = object : PayloadCallback() {
            override fun onPayloadReceived(endpointId: String, payload: Payload) {
                Log.d("WIFI","PAYLOAD RECEIVED from $endpointId");

                // OLD: Image reception (replaced below)
                /*
                payload.asBytes()?.let {
                   Log.d("WIFI",String(it, UTF_8));
//                    weightInitialized.put(endpointId,Weights.fromParcableString(String(it, UTF_8)))
                    val bmp = BitmapFactory.decodeByteArray(it, 0, it.size)
                    //TODO Update with real values
                    transferLearningHelper.addSample(bmp,"1",0);
                    sampleCount.value=transferLearningHelper.getSampleCount()
                }
//                transferLearningHelper.startTraining();
//
//                Timer("Stopping Training", false).schedule(1500) {
//                    transferLearningHelper.pauseTraining()
//                }

//                finalVal.value=Weights.calculateWeights(weightInitialized.values.plus(currentWeight.value) as List<Weights>)
                */

                // parse sample count (first 4 bytes) + checkpoint bytes
                payload.asBytes()?.let { rawBytes ->
                    recordIncomingPayload(rawBytes.size.toLong())
                    try {
                        storeReceivedWeights(endpointId, rawBytes)
                    } catch (e: Exception) {
                        Log.e("WIFI", "Failed to save peer weights: ${e.message}", e)
                    }
                }

            }

            override fun onPayloadTransferUpdate(endpointId: String, update: PayloadTransferUpdate) {
            }
        }

        override fun onConnectionResult(endpointId: String, result: ConnectionResolution) {
            if (result.status.isSuccess) {
                connectedPeers.add(endpointId);
                connectionsClient.stopAdvertising()
                connectionsClient.stopDiscovery()
//                opponentEndpointId = endpointId
//                binding.opponentName.text = opponentName
//                binding.status.text = "Connected"
//                setGameControllerEnabled(true) // we can start playing
            }
        }

        override fun onDisconnected(endpointId: String) {
            resetGame()
        }
    }

    private fun storeReceivedWeights(endpointId: String, rawBytes: ByteArray) {
        val researchPayload = ResearchWeightPayloadCodec.decode(rawBytes)
        val peerSamples: Int
        val weightBytes: ByteArray
        if (researchPayload != null) {
            val activeRunId = researchRunId
                ?: throw IllegalArgumentException("Research weights received outside a configured run")
            val expectedPeerId = if (researchClientId == "0") "1" else "0"
            require(researchPayload.runId == activeRunId) {
                "Peer run ID ${researchPayload.runId} does not match local run $activeRunId"
            }
            require(researchPayload.clientId == expectedPeerId) {
                "Expected peer client $expectedPeerId, received ${researchPayload.clientId}"
            }
            require(researchPayload.splitSeed == researchSplitSeed) {
                "Peer split seed does not match local experiment"
            }
            require(researchPayload.maxRounds == researchMaxRounds) {
                "Peer training budget does not match local experiment"
            }
            require(researchPayload.modelAssetSha256 == researchModelAssetSha256) {
                "Peer model asset does not match local model"
            }
            require(researchPayload.round == measurementRound) {
                "Peer round ${researchPayload.round} does not match local round $measurementRound"
            }
            peerSamples = researchPayload.sampleCount
            weightBytes = researchPayload.weights
        } else {
            require(researchRunId == null) {
                "Research mode requires both phones to send run-tagged model weights"
            }
            require(rawBytes.size >= 5) { "Payload too small: ${rawBytes.size} bytes" }
            val buffer = java.nio.ByteBuffer.wrap(rawBytes, 0, 4)
                .order(java.nio.ByteOrder.BIG_ENDIAN)
            peerSamples = buffer.int
            weightBytes = rawBytes.copyOfRange(4, rawBytes.size)
            require(peerSamples > 0) { "Peer sample count must be positive" }
        }

        val peerCheckpointFile = File(checkpointDir, "peer_${endpointId}_weights.ckpt")
        peerCheckpointFile.writeBytes(weightBytes)
        Log.d("WIFI", "Peer $endpointId: $peerSamples samples, ${weightBytes.size} weight bytes")
        weightsLock.lock()
        try {
            receivedPeerWeights[endpointId] = peerCheckpointFile
            peerSampleCounts[endpointId] = peerSamples
            peerWeightTimestamps[endpointId] = System.currentTimeMillis()
        } finally {
            weightsLock.unlock()
        }
        if (!isSyncing && !waitingForPeers) {
            Log.d("WIFI", "Received peer weights outside sync. Stored for next sync.")
        }
    }

    private fun resetGame() {
        // reset data
    }

    private lateinit var connectionsClient: ConnectionsClient
    init{
        connectionsClient = Nearby.getConnectionsClient(activity)
    }
}