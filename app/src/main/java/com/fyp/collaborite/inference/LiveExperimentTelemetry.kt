package com.fyp.collaborite.inference

import android.content.Context
import android.os.Build
import android.util.Log
import java.io.File
import java.io.FileOutputStream
import java.io.IOException
import java.time.Instant
import java.util.Locale

class LiveExperimentTelemetry(
    context: Context,
    private val outputFile: File = File(
        context.getExternalFilesDir(null) ?: context.filesDir,
        "inference/results/live_metrics.csv"
    )
) {
    private val pendingRows = mutableListOf<String>()
    private var trainingEpochCount = 0
    private var trainingElapsedNanos = 0L
    private var trainingSampleCount = 0
    private var trainingLossTotal = 0.0

    @Synchronized
    fun recordTrainingEpoch(durationNanos: Long, sampleCount: Int, loss: Float) {
        trainingEpochCount++
        trainingElapsedNanos += durationNanos
        trainingSampleCount = sampleCount
        trainingLossTotal += loss
    }

    @Synchronized
    fun recordSyncRound(
        round: Int,
        syncDurationNanos: Long,
        localTrainingNanos: Long,
        txPayloadBytesAttempted: Long,
        rxPayloadBytesReceived: Long,
        peerCount: Int,
        cumulativeActiveNanos: Long,
        outcome: String
    ) {
        val syncDurationMs = nanosToMs(syncDurationNanos)
        if (trainingEpochCount > 0) {
            pendingRows.add(
                row(
                    event = "local_training",
                    round = round,
                    epoch = trainingEpochCount,
                    durationMs = nanosToMs(trainingElapsedNanos),
                    trainingSamples = trainingSampleCount,
                    trainingLoss = trainingLossTotal / trainingEpochCount
                )
            )
        }
        pendingRows.add(
            row(
                event = "sync_round",
                round = round,
                durationMs = syncDurationMs,
                localTrainingMs = nanosToMs(localTrainingNanos),
                syncMs = syncDurationMs,
                activeRoundMs = nanosToMs(localTrainingNanos) + syncDurationMs,
                txPayloadBytesAttempted = txPayloadBytesAttempted,
                rxPayloadBytesReceived = rxPayloadBytesReceived,
                peerCount = peerCount,
                cumulativeActiveMs =
                    nanosToMs(cumulativeActiveNanos),
                outcome = outcome
            )
        )
        trainingEpochCount = 0
        trainingElapsedNanos = 0L
        trainingSampleCount = 0
        trainingLossTotal = 0.0
        flushPendingRows()
    }

    @Synchronized
    fun recordValidation(
        round: Int,
        sampleCount: Int,
        accuracy: Double,
        meanCrossEntropy: Double,
        macroF1: Double,
        latencyP50Ms: Double,
        latencyP95Ms: Double,
        cumulativeActiveNanos: Long
    ) {
        pendingRows.add(
            row(
                event = "validation",
                round = round,
                cumulativeActiveMs = nanosToMs(cumulativeActiveNanos),
                validationSamples = sampleCount,
                validationAccuracy = accuracy,
                validationCrossEntropy = meanCrossEntropy,
                validationMacroF1 = macroF1,
                inferenceP50Ms = latencyP50Ms,
                inferenceP95Ms = latencyP95Ms
            )
        )
        flushPendingRows()
    }

    private fun row(
        event: String,
        round: Int,
        epoch: Int = 0,
        durationMs: Double = 0.0,
        localTrainingMs: Double = 0.0,
        syncMs: Double = 0.0,
        activeRoundMs: Double = 0.0,
        txPayloadBytesAttempted: Long = 0,
        rxPayloadBytesReceived: Long = 0,
        cumulativeActiveMs: Double = 0.0,
        peerCount: Int = 0,
        trainingSamples: Int = 0,
        trainingLoss: Double = Double.NaN,
        validationSamples: Int = 0,
        validationAccuracy: Double = Double.NaN,
        validationCrossEntropy: Double = Double.NaN,
        validationMacroF1: Double = Double.NaN,
        inferenceP50Ms: Double = Double.NaN,
        inferenceP95Ms: Double = Double.NaN,
        outcome: String = ""
    ): String = listOf(
        csv(Instant.now().toString()),
        csv(Build.MANUFACTURER),
        csv(Build.MODEL),
        Build.VERSION.SDK_INT.toString(),
        event,
        round.toString(),
        epoch.toString(),
        decimal(durationMs),
        decimal(localTrainingMs),
        decimal(syncMs),
        decimal(activeRoundMs),
        txPayloadBytesAttempted.toString(),
        rxPayloadBytesReceived.toString(),
        peerCount.toString(),
        trainingSamples.toString(),
        if (trainingLoss.isNaN()) "" else decimal(trainingLoss),
        decimal(cumulativeActiveMs),
        validationSamples.toString(),
        if (validationAccuracy.isNaN()) "" else decimal(validationAccuracy),
        if (validationCrossEntropy.isNaN()) "" else decimal(validationCrossEntropy),
        if (validationMacroF1.isNaN()) "" else decimal(validationMacroF1),
        if (inferenceP50Ms.isNaN()) "" else decimal(inferenceP50Ms),
        if (inferenceP95Ms.isNaN()) "" else decimal(inferenceP95Ms),
        csv(outcome)
    ).joinToString(",")

    private fun flushPendingRows() {
        try {
            check(outputFile.parentFile?.let { it.mkdirs() || it.isDirectory } == true) {
                "Could not create telemetry directory: ${outputFile.parent}"
            }
            FileOutputStream(outputFile, true).bufferedWriter(Charsets.UTF_8).use { writer ->
                if (outputFile.length() == 0L) {
                    writer.appendLine(
                        "timestamp_utc,manufacturer,device_model,android_api,event,round,epoch," +
                            "duration_ms,local_training_ms,sync_ms,active_round_ms," +
                            "tx_payload_bytes_attempted,rx_payload_bytes_received,peer_count," +
                            "training_samples,training_loss,cumulative_active_ms," +
                            "validation_samples,validation_accuracy,validation_cross_entropy," +
                            "validation_macro_f1,inference_p50_ms,inference_p95_ms,outcome"
                    )
                }
                pendingRows.forEach(writer::appendLine)
                writer.flush()
            }
            pendingRows.clear()
        } catch (error: IOException) {
            Log.e(TAG, "Could not write live experiment measurements to $outputFile", error)
        } catch (error: IllegalStateException) {
            Log.e(TAG, error.message ?: "Could not create telemetry directory", error)
        }
    }

    private fun nanosToMs(value: Long): Double = value / NANOS_PER_MILLISECOND

    private fun decimal(value: Double): String = "%.6f".format(Locale.US, value)

    private fun csv(value: String): String = "\"${value.replace("\"", "\"\"")}\""

    companion object {
        private const val TAG = "ResearchMetrics"
        private const val NANOS_PER_MILLISECOND = 1_000_000.0
    }
}
