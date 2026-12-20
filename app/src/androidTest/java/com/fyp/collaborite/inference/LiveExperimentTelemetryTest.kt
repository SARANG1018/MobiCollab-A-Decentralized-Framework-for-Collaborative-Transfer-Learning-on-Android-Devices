package com.fyp.collaborite.inference

import androidx.test.platform.app.InstrumentationRegistry
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File

class LiveExperimentTelemetryTest {
    @Test
    fun writesTrainingSyncAndValidationRows() {
        val context = InstrumentationRegistry.getInstrumentation().targetContext
        val outputFile = File(
            context.cacheDir,
            "live_metrics_test_${System.currentTimeMillis()}.csv"
        )
        val previousLineCount = if (outputFile.isFile) outputFile.readLines().size else 1
        val round = (System.currentTimeMillis() % Int.MAX_VALUE).toInt()
        val telemetry = LiveExperimentTelemetry(
            context,
            outputFile,
            runId = "run-42",
            clientId = "0",
            splitSeed = 42
        )

        telemetry.recordCapture("sample-a", 0, "train", 20_000_000L, 10_000_000L)
        telemetry.recordTrainingEpoch(12_000_000L, 80, 0.75f)
        telemetry.recordSyncRound(
            round = round,
            syncDurationNanos = 5_000_000L,
            localTrainingNanos = 12_000_000L,
            txPayloadBytesAttempted = 1024,
            rxPayloadBytesReceived = 2048,
            peerCount = 1,
            cumulativeActiveNanos = 17_000_000L,
            outcome = "success"
        )
        telemetry.recordValidation(
            round = round,
            sampleCount = 80,
            accuracy = 0.75,
            meanCrossEntropy = 0.4,
            macroF1 = 0.7,
            latencyP50Ms = 45.0,
            latencyP95Ms = 90.0,
            cumulativeActiveNanos = 17_000_000L
        )
        telemetry.recordFinalTest(
            round = round,
            sampleCount = 40,
            accuracy = 0.8,
            meanCrossEntropy = 0.3,
            macroF1 = 0.78,
            latencyP50Ms = 43.0,
            latencyP95Ms = 85.0,
            cumulativeActiveNanos = 17_000_000L
        )
        telemetry.recordSharedRound(round, 25_000_000L)
        telemetry.recordSharedRunComplete(round, 25_000_000L)

        val rows = outputFile.readLines().drop(previousLineCount)
        assertEquals(7, rows.size)
        assertTrue(rows.all { it.startsWith("\"run-42\",\"0\",42,") })
        assertTrue(rows[1].contains(",local_training,$round,1,12.000000"))
        assertTrue(rows[2].contains(",sync_round,$round,0,5.000000"))
        assertTrue(rows[3].contains(",validation,$round,0,0.000000"))
        assertTrue(rows[4].contains(",final_test,$round,0,0.000000"))
        assertTrue(rows[5].contains(",shared_round_complete,$round,0,25.000000"))
        assertTrue(rows[6].contains(",shared_run_complete,$round,0,25.000000"))
        rows.forEach { assertEquals(32, it.split(',').size) }
        assertTrue(outputFile.delete())
    }
}
