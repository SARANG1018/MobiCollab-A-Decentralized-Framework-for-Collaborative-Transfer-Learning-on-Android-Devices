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
        val telemetry = LiveExperimentTelemetry(context, outputFile)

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

        val rows = outputFile.readLines().drop(previousLineCount)
        assertEquals(3, rows.size)
        assertTrue(rows[0].contains(",local_training,$round,1,12.000000"))
        assertTrue(rows[1].contains(",sync_round,$round,0,5.000000"))
        assertTrue(rows[2].contains(",validation,$round,0,0.000000"))
        rows.forEach { assertEquals(24, it.split(',').size) }
        assertTrue(outputFile.delete())
    }
}
