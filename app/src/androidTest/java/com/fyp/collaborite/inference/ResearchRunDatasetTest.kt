package com.fyp.collaborite.inference

import android.graphics.Bitmap
import android.graphics.Color
import androidx.test.platform.app.InstrumentationRegistry
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File

class ResearchRunDatasetTest {
    @Test
    fun persistsCaptureFeaturesAndExportManifest() {
        val context = InstrumentationRegistry.getInstrumentation().targetContext
        val runId = "dataset-test-${System.currentTimeMillis()}"
        val runRoot = File(
            context.getExternalFilesDir(null) ?: context.filesDir,
            "research_runs/$runId/client-0"
        )
        val dataset = ResearchRunDataset(
            context = context,
            runId = runId,
            clientId = "0",
            splitSeed = 42,
            maxRounds = 1,
            modelAssetSha256 = "a".repeat(64)
        )
        val bitmap = Bitmap.createBitmap(32, 32, Bitmap.Config.ARGB_8888).apply {
            eraseColor(Color.RED)
        }

        try {
            val sample = dataset.addCapture(
                bitmap = bitmap,
                rotationDegrees = 90,
                labelIndex = 2,
                bottleneck = floatArrayOf(0.25f, 0.5f, 0.75f)
            )
            val restored = dataset.samples().single()
            assertEquals(sample.sampleId, restored.sampleId)
            assertTrue(restored.imageFile.isFile)
            assertTrue(restored.featureFile.isFile)
            assertArrayEquals(
                floatArrayOf(0.25f, 0.5f, 0.75f),
                ResearchRunDataset.readFeatureVector(restored.featureFile),
                0f
            )

            val export = File(runRoot, "baseline_export")
            dataset.exportDataset(export)
            val entry = DatasetManifest.read(export, File(export, "manifest.tsv")).single()
            assertEquals(sample.sampleId, entry.sampleId)
            assertEquals(2, entry.labelIndex)
            assertEquals(90, entry.rotationDegrees)
            assertTrue(entry.imageFile.isFile)
            assertTrue(requireNotNull(entry.featureFile).isFile)
        } finally {
            bitmap.recycle()
            runRoot.deleteRecursively()
        }
    }
}
