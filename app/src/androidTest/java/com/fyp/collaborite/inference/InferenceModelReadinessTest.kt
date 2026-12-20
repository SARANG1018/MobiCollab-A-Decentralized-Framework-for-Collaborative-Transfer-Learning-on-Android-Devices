package com.fyp.collaborite.inference

import android.graphics.Bitmap
import android.graphics.Color
import android.util.Log
import androidx.test.core.app.ApplicationProvider
import androidx.test.ext.junit.runners.AndroidJUnit4
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith
import org.tensorflow.lite.examples.modelpersonalization.TransferLearningHelper
import org.tensorflow.lite.support.label.Category
import java.io.File
import kotlin.math.abs

@RunWith(AndroidJUnit4::class)
class InferenceModelReadinessTest {
    @Test
    fun inferenceReturnsFourFiniteClassScores() {
        val listener = CapturingListener()
        val helper = TransferLearningHelper(
            context = ApplicationProvider.getApplicationContext(),
            classifierListener = listener
        )

        try {
            helper.classify(
                Bitmap.createBitmap(224, 224, Bitmap.Config.ARGB_8888),
                0
            )

            val results = listener.results
            assertNotNull("Inference did not return results", results)
            assertEquals(4, results!!.size)
            assertEquals(setOf("1", "2", "3", "4"), results.map { it.label }.toSet())
            assertTrue(results.all { it.score.isFinite() })
            assertTrue(results.all { it.score in 0f..1f })
            assertTrue(abs(results.sumOf { it.score.toDouble() } - 1.0) <= 1e-3)
            Log.i(
                "InferenceModelReadiness",
                "scores=${results.map { it.score }}, sum=${results.sumOf { it.score.toDouble() }}"
            )
        } finally {
            helper.close()
        }
    }

    @Test
    fun independentlyLoadedModelsStartWithMatchingTrainableWeights() {
        val context = ApplicationProvider.getApplicationContext<android.content.Context>()
        val first = TransferLearningHelper(context = context, classifierListener = null)
        val second = TransferLearningHelper(context = context, classifierListener = null)
        val directory = File(context.cacheDir, "initial_model_weight_test").apply {
            mkdirs()
        }
        val firstDirectory = File(directory, "first").apply { mkdirs() }
        val secondDirectory = File(directory, "second").apply { mkdirs() }

        try {
            val firstWeights = first.extractWeights(firstDirectory.absolutePath)
            val secondWeights = second.extractWeights(secondDirectory.absolutePath)

            assertNotNull("Could not read first model weights", firstWeights)
            assertNotNull("Could not read second model weights", secondWeights)

            val firstModelWeights = firstWeights!!
            val secondModelWeights = secondWeights!!
            val maxWeightDifference = firstModelWeights.ws.indices.maxOf { row ->
                firstModelWeights.ws[row].indices.maxOf { column ->
                    abs(firstModelWeights.ws[row][column] - secondModelWeights.ws[row][column])
                }
            }
            val maxBiasDifference = firstModelWeights.bs.indices.maxOf { index ->
                abs(firstModelWeights.bs[index] - secondModelWeights.bs[index])
            }

            assertTrue("Initial weights differ by $maxWeightDifference", maxWeightDifference <= 1e-6f)
            assertTrue("Initial biases differ by $maxBiasDifference", maxBiasDifference <= 1e-6f)
        } finally {
            first.close()
            second.close()
            directory.deleteRecursively()
        }
    }

    @Test
    fun oneTrainingEpochProducesFiniteLossAndUpdatesWeights() {
        val context = ApplicationProvider.getApplicationContext<android.content.Context>()
        val helper = TransferLearningHelper(context = context, classifierListener = null)
        val directory = File(context.cacheDir, "one_training_epoch_test").apply {
            mkdirs()
        }
        val colors = listOf(Color.RED, Color.GREEN, Color.BLUE, Color.YELLOW)

        try {
            repeat(20) { index ->
                val bitmap = Bitmap.createBitmap(224, 224, Bitmap.Config.ARGB_8888)
                bitmap.eraseColor(colors[index % colors.size])
                helper.addSample(bitmap, ((index % colors.size) + 1).toString(), 0)
                bitmap.recycle()
            }

            val before = helper.extractWeights(directory.absolutePath)
            assertNotNull("Could not read weights before training", before)

            val loss = helper.trainOneEpoch(seed = 42L)
            val after = helper.extractWeights(directory.absolutePath)
            assertNotNull("Could not read weights after training", after)
            assertTrue("Training loss is not finite: $loss", loss.isFinite())

            val beforeModelWeights = before!!
            val afterModelWeights = after!!
            val beforeWeights = beforeModelWeights.ws
            val afterWeights = afterModelWeights.ws
            val maxWeightChange = beforeWeights.indices.maxOf { row ->
                beforeWeights[row].indices.maxOf { column ->
                    abs(beforeWeights[row][column] - afterWeights[row][column])
                }
            }
            val maxBiasChange = beforeModelWeights.bs.indices.maxOf { index ->
                abs(beforeModelWeights.bs[index] - afterModelWeights.bs[index])
            }
            assertTrue("Training did not change model weights", maxWeightChange > 0f)
            assertTrue("Training did not change model biases", maxBiasChange > 0f)
        } finally {
            helper.close()
            directory.deleteRecursively()
        }
    }

    private class CapturingListener : TransferLearningHelper.ClassifierListener {
        var results: List<Category>? = null

        override fun onError(error: String) {
            throw AssertionError(error)
        }

        override fun onResults(results: List<Category>?, inferenceTime: Long) {
            this.results = results
        }

        override fun onLossResults(lossNumber: Float) = Unit
    }
}
