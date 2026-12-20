package com.fyp.collaborite.inference

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class ClassificationMetricsCalculatorTest {
    @Test
    fun calculatesMetricsFromKnownPredictions() {
        val metrics = ClassificationMetricsCalculator.calculate(
            labels = intArrayOf(0, 1, 1, 2),
            probabilities = listOf(
                floatArrayOf(0.7f, 0.1f, 0.1f, 0.1f),
                floatArrayOf(0.1f, 0.8f, 0.05f, 0.05f),
                floatArrayOf(0.6f, 0.2f, 0.1f, 0.1f),
                floatArrayOf(0.1f, 0.1f, 0.7f, 0.1f)
            )
        )

        assertEquals(4, metrics.sampleCount)
        assertEquals(0.75, metrics.accuracy, 1e-12)
        assertEquals(0.6364828379, metrics.meanCrossEntropy, 1e-6)
        assertEquals(0.625, metrics.macroPrecision, 1e-12)
        assertEquals(0.625, metrics.macroRecall, 1e-12)
        assertEquals(0.5833333333, metrics.macroF1, 1e-6)
        assertEquals(
            listOf(
                listOf(1, 0, 0, 0),
                listOf(1, 1, 0, 0),
                listOf(0, 0, 1, 0),
                listOf(0, 0, 0, 0)
            ),
            metrics.confusionMatrix
        )
        assertEquals(listOf(1, 2, 1, 0), metrics.perClass.map { it.support })
    }

    @Test
    fun clipsZeroProbabilityForFiniteCrossEntropy() {
        val metrics = ClassificationMetricsCalculator.calculate(
            labels = intArrayOf(0),
            probabilities = listOf(floatArrayOf(0f, 0.4f, 0.6f, 0f))
        )

        assertTrue(metrics.meanCrossEntropy.isFinite())
        assertEquals(-kotlin.math.ln(1e-7), metrics.meanCrossEntropy, 1e-12)
    }

    @Test(expected = IllegalArgumentException::class)
    fun rejectsProbabilityVectorsThatDoNotSumToOne() {
        ClassificationMetricsCalculator.calculate(
            labels = intArrayOf(0),
            probabilities = listOf(floatArrayOf(0.5f, 0.5f, 0f, 0.5f))
        )
    }

    @Test(expected = IllegalArgumentException::class)
    fun rejectsMismatchedExampleCounts() {
        ClassificationMetricsCalculator.calculate(
            labels = intArrayOf(0, 1),
            probabilities = listOf(floatArrayOf(0.5f, 0.5f))
        )
    }
}
