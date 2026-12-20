package com.fyp.collaborite.inference

import kotlin.math.abs
import kotlin.math.ln
import kotlin.math.max

data class PerClassMetrics(
    val classIndex: Int,
    val precision: Double,
    val recall: Double,
    val f1: Double,
    val support: Int
)

data class ClassificationMetrics(
    val sampleCount: Int,
    val accuracy: Double,
    val meanCrossEntropy: Double,
    val macroPrecision: Double,
    val macroRecall: Double,
    val macroF1: Double,
    val perClass: List<PerClassMetrics>,
    val confusionMatrix: List<List<Int>>
)

object ClassificationMetricsCalculator {
    private const val MIN_PROBABILITY = 1e-7
    private const val PROBABILITY_SUM_TOLERANCE = 1e-3

    fun calculate(
        labels: IntArray,
        probabilities: List<FloatArray>
    ): ClassificationMetrics {
        require(labels.isNotEmpty()) { "At least one labeled example is required" }
        require(probabilities.size == labels.size) {
            "Expected one probability vector per label"
        }

        val classCount = probabilities.first().size
        require(classCount > 1) { "At least two classes are required" }
        require(labels.all { it in 0 until classCount }) {
            "Labels must be valid class indices"
        }

        val confusion = Array(classCount) { IntArray(classCount) }
        var correct = 0
        var crossEntropyTotal = 0.0

        labels.indices.forEach { sampleIndex ->
            val row = probabilities[sampleIndex]
            require(row.size == classCount) { "Probability vectors must have equal lengths" }
            require(row.all { it.isFinite() && it in 0f..1f }) {
                "Probabilities must be finite values between zero and one"
            }

            val probabilitySum = row.sumOf { it.toDouble() }
            require(abs(probabilitySum - 1.0) <= PROBABILITY_SUM_TOLERANCE) {
                "Each probability vector must sum to one"
            }

            var predictedClass = 0
            for (classIndex in 1 until classCount) {
                if (row[classIndex] > row[predictedClass]) {
                    predictedClass = classIndex
                }
            }

            val actualClass = labels[sampleIndex]
            confusion[actualClass][predictedClass]++
            if (predictedClass == actualClass) correct++
            crossEntropyTotal -= ln(max(row[actualClass].toDouble(), MIN_PROBABILITY))
        }

        val perClass = (0 until classCount).map { classIndex ->
            val truePositive = confusion[classIndex][classIndex].toDouble()
            val predictedCount = (0 until classCount).sumOf { confusion[it][classIndex] }
            val support = confusion[classIndex].sum()
            val precision = if (predictedCount == 0) 0.0 else truePositive / predictedCount
            val recall = if (support == 0) 0.0 else truePositive / support
            val f1 = if (precision + recall == 0.0) {
                0.0
            } else {
                2.0 * precision * recall / (precision + recall)
            }

            PerClassMetrics(classIndex, precision, recall, f1, support)
        }

        return ClassificationMetrics(
            sampleCount = labels.size,
            accuracy = correct.toDouble() / labels.size,
            meanCrossEntropy = crossEntropyTotal / labels.size,
            macroPrecision = perClass.map { it.precision }.average(),
            macroRecall = perClass.map { it.recall }.average(),
            macroF1 = perClass.map { it.f1 }.average(),
            perClass = perClass,
            confusionMatrix = confusion.map { it.toList() }
        )
    }
}
