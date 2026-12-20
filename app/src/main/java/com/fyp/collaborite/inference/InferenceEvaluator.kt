package com.fyp.collaborite.inference

import android.graphics.BitmapFactory
import android.os.SystemClock
import org.tensorflow.lite.examples.modelpersonalization.TransferLearningHelper
import kotlin.math.ceil

data class InferencePrediction(
    val sampleId: String,
    val trueClassIndex: Int,
    val predictedClassIndex: Int,
    val probabilities: List<Double>,
    val latencyMs: Double
)

data class InferenceEvaluationReport(
    val classification: ClassificationMetrics,
    val latencyP50Ms: Double,
    val latencyP95Ms: Double,
    val predictions: List<InferencePrediction>
)

class InferenceEvaluator(private val model: TransferLearningHelper) {
    fun evaluate(examples: Sequence<DatasetManifestEntry>): InferenceEvaluationReport {
        val exampleList = examples.toList()
        require(exampleList.isNotEmpty()) { "At least one inference example is required" }

        val warmupBitmap = BitmapFactory.decodeFile(exampleList.first().imageFile.absolutePath)
            ?: throw IllegalArgumentException("Could not decode warm-up image ${exampleList.first().imageFile}")
        try {
            check(
                model.classify(warmupBitmap, exampleList.first().rotationDegrees) != null
            ) { "Warm-up inference returned no result" }
        } finally {
            warmupBitmap.recycle()
        }

        val labels = mutableListOf<Int>()
        val probabilityRows = mutableListOf<FloatArray>()
        val latenciesNanos = mutableListOf<Long>()
        val predictions = mutableListOf<InferencePrediction>()

        exampleList.forEach { example ->
            val bitmap = BitmapFactory.decodeFile(example.imageFile.absolutePath)
                ?: throw IllegalArgumentException("Could not decode image ${example.imageFile}")

            val (categories, latencyNanos) = try {
                val startedAt = SystemClock.elapsedRealtimeNanos()
                val result = model.classify(bitmap, example.rotationDegrees)
                    ?: throw IllegalStateException("Model returned no result for ${example.sampleId}")
                result to (SystemClock.elapsedRealtimeNanos() - startedAt)
            } finally {
                bitmap.recycle()
            }

            val probabilities = FloatArray(CLASS_COUNT)
            val seen = BooleanArray(CLASS_COUNT)
            categories.forEach { category ->
                val classIndex = category.label.toIntOrNull()?.minus(1)
                    ?: throw IllegalStateException("Unexpected model label: ${category.label}")
                require(classIndex in 0 until CLASS_COUNT) {
                    "Model returned an out-of-range label: ${category.label}"
                }
                require(!seen[classIndex]) { "Model returned a duplicate class label" }
                probabilities[classIndex] = category.score
                seen[classIndex] = true
            }
            check(seen.all { it }) { "Model did not return scores for all four classes" }

            val predictedClass = probabilities.indices.maxBy { probabilities[it] }
            labels.add(example.labelIndex)
            probabilityRows.add(probabilities)
            latenciesNanos.add(latencyNanos)
            predictions.add(
                InferencePrediction(
                    sampleId = example.sampleId,
                    trueClassIndex = example.labelIndex,
                    predictedClassIndex = predictedClass,
                    probabilities = probabilities.map(Float::toDouble),
                    latencyMs = latencyNanos / NANOS_PER_MILLISECOND
                )
            )
        }

        val classification = ClassificationMetricsCalculator.calculate(labels.toIntArray(), probabilityRows)
        val sortedLatencies = latenciesNanos.sorted()
        return InferenceEvaluationReport(
            classification = classification,
            latencyP50Ms = percentile(sortedLatencies, 0.50) / NANOS_PER_MILLISECOND,
            latencyP95Ms = percentile(sortedLatencies, 0.95) / NANOS_PER_MILLISECOND,
            predictions = predictions
        )
    }

    companion object {
        private const val CLASS_COUNT = 4
        private const val NANOS_PER_MILLISECOND = 1_000_000.0

        private fun percentile(sortedValues: List<Long>, percentile: Double): Long {
            require(sortedValues.isNotEmpty()) { "At least one inference is required" }
            val rank = ceil(percentile * sortedValues.size).toInt().coerceAtLeast(1)
            return sortedValues[rank - 1]
        }
    }
}

fun writePredictionsCsv(file: java.io.File, predictions: List<InferencePrediction>) {
    file.parentFile?.mkdirs()
    file.bufferedWriter(Charsets.UTF_8).use { writer ->
        writer.appendLine(
            "sample_id,true_class,predicted_class,p0,p1,p2,p3,inference_latency_ms"
        )
        predictions.forEach { prediction ->
            val scores = prediction.probabilities.joinToString(",") { "%.9f".format(java.util.Locale.US, it) }
            writer.appendLine(
                "${csvCell(prediction.sampleId)},${prediction.trueClassIndex}," +
                    "${prediction.predictedClassIndex},$scores," +
                    "%.6f".format(java.util.Locale.US, prediction.latencyMs)
            )
        }
    }
}

private fun csvCell(value: String): String =
    "\"${value.replace("\"", "\"\"")}\""
