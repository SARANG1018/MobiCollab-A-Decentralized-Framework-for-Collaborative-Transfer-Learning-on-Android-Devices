package com.fyp.collaborite.inference

import java.security.MessageDigest

internal data class ResearchSplitCandidate(
    val sampleId: String,
    val labelIndex: Int
)

internal object ResearchSplitAssigner {
    fun assign(samples: List<ResearchSplitCandidate>, seed: Int): Map<String, String> {
        require(samples.map { it.sampleId }.toSet().size == samples.size) {
            "Research sample IDs must be unique"
        }
        require(samples.all { it.labelIndex in 0..3 }) {
            "Research labels must be between 0 and 3"
        }

        return samples.groupBy { it.labelIndex }.values.flatMap { classSamples ->
            val ordered = classSamples.sortedBy {
                sha256("$seed:${it.sampleId}")
            }
            val trainEnd = ordered.size * TRAIN_PERCENT / 100
            val validationEnd = trainEnd + ordered.size * VALIDATION_PERCENT / 100
            ordered.mapIndexed { index, sample ->
                sample.sampleId to when {
                    index < trainEnd -> "train"
                    index < validationEnd -> "validation"
                    else -> "test"
                }
            }
        }.toMap()
    }

    private fun sha256(value: String): String =
        MessageDigest.getInstance("SHA-256")
            .digest(value.toByteArray(Charsets.UTF_8))
            .joinToString("") { "%02x".format(it.toInt() and 0xff) }

    private const val TRAIN_PERCENT = 70
    private const val VALIDATION_PERCENT = 15
}
