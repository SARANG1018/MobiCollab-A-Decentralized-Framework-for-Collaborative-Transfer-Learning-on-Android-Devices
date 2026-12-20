package com.fyp.collaborite.inference

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotEquals
import org.junit.Test

class ResearchSplitAssignerTest {
    @Test
    fun assignsExactClassBalancedSplitsDeterministically() {
        val samples = (0..3).flatMap { label ->
            (0 until 100).map { index ->
                ResearchSplitCandidate("class-$label-sample-$index", label)
            }
        }

        val first = ResearchSplitAssigner.assign(samples, seed = 42)
        val second = ResearchSplitAssigner.assign(samples.reversed(), seed = 42)

        assertEquals(first, second)
        (0..3).forEach { label ->
            val counts = samples.filter { it.labelIndex == label }
                .groupingBy { first.getValue(it.sampleId) }
                .eachCount()
            assertEquals(mapOf("train" to 70, "validation" to 15, "test" to 15), counts)
        }
    }

    @Test
    fun changesAssignmentWhenSplitSeedChanges() {
        val samples = (0 until 40).map { index ->
            ResearchSplitCandidate("sample-$index", index % 4)
        }

        assertNotEquals(
            ResearchSplitAssigner.assign(samples, seed = 42),
            ResearchSplitAssigner.assign(samples, seed = 43)
        )
    }
}
