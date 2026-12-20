package com.fyp.collaborite.distributed.wifi

import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Test

class ResearchWeightPayloadCodecTest {
    @Test
    fun roundTripPreservesRunIdentityAndWeights() {
        val original = ResearchWeightPayload(
            runId = "flowers-pilot-42",
            clientId = "1",
            splitSeed = 42,
            maxRounds = 5,
            modelAssetSha256 = "a".repeat(64),
            round = 3,
            sampleCount = 56,
            weights = byteArrayOf(0, 1, -1, 42)
        )

        val decoded = ResearchWeightPayloadCodec.decode(
            ResearchWeightPayloadCodec.encode(original)
        )!!

        assertEquals(original.runId, decoded.runId)
        assertEquals(original.clientId, decoded.clientId)
        assertEquals(original.splitSeed, decoded.splitSeed)
        assertEquals(original.maxRounds, decoded.maxRounds)
        assertEquals(original.modelAssetSha256, decoded.modelAssetSha256)
        assertEquals(original.round, decoded.round)
        assertEquals(original.sampleCount, decoded.sampleCount)
        assertArrayEquals(original.weights, decoded.weights)
    }

    @Test
    fun returnsNullForLegacyWeightPayload() {
        assertNull(ResearchWeightPayloadCodec.decode(byteArrayOf(0, 0, 0, 20, 1)))
    }
}
