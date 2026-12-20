package com.fyp.collaborite.distributed.wifi

import java.io.ByteArrayInputStream
import java.io.ByteArrayOutputStream
import java.io.DataInputStream
import java.io.DataOutputStream

data class ResearchWeightPayload(
    val runId: String,
    val clientId: String,
    val splitSeed: Int,
    val maxRounds: Int,
    val modelAssetSha256: String,
    val round: Int,
    val sampleCount: Int,
    val weights: ByteArray
)

object ResearchWeightPayloadCodec {
    private const val MAGIC = 0x4D4F4249
    private const val VERSION = 1
    private const val MAX_RUN_ID_LENGTH = 80
    private const val MAX_CLIENT_ID_LENGTH = 40
    private const val MAX_WEIGHT_BYTES = 16 * 1024 * 1024

    fun encode(payload: ResearchWeightPayload): ByteArray {
        require(payload.runId.length in 1..MAX_RUN_ID_LENGTH)
        require(payload.clientId == "0" || payload.clientId == "1")
        require(payload.maxRounds > 0)
        require(MODEL_HASH_PATTERN.matches(payload.modelAssetSha256))
        require(payload.round > 0)
        require(payload.sampleCount > 0)
        require(payload.weights.isNotEmpty() && payload.weights.size <= MAX_WEIGHT_BYTES)

        return ByteArrayOutputStream().use { buffer ->
            DataOutputStream(buffer).use { output ->
                output.writeInt(MAGIC)
                output.writeInt(VERSION)
                output.writeUTF(payload.runId)
                output.writeUTF(payload.clientId)
                output.writeInt(payload.splitSeed)
                output.writeInt(payload.maxRounds)
                output.writeUTF(payload.modelAssetSha256)
                output.writeInt(payload.round)
                output.writeInt(payload.sampleCount)
                output.writeInt(payload.weights.size)
                output.write(payload.weights)
            }
            buffer.toByteArray()
        }
    }

    fun decode(bytes: ByteArray): ResearchWeightPayload? {
        if (bytes.size < Int.SIZE_BYTES || readMagic(bytes) != MAGIC) return null
        return DataInputStream(ByteArrayInputStream(bytes)).use { input ->
            check(input.readInt() == MAGIC)
            require(input.readInt() == VERSION) { "Unsupported research weight payload version" }
            val runId = input.readUTF()
            val clientId = input.readUTF()
            val splitSeed = input.readInt()
            val maxRounds = input.readInt()
            val modelAssetSha256 = input.readUTF()
            val round = input.readInt()
            val sampleCount = input.readInt()
            val weightByteCount = input.readInt()
            require(runId.length in 1..MAX_RUN_ID_LENGTH) { "Invalid research run ID" }
            require(clientId == "0" || clientId == "1") { "Invalid research client ID" }
            require(maxRounds > 0) { "Invalid maximum round count" }
            require(MODEL_HASH_PATTERN.matches(modelAssetSha256)) { "Invalid model asset hash" }
            require(round > 0 && sampleCount > 0) { "Invalid research round or sample count" }
            require(weightByteCount in 1..MAX_WEIGHT_BYTES) { "Invalid model payload size" }
            require(input.available() == weightByteCount) { "Research payload length does not match header" }
            val weights = ByteArray(weightByteCount)
            input.readFully(weights)
            ResearchWeightPayload(
                runId,
                clientId,
                splitSeed,
                maxRounds,
                modelAssetSha256,
                round,
                sampleCount,
                weights
            )
        }
    }

    private fun readMagic(bytes: ByteArray): Int =
        DataInputStream(ByteArrayInputStream(bytes, 0, Int.SIZE_BYTES)).use { it.readInt() }

    private val MODEL_HASH_PATTERN = Regex("[0-9a-f]{64}")
}
