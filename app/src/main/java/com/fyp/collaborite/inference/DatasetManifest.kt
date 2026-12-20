package com.fyp.collaborite.inference

import java.io.File

data class DatasetManifestEntry(
    val sampleId: String,
    val split: String,
    val partition: String,
    val clientId: String,
    val labelIndex: Int,
    val imageFile: File
)

object DatasetManifest {
    private const val HEADER =
        "sample_id\tsplit\tpartition\tclient_id\tlabel_index\trelative_path"
    private val allowedSplits = setOf("train", "validation", "test")

    fun read(root: File, manifestFile: File): List<DatasetManifestEntry> {
        require(root.isDirectory) { "Dataset root does not exist: $root" }
        require(manifestFile.isFile) { "Dataset manifest does not exist: $manifestFile" }

        val lines = manifestFile.readLines(Charsets.UTF_8)
        require(lines.firstOrNull() == HEADER) { "Unexpected dataset manifest header" }

        val canonicalRoot = root.canonicalFile.toPath()
        val entries = lines.drop(1).filter { it.isNotBlank() }.mapIndexed { index, line ->
            val fields = line.split('\t')
            require(fields.size == 6) {
                "Manifest line ${index + 2} must contain six tab-separated fields"
            }

            val sampleId = fields[0]
            val split = fields[1]
            val partition = fields[2]
            val clientId = fields[3]
            val labelText = fields[4]
            val relativePath = fields[5]
            require(sampleId.isNotBlank()) { "Manifest line ${index + 2} has an empty sample ID" }
            require(split in allowedSplits) {
                "Manifest line ${index + 2} has an unsupported split: $split"
            }
            require(partition.isNotBlank() && clientId.isNotBlank()) {
                "Manifest line ${index + 2} has an empty partition or client ID"
            }

            val labelIndex = labelText.toIntOrNull()
                ?: throw IllegalArgumentException("Invalid label index on line ${index + 2}")
            require(labelIndex in 0..3) {
                "Label index on line ${index + 2} must be between 0 and 3"
            }

            val imageFile = File(root, relativePath).canonicalFile
            require(imageFile.toPath().startsWith(canonicalRoot)) {
                "Image path escapes the dataset root on line ${index + 2}"
            }
            require(imageFile.isFile) { "Image file does not exist: $imageFile" }

            DatasetManifestEntry(
                sampleId = sampleId,
                split = split,
                partition = partition,
                clientId = clientId,
                labelIndex = labelIndex,
                imageFile = imageFile
            )
        }

        require(entries.isNotEmpty()) { "Dataset manifest contains no examples" }
        return entries
    }
}
