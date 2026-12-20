package com.fyp.collaborite.inference

import java.io.File

data class DatasetManifestEntry(
    val sampleId: String,
    val split: String,
    val partition: String,
    val clientId: String,
    val labelIndex: Int,
    val imageFile: File,
    val rotationDegrees: Int = 0,
    val featureFile: File? = null
)

object DatasetManifest {
    private const val HEADER =
        "sample_id\tsplit\tpartition\tclient_id\tlabel_index\trelative_path"
    private const val ROTATION_HEADER = "$HEADER\trotation_degrees"
    private const val ROTATION_FEATURE_HEADER =
        "$ROTATION_HEADER\tfeature_path"
    private val allowedSplits = setOf("train", "validation", "test")

    fun read(root: File, manifestFile: File): List<DatasetManifestEntry> {
        require(root.isDirectory) { "Dataset root does not exist: $root" }
        require(manifestFile.isFile) { "Dataset manifest does not exist: $manifestFile" }

        val lines = manifestFile.readLines(Charsets.UTF_8)
        val header = lines.firstOrNull()
        require(header == HEADER || header == ROTATION_HEADER ||
            header == ROTATION_FEATURE_HEADER
        ) {
            "Unexpected dataset manifest header"
        }

        val canonicalRoot = root.canonicalFile.toPath()
        val entries = lines.drop(1).filter { it.isNotBlank() }.mapIndexed { index, line ->
            val fields = line.split('\t')
            require(fields.size == 6 || fields.size == 7 || fields.size == 8) {
                "Manifest line ${index + 2} must contain six, seven, or eight fields"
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

            val rotationDegrees = if (fields.size == 7) {
                fields[6].toIntOrNull()
                    ?: throw IllegalArgumentException("Invalid rotation on manifest line ${index + 2}")
            } else if (fields.size == 8) {
                fields[6].toIntOrNull()
                    ?: throw IllegalArgumentException("Invalid rotation on manifest line ${index + 2}")
            } else {
                0
            }
            val featureFile = if (fields.size == 8) {
                val feature = File(root, fields[7]).canonicalFile
                require(feature.toPath().startsWith(canonicalRoot)) {
                    "Feature path escapes the dataset root on line ${index + 2}"
                }
                require(feature.isFile) {
                    "Feature file does not exist on line ${index + 2}: $feature"
                }
                feature
            } else {
                null
            }
            DatasetManifestEntry(
                sampleId = sampleId,
                split = split,
                partition = partition,
                clientId = clientId,
                labelIndex = labelIndex,
                imageFile = imageFile,
                rotationDegrees = rotationDegrees,
                featureFile = featureFile
            )
        }

        require(entries.isNotEmpty()) { "Dataset manifest contains no examples" }
        return entries
    }
}
