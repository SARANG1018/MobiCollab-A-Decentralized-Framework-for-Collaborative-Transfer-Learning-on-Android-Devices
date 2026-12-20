package com.fyp.collaborite.inference

import android.content.Context
import android.graphics.Bitmap
import java.io.ByteArrayOutputStream
import java.io.DataInputStream
import java.io.DataOutputStream
import java.io.File
import java.io.FileInputStream
import java.io.FileOutputStream
import java.security.MessageDigest
import java.nio.file.AtomicMoveNotSupportedException
import java.nio.file.Files
import java.nio.file.StandardCopyOption
import java.time.Instant
import java.util.Locale
import java.util.zip.GZIPInputStream
import java.util.zip.GZIPOutputStream

data class ResearchRunSample(
    val sampleId: String,
    val runId: String,
    val clientId: String,
    val split: String,
    val labelIndex: Int,
    val imageFile: File,
    val featureFile: File,
    val rotationDegrees: Int,
    val capturedAtUtc: String,
    val imageSha256: String,
    val featureSha256: String
)

class ResearchRunDataset(
    context: Context,
    val runId: String,
    val clientId: String,
    private val splitSeed: Int,
    private val maxRounds: Int,
    private val modelAssetSha256: String
) {
    val root: File = File(
        context.getExternalFilesDir(null) ?: context.filesDir,
        "research_runs/$runId/client-$clientId"
    )
    private val imageDirectory = File(root, "images")
    private val featureDirectory = File(root, "features")
    private val manifestFile = File(root, "research_manifest.tsv")
    private val runInfoFile = File(root, "run_info.txt")

    init {
        require(RUN_ID_PATTERN.matches(runId)) { "Run ID may contain only letters, digits, dot, underscore, or hyphen" }
        require(CLIENT_ID_PATTERN.matches(clientId)) { "Client ID may contain only letters, digits, dot, underscore, or hyphen" }
        require(maxRounds > 0) { "Maximum rounds must be positive" }
        check(imageDirectory.mkdirs() || imageDirectory.isDirectory) {
            "Could not create research image directory: $imageDirectory"
        }
        check(featureDirectory.mkdirs() || featureDirectory.isDirectory) {
            "Could not create research feature directory: $featureDirectory"
        }
        if (!manifestFile.exists()) {
            writeManifest(emptyList())
        } else {
            validateExistingConfiguration()
        }
        writeRunInfo()
    }

    private fun validateExistingConfiguration() {
        require(runInfoFile.isFile) { "Existing research run is missing its metadata file" }
        val values = runInfoFile.readLines(Charsets.UTF_8).associate { line ->
            val separator = line.indexOf('=')
            require(separator > 0) { "Malformed research run metadata: $line" }
            line.substring(0, separator) to line.substring(separator + 1)
        }
        require(values["run_id"] == runId && values["client_id"] == clientId) {
            "Existing research data belongs to a different run or client"
        }
        require(values["split_seed"] == splitSeed.toString()) {
            "Existing research data uses a different split seed"
        }
        require(values["max_rounds"] == maxRounds.toString()) {
            "Existing research data uses a different round budget"
        }
        require(values["model_sha256"] == modelAssetSha256) {
            "Existing research data uses a different model asset"
        }
    }

    @Synchronized
    fun addCapture(
        bitmap: Bitmap,
        rotationDegrees: Int,
        labelIndex: Int,
        bottleneck: FloatArray
    ): ResearchRunSample {
        require(labelIndex in 0..3) { "Class index must be between 0 and 3" }
        require(bottleneck.isNotEmpty() && bottleneck.all(Float::isFinite)) {
            "Training features must be non-empty and finite"
        }

        val imageBytes = ByteArrayOutputStream().use { output ->
            check(bitmap.compress(Bitmap.CompressFormat.JPEG, JPEG_QUALITY, output)) {
                "Could not encode captured image"
            }
            output.toByteArray()
        }
        val imageHash = sha256(imageBytes)
        val sampleId = "$clientId-${imageHash.take(16)}"
        val imageFile = File(imageDirectory, "$sampleId.jpg")
        val featureFile = File(featureDirectory, "$sampleId.f32.gz")
        require(!imageFile.exists()) { "Duplicate captured image for this client: $sampleId" }

        try {
            writeAtomically(imageFile, imageBytes)
            val featureHash = writeFeatures(featureFile, bottleneck)
            val record = ResearchRunSample(
                sampleId = sampleId,
                runId = runId,
                clientId = clientId,
                split = "pending",
                labelIndex = labelIndex,
                imageFile = imageFile,
                featureFile = featureFile,
                rotationDegrees = rotationDegrees,
                capturedAtUtc = Instant.now().toString(),
                imageSha256 = imageHash,
                featureSha256 = featureHash
            )
            val updated = assignSplits(readManifest() + record)
            writeManifest(updated)
            writeRunInfo(root, updated, null)
            return updated.single { it.sampleId == sampleId }
        } catch (error: Exception) {
            imageFile.delete()
            featureFile.delete()
            throw error
        }
    }

    @Synchronized
    fun samples(): List<ResearchRunSample> = readManifest()

    @Synchronized
    fun manifestEntries(split: String): List<DatasetManifestEntry> =
        readManifest()
            .filter { it.split == split }
            .sortedBy { it.sampleId }
            .map {
                DatasetManifestEntry(
                    sampleId = it.sampleId,
                    split = it.split,
                    partition = "iid",
                    clientId = it.clientId,
                    labelIndex = it.labelIndex,
                    imageFile = it.imageFile,
                    rotationDegrees = it.rotationDegrees,
                    featureFile = it.featureFile
                )
            }

    @Synchronized
    fun loadFeatures(split: String = "train"): List<Pair<ResearchRunSample, FloatArray>> =
        readManifest()
            .filter { it.split == split }
            .sortedBy { it.sampleId }
            .map { it to readFeatureVector(it.featureFile) }

    @Synchronized
    fun requireCompleteSplits() {
        val entries = readManifest()
        require(entries.isNotEmpty()) { "This run has no captured samples" }
        val labelsBySplit = entries.groupBy { it.split }.mapValues { (_, rows) ->
            rows.map { it.labelIndex }.toSet()
        }
        val expectedLabels = (0..3).toSet()
        require(labelsBySplit["train"] == expectedLabels) {
            "Every class must have training examples"
        }
        require(labelsBySplit["validation"] == expectedLabels) {
            "Capture enough images to put every class in validation"
        }
        require(labelsBySplit["test"] == expectedLabels) {
            "Capture enough images to put every class in the held-out test split"
        }
    }

    @Synchronized
    fun exportDataset(destination: File, completedRounds: Int? = null) {
        val entries = readManifest()
        require(entries.isNotEmpty()) { "This run has no captured samples to export" }
        check(destination.mkdirs() || destination.isDirectory) {
            "Could not create export directory: $destination"
        }
        val destinationImages = File(destination, "images")
        val destinationFeatures = File(destination, "features")
        check(destinationImages.mkdirs() || destinationImages.isDirectory) {
            "Could not create exported image directory: $destinationImages"
        }
        check(destinationFeatures.mkdirs() || destinationFeatures.isDirectory) {
            "Could not create exported feature directory: $destinationFeatures"
        }
        val rows = entries.sortedBy { it.sampleId }.map { sample ->
            require(sha256(sample.imageFile.readBytes()) == sample.imageSha256) {
                "Captured image hash mismatch for ${sample.sampleId}"
            }
            require(sha256(sample.featureFile.readBytes()) == sample.featureSha256) {
                "Saved feature hash mismatch for ${sample.sampleId}"
            }
            val exportedImage = File(destinationImages, "${sample.sampleId}.jpg")
            sample.imageFile.copyTo(exportedImage, overwrite = true)
            val exportedFeature = File(destinationFeatures, sample.featureFile.name)
            sample.featureFile.copyTo(
                exportedFeature,
                overwrite = true
            )
            listOf(
                sample.sampleId,
                sample.split,
                "iid",
                sample.clientId,
                sample.labelIndex.toString(),
                "images/${sample.sampleId}.jpg",
                sample.rotationDegrees.toString(),
                "features/${sample.featureFile.name}"
            ).joinToString("\t")
        }
        File(destination, "manifest.tsv").writeText(
            listOf(DATASET_MANIFEST_FEATURES_HEADER).plus(rows).joinToString("\n") + "\n",
            Charsets.UTF_8
        )
        manifestFile.copyTo(File(destination, "research_manifest.tsv"), overwrite = true)
        writeRunInfo(destination, entries, completedRounds)
    }

    private fun writeRunInfo() = writeRunInfo(root, readManifest(), null)

    private fun writeRunInfo(
        destination: File,
        entries: List<ResearchRunSample>,
        completedRounds: Int?
    ) {
        File(destination, "run_info.txt").writeText(
            listOfNotNull(
                "run_id=$runId",
                "client_id=$clientId",
                "split_seed=$splitSeed",
                "local_epochs_per_round=1",
                "max_rounds=$maxRounds",
                "model_sha256=$modelAssetSha256",
                "samples=${entries.size}",
                "train_samples=${entries.count { it.split == "train" }}",
                "validation_samples=${entries.count { it.split == "validation" }}",
                "test_samples=${entries.count { it.split == "test" }}",
                completedRounds?.let { "completed_rounds=$it" }
            ).joinToString("\n") + "\n",
            Charsets.UTF_8
        )
    }

    private fun assignSplits(entries: List<ResearchRunSample>): List<ResearchRunSample> {
        val splitBySampleId = ResearchSplitAssigner.assign(
            entries.map { ResearchSplitCandidate(it.sampleId, it.labelIndex) },
            splitSeed
        )
        return entries.map { sample ->
            sample.copy(split = splitBySampleId.getValue(sample.sampleId))
        }.sortedBy { it.sampleId }
    }

    private fun readManifest(): List<ResearchRunSample> {
        val lines = manifestFile.readLines(Charsets.UTF_8)
        require(lines.firstOrNull() == RESEARCH_MANIFEST_HEADER) {
            "Unexpected research manifest header: $manifestFile"
        }
        return lines.drop(1).filter { it.isNotBlank() }.mapIndexed { index, line ->
            val fields = line.split('\t')
            require(fields.size == MANIFEST_FIELD_COUNT) {
                "Research manifest row ${index + 2} must have $MANIFEST_FIELD_COUNT fields"
            }
            require(fields[1] == runId && fields[2] == clientId) {
                "Research manifest contains a different run or client ID"
            }
            val image = safeChild(fields[5])
            val feature = safeChild(fields[6])
            require(image.isFile && feature.isFile) {
                "Research manifest row ${index + 2} references a missing image or feature file"
            }
            ResearchRunSample(
                sampleId = fields[0],
                runId = fields[1],
                clientId = fields[2],
                split = fields[3],
                labelIndex = fields[4].toIntOrNull()
                    ?: throw IllegalArgumentException("Invalid label index on row ${index + 2}"),
                imageFile = image,
                featureFile = feature,
                rotationDegrees = fields[7].toIntOrNull()
                    ?: throw IllegalArgumentException("Invalid image rotation on row ${index + 2}"),
                capturedAtUtc = fields[8],
                imageSha256 = fields[9],
                featureSha256 = fields[10]
            )
        }
    }

    private fun writeManifest(entries: List<ResearchRunSample>) {
        val rows = entries.sortedBy { it.sampleId }.map { sample ->
            listOf(
                sample.sampleId,
                sample.runId,
                sample.clientId,
                sample.split,
                sample.labelIndex.toString(),
                root.toPath().relativize(sample.imageFile.toPath()).toString().replace('\\', '/'),
                root.toPath().relativize(sample.featureFile.toPath()).toString().replace('\\', '/'),
                sample.rotationDegrees.toString(),
                sample.capturedAtUtc,
                sample.imageSha256,
                sample.featureSha256
            ).joinToString("\t")
        }
        val content = listOf(RESEARCH_MANIFEST_HEADER).plus(rows).joinToString("\n") + "\n"
        val temporary = File(root, "research_manifest.tsv.tmp")
        temporary.writeText(content, Charsets.UTF_8)
        moveAtomically(temporary, manifestFile)
    }

    private fun writeFeatures(file: File, features: FloatArray): String {
        val temporary = File(file.parentFile, "${file.name}.tmp")
        GZIPOutputStream(FileOutputStream(temporary)).use { compressed ->
            DataOutputStream(compressed).use { output ->
                output.writeInt(FEATURE_FILE_MAGIC)
                output.writeInt(features.size)
                features.forEach(output::writeFloat)
            }
        }
        moveAtomically(temporary, file)
        return sha256(file.readBytes())
    }

    private fun writeAtomically(file: File, bytes: ByteArray) {
        val temporary = File(file.parentFile, "${file.name}.tmp")
        FileOutputStream(temporary).use { output ->
            output.write(bytes)
            output.fd.sync()
        }
        moveAtomically(temporary, file)
    }

    private fun moveAtomically(source: File, destination: File) {
        try {
            Files.move(
                source.toPath(),
                destination.toPath(),
                StandardCopyOption.ATOMIC_MOVE,
                StandardCopyOption.REPLACE_EXISTING
            )
        } catch (_: AtomicMoveNotSupportedException) {
            Files.move(
                source.toPath(),
                destination.toPath(),
                StandardCopyOption.REPLACE_EXISTING
            )
        }
    }

    private fun safeChild(relativePath: String): File {
        val canonicalRoot = root.canonicalFile.toPath()
        val child = File(root, relativePath).canonicalFile
        require(child.toPath().startsWith(canonicalRoot)) {
            "Manifest path escapes research run directory: $relativePath"
        }
        return child
    }

    private fun sha256(bytes: ByteArray): String =
        MessageDigest.getInstance("SHA-256").digest(bytes).joinToString("") {
            String.format(Locale.ROOT, "%02x", it.toInt() and 0xff)
        }

    companion object {
        private const val JPEG_QUALITY = 95
        private const val FEATURE_FILE_MAGIC = 0x4D424E31
        private const val MAX_FEATURES = 1_000_000
        private const val MANIFEST_FIELD_COUNT = 11
        const val DATASET_MANIFEST_HEADER =
            "sample_id\tsplit\tpartition\tclient_id\tlabel_index\trelative_path"
        private const val DATASET_MANIFEST_ROTATION_HEADER =
            "$DATASET_MANIFEST_HEADER\trotation_degrees"
        private const val DATASET_MANIFEST_FEATURES_HEADER =
            "$DATASET_MANIFEST_ROTATION_HEADER\tfeature_path"
        private const val RESEARCH_MANIFEST_HEADER =
            "sample_id\trun_id\tclient_id\tsplit\tlabel_index\timage_path\tfeature_path\t" +
                "rotation_degrees\tcaptured_at_utc\timage_sha256\tfeature_sha256"
        private val RUN_ID_PATTERN = Regex("[A-Za-z0-9._-]{1,80}")
        private val CLIENT_ID_PATTERN = Regex("[A-Za-z0-9._-]{1,40}")

        fun readFeatureVector(file: File): FloatArray =
            GZIPInputStream(FileInputStream(file)).use { compressed ->
                DataInputStream(compressed).use { input ->
                    check(input.readInt() == FEATURE_FILE_MAGIC) {
                        "Unsupported feature file format: $file"
                    }
                    val count = input.readInt()
                    require(count > 0 && count <= MAX_FEATURES) {
                        "Invalid feature count $count in $file"
                    }
                    FloatArray(count) { input.readFloat() }.also {
                        require(it.all(Float::isFinite)) {
                            "Non-finite training features in $file"
                        }
                        require(input.read() == -1) {
                            "Unexpected trailing bytes in $file"
                        }
                    }
                }
            }
    }
}
