package com.fyp.collaborite.inference

import android.content.Context
import android.graphics.BitmapFactory
import android.os.Build
import android.os.SystemClock
import androidx.test.platform.app.InstrumentationRegistry
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Assume.assumeTrue
import org.junit.Test
import org.tensorflow.lite.examples.modelpersonalization.TransferLearningHelper
import java.io.File
import java.security.MessageDigest
import java.util.Locale

class FederatedInferenceExperimentTest {
    @Test
    fun initializeExternalDatasetStorage() {
        val arguments = InstrumentationRegistry.getArguments()
        val datasetName = arguments.getString("dataset")
        assumeTrue("Dataset setup is invoked only by the experiment script", !datasetName.isNullOrBlank())
        val validDatasetName = requireNotNull(datasetName)
        require(validDatasetName in setOf("cifar10-smoke", "flowers", "captured"))

        val context = InstrumentationRegistry.getInstrumentation().targetContext
        val datasetRoot = File(
            context.getExternalFilesDir(null),
            "inference/data/$validDatasetName"
        )
        check(datasetRoot.mkdirs() || datasetRoot.isDirectory) {
            "Could not create external dataset directory: $datasetRoot"
        }
    }

    @Test
    fun runDatasetExperiment() {
        val arguments = InstrumentationRegistry.getArguments()
        val datasetRootArgument = arguments.getString("datasetRoot")
        val datasetNameArgument = arguments.getString("dataset")
        assumeTrue(
            "Dataset experiment is invoked only by the experiment script",
            !datasetRootArgument.isNullOrBlank() && !datasetNameArgument.isNullOrBlank()
        )
        val datasetRoot = File(datasetRootArgument!!)
        val datasetName = datasetNameArgument!!
        require(datasetName in setOf("cifar10-smoke", "flowers", "captured")) {
            "Unsupported dataset name: $datasetName"
        }
        val federatedWeightsPath = arguments.getString("federatedWeightsPath")
            ?.takeIf { it.isNotBlank() }
            ?.let(::File)
        if (datasetName == "captured") {
            require(federatedWeightsPath != null) {
                "Captured phone comparison requires final federated weights"
            }
        }
        val partition = requireArgument(arguments.getString("partition"), "partition")
        if (datasetName == "captured") {
            require(partition == "iid") {
                "Captured phone comparison uses the merged IID data manifest"
            }
        }
        val seed = arguments.getString("seed")?.let {
            it.toLongOrNull() ?: error("Invalid seed: $it")
        } ?: 42L
        val splitSeed = arguments.getString("splitSeed")?.let {
            it.toIntOrNull() ?: error("Invalid split seed: $it")
        } ?: 42
        val rounds = arguments.getString("rounds")?.let {
            it.toIntOrNull() ?: error("Invalid rounds: $it")
        } ?: 3
        val resultTag = arguments.getString("resultTag")
            ?.takeIf { it.isNotBlank() }
            ?: "$datasetName-$partition-seed$seed"
        require(resultTag.matches(Regex("[A-Za-z0-9._-]{1,120}"))) {
            "Invalid result tag: $resultTag"
        }
        require(partition in setOf("iid", "label_skew"))
        require(rounds > 0) { "rounds must be positive" }

        val entries = DatasetManifest.read(datasetRoot, File(datasetRoot, "manifest.tsv"))
        val trainingByClient = entries
            .filter { it.split == "train" && it.partition == partition }
            .groupBy { it.clientId }
            .mapValues { (_, examples) -> examples.sortedBy { it.sampleId } }
        val testExamples = entries
            .filter { it.split == "test" && it.partition == partition }
            .sortedBy { it.sampleId }
        val validationExamples = entries
            .filter { it.split == "validation" && it.partition == partition }
            .sortedBy { it.sampleId }
        assertEquals(setOf("0", "1"), trainingByClient.keys)
        assertTrue(testExamples.isNotEmpty())
        assertTrue(
            "Validation data is required for round-by-round checks",
            validationExamples.isNotEmpty()
        )

        val context = InstrumentationRegistry.getInstrumentation().targetContext
        val resultRoot = File(
            context.getExternalFilesDir(null),
            "inference/results/$resultTag"
        )
        check(resultRoot.mkdirs() || resultRoot.isDirectory) {
            "Could not create results directory: $resultRoot"
        }

        val metrics = mutableListOf<String>()
        val roundMetrics = mutableListOf<String>()
        val trainingLosses = mutableListOf<String>()

        runUntrained(context, resultRoot, testExamples, partition, metrics)
        runLocalOnly(
            context,
            resultRoot,
            trainingByClient,
            validationExamples,
            testExamples,
            partition,
            rounds,
            seed,
            metrics,
            roundMetrics,
            trainingLosses
        )
        runFedAvg(
            context,
            resultRoot,
            trainingByClient,
            validationExamples,
            testExamples,
            partition,
            rounds,
            seed,
            metrics,
            roundMetrics,
            trainingLosses
        )
        if (federatedWeightsPath != null) {
            require(federatedWeightsPath.isFile) {
                "Final federated weights do not exist: $federatedWeightsPath"
            }
            runPhoneFedAvg(
                context,
                resultRoot,
                federatedWeightsPath,
                testExamples,
                partition,
                rounds,
                trainingByClient.values.sumOf { it.size },
                metrics
            )
        }
        runPooled(
            context,
            resultRoot,
            trainingByClient.values.flatten().sortedBy { it.sampleId },
            validationExamples,
            testExamples,
            partition,
            rounds,
            seed,
            metrics,
            roundMetrics,
            trainingLosses
        )

        File(resultRoot, "metrics.csv").writeText(
            listOf(
                "dataset,partition,experiment,client_id,rounds,train_samples,test_samples," +
                    "accuracy,mean_cross_entropy,macro_precision,macro_recall,macro_f1," +
                    "latency_p50_ms,latency_p95_ms"
            ).plus(metrics).joinToString("\n") + "\n"
        )
        File(resultRoot, "training_loss.csv").writeText(
            listOf("experiment,client_id,round,mean_training_loss")
                .plus(trainingLosses).joinToString("\n") + "\n"
        )
        File(resultRoot, "round_metrics.csv").writeText(
            listOf(
                "dataset,partition,experiment,client_id,round,local_training_ms," +
                    "aggregation_ms,round_elapsed_ms,cumulative_elapsed_ms," +
                    "validation_accuracy,validation_mean_cross_entropy,validation_macro_f1"
            ).plus(roundMetrics).joinToString("\n") + "\n"
        )
        val appVersion = context.packageManager.getPackageInfo(context.packageName, 0).versionName
        val runInfoLines = mutableListOf(
                "dataset=$datasetName",
                "partition=$partition",
                "seed=$seed",
                "result_tag=$resultTag",
                "split_seed=$splitSeed",
                "rounds=$rounds",
                "validation_samples=${validationExamples.size}",
                "test_samples=${testExamples.size}",
                "device_manufacturer=${Build.MANUFACTURER}",
                "device_model=${Build.MODEL}",
                "device_name=${Build.DEVICE}",
                "device_hardware=${Build.HARDWARE}",
                "android_release=${Build.VERSION.RELEASE}",
                "android_api=${Build.VERSION.SDK_INT}",
                "app_version=$appVersion",
                "model_sha256=${modelAssetSha256(context)}"
            )
        federatedWeightsPath?.let {
            runInfoLines += "phone_fedavg_weights_sha256=${sha256File(it)}"
        }
        File(resultRoot, "run_info.txt").writeText(runInfoLines.joinToString("\n") + "\n")
        assertTrue(File(resultRoot, "metrics.csv").length() > 0)
    }

    private fun runUntrained(
        context: Context,
        resultRoot: File,
        testExamples: List<DatasetManifestEntry>,
        partition: String,
        metrics: MutableList<String>
    ) {
        val helper = newHelper(context, File(resultRoot, "untrained"))
        try {
            recordEvaluation(
                helper,
                resultRoot,
                "untrained",
                "all",
                testExamples,
                partition,
                0,
                0,
                metrics
            )
        } finally {
            helper.close()
        }
    }

    private fun runLocalOnly(
        context: Context,
        resultRoot: File,
        trainingByClient: Map<String, List<DatasetManifestEntry>>,
        validationExamples: List<DatasetManifestEntry>,
        testExamples: List<DatasetManifestEntry>,
        partition: String,
        rounds: Int,
        seed: Long,
        metrics: MutableList<String>,
        roundMetrics: MutableList<String>,
        trainingLosses: MutableList<String>
    ) {
        val helpers = trainingByClient.keys.sorted().associateWith { clientId ->
            newHelper(context, File(resultRoot, "local-$clientId"))
        }
        try {
            helpers.forEach { (clientId, helper) ->
                addSamples(helper, trainingByClient.getValue(clientId))
                var cumulativeElapsedNanos = 0L
                repeat(rounds) { round ->
                    val roundStartedAt = SystemClock.elapsedRealtimeNanos()
                    val trainingStartedAt = SystemClock.elapsedRealtimeNanos()
                    val loss = helper.trainOneEpoch(seed + round * 10_000L + clientId.toLong())
                    val trainingElapsedNanos =
                        SystemClock.elapsedRealtimeNanos() - trainingStartedAt
                    val roundElapsedNanos = SystemClock.elapsedRealtimeNanos() - roundStartedAt
                    cumulativeElapsedNanos += roundElapsedNanos
                    trainingLosses.add(lossRow("local_only", clientId, round + 1, loss))
                    cumulativeElapsedNanos += recordRoundEvaluation(
                        helper,
                        resultRoot,
                        "local_only",
                        clientId,
                        round + 1,
                        partition,
                        validationExamples,
                        trainingElapsedNanos,
                        0L,
                        roundElapsedNanos,
                        cumulativeElapsedNanos,
                        roundMetrics
                    )
                }
                recordEvaluation(
                    helper,
                    resultRoot,
                    "local_only",
                    clientId,
                    testExamples,
                    partition,
                    rounds,
                    trainingByClient.getValue(clientId).size,
                    metrics
                )
            }
        } finally {
            helpers.values.forEach(TransferLearningHelper::close)
        }
    }

    private fun runFedAvg(
        context: Context,
        resultRoot: File,
        trainingByClient: Map<String, List<DatasetManifestEntry>>,
        validationExamples: List<DatasetManifestEntry>,
        testExamples: List<DatasetManifestEntry>,
        partition: String,
        rounds: Int,
        seed: Long,
        metrics: MutableList<String>,
        roundMetrics: MutableList<String>,
        trainingLosses: MutableList<String>
    ) {
        val helpers = trainingByClient.keys.sorted().associateWith { clientId ->
            newHelper(context, File(resultRoot, "fedavg-$clientId"))
        }
        try {
            helpers.forEach { (clientId, helper) ->
                addSamples(helper, trainingByClient.getValue(clientId))
            }
            var cumulativeElapsedNanos = 0L
            repeat(rounds) { round ->
                val roundStartedAt = SystemClock.elapsedRealtimeNanos()
                var trainingElapsedNanos = 0L
                helpers.forEach { (clientId, helper) ->
                    val trainingStartedAt = SystemClock.elapsedRealtimeNanos()
                    val loss = helper.trainOneEpoch(seed + round * 10_000L + clientId.toLong())
                    trainingElapsedNanos +=
                        SystemClock.elapsedRealtimeNanos() - trainingStartedAt
                    trainingLosses.add(lossRow("fedavg", clientId, round + 1, loss))
                }
                val aggregationStartedAt = SystemClock.elapsedRealtimeNanos()
                val clientIds = helpers.keys.sorted()
                val weights = clientIds.map { clientId ->
                    helpers.getValue(clientId).extractWeights(
                        File(resultRoot, "fedavg-$clientId").absolutePath
                    ) ?: error("Could not extract client $clientId weights in round ${round + 1}")
                }
                val sampleCounts = clientIds.map { trainingByClient.getValue(it).size }
                val averaged = helpers.getValue(clientIds.first())
                    .performFederatedAveraging(weights, sampleCounts)
                    ?: error("FedAvg returned no weights in round ${round + 1}")

                helpers.forEach { (clientId, helper) ->
                    check(
                        helper.setWeights(
                            averaged,
                            File(resultRoot, "fedavg-$clientId").absolutePath
                        )
                    ) { "Could not apply averaged weights to client $clientId" }
                }
                val aggregationElapsedNanos =
                    SystemClock.elapsedRealtimeNanos() - aggregationStartedAt
                val roundElapsedNanos = SystemClock.elapsedRealtimeNanos() - roundStartedAt
                cumulativeElapsedNanos += roundElapsedNanos
                cumulativeElapsedNanos += recordRoundEvaluation(
                    helpers.getValue(clientIds.first()),
                    resultRoot,
                    "fedavg",
                    "all",
                    round + 1,
                    partition,
                    validationExamples,
                    trainingElapsedNanos,
                    aggregationElapsedNanos,
                    roundElapsedNanos,
                    cumulativeElapsedNanos,
                    roundMetrics
                )
            }
            val evaluator = helpers.getValue(helpers.keys.sorted().first())
            recordEvaluation(
                evaluator,
                resultRoot,
                "fedavg",
                "all",
                testExamples,
                partition,
                rounds,
                trainingByClient.values.sumOf { it.size },
                metrics
            )
        } finally {
            helpers.values.forEach(TransferLearningHelper::close)
        }
    }

    private fun runPooled(
        context: Context,
        resultRoot: File,
        trainingExamples: List<DatasetManifestEntry>,
        validationExamples: List<DatasetManifestEntry>,
        testExamples: List<DatasetManifestEntry>,
        partition: String,
        rounds: Int,
        seed: Long,
        metrics: MutableList<String>,
        roundMetrics: MutableList<String>,
        trainingLosses: MutableList<String>
    ) {
        val helper = newHelper(context, File(resultRoot, "pooled"))
        try {
            addSamples(helper, trainingExamples)
            var cumulativeElapsedNanos = 0L
            repeat(rounds) { round ->
                val roundStartedAt = SystemClock.elapsedRealtimeNanos()
                val trainingStartedAt = SystemClock.elapsedRealtimeNanos()
                val loss = helper.trainOneEpoch(seed + round * 10_000L)
                val trainingElapsedNanos =
                    SystemClock.elapsedRealtimeNanos() - trainingStartedAt
                val roundElapsedNanos = SystemClock.elapsedRealtimeNanos() - roundStartedAt
                cumulativeElapsedNanos += roundElapsedNanos
                trainingLosses.add(lossRow("pooled", "all", round + 1, loss))
                cumulativeElapsedNanos += recordRoundEvaluation(
                    helper,
                    resultRoot,
                    "pooled",
                    "all",
                    round + 1,
                    partition,
                    validationExamples,
                    trainingElapsedNanos,
                    0L,
                    roundElapsedNanos,
                    cumulativeElapsedNanos,
                    roundMetrics
                )
            }

            recordEvaluation(
                helper,
                resultRoot,
                "pooled",
                "all",
                testExamples,
                partition,
                rounds,
                trainingExamples.size,
                metrics
            )
        } finally {
            helper.close()
        }
    }

    private fun runPhoneFedAvg(
        context: Context,
        resultRoot: File,
        weightsFile: File,
        testExamples: List<DatasetManifestEntry>,
        partition: String,
        rounds: Int,
        trainSamples: Int,
        metrics: MutableList<String>
    ) {
        val helper = newHelper(context, File(resultRoot, "phone_fedavg"))
        try {
            check(helper.restoreWeights(weightsFile.absolutePath)) {
                "Could not load final two-phone FedAvg weights"
            }
            recordEvaluation(
                helper,
                resultRoot,
                "phone_fedavg",
                "two_phones",
                testExamples,
                partition,
                rounds,
                trainSamples,
                metrics
            )
        } finally {
            helper.close()
        }
    }

    private fun newHelper(context: Context, directory: File): TransferLearningHelper {
        check(directory.mkdirs() || directory.isDirectory) {
            "Could not create model checkpoint directory: $directory"
        }
        return TransferLearningHelper(context = context, classifierListener = null).also {
            check(it.getInterpreter() != null) {
                "Could not initialize the model for $directory"
            }
        }
    }

    private fun addSamples(
        helper: TransferLearningHelper,
        examples: List<DatasetManifestEntry>
    ) {
        examples.forEach { example ->
            val label = (example.labelIndex + 1).toString()
            val featureFile = example.featureFile
            if (featureFile != null) {
                helper.addBottleneckSample(
                    ResearchRunDataset.readFeatureVector(featureFile),
                    label
                )
            } else {
                val bitmap = BitmapFactory.decodeFile(example.imageFile.absolutePath)
                    ?: error("Could not decode training image ${example.imageFile}")
                try {
                    helper.addSample(bitmap, label, example.rotationDegrees)
                } finally {
                    bitmap.recycle()
                }
            }
        }
        assertEquals(examples.size, helper.getSampleCount())
    }

    private fun recordEvaluation(
        helper: TransferLearningHelper,
        resultRoot: File,
        experiment: String,
        clientId: String,
        testExamples: List<DatasetManifestEntry>,
        partition: String,
        rounds: Int,
        trainSamples: Int,
        metrics: MutableList<String>
    ) {
        val report = InferenceEvaluator(helper).evaluate(testExamples.asSequence())
        writePredictionsCsv(
            File(resultRoot, "predictions-$experiment-$clientId.csv"),
            report.predictions
        )
        val score = report.classification
        metrics.add(
            listOf(
                csv(experimentDatasetName(resultRoot)),
                csv(partition),
                csv(experiment),
                csv(clientId),
                rounds.toString(),
                trainSamples.toString(),
                score.sampleCount.toString(),
                decimal(score.accuracy),
                decimal(score.meanCrossEntropy),
                decimal(score.macroPrecision),
                decimal(score.macroRecall),
                decimal(score.macroF1),
                decimal(report.latencyP50Ms),
                decimal(report.latencyP95Ms)
            ).joinToString(",")
        )
        writeConfusionMatrix(
            File(resultRoot, "confusion-$experiment-$clientId.csv"),
            score.confusionMatrix
        )
    }

    private fun recordRoundEvaluation(
        helper: TransferLearningHelper,
        resultRoot: File,
        experiment: String,
        clientId: String,
        round: Int,
        partition: String,
        validationExamples: List<DatasetManifestEntry>,
        trainingElapsedNanos: Long,
        aggregationElapsedNanos: Long,
        roundElapsedNanos: Long,
        cumulativeElapsedNanos: Long,
        roundMetrics: MutableList<String>
    ): Long {
        val validationStartedAt = SystemClock.elapsedRealtimeNanos()
        val score = InferenceEvaluator(helper).evaluate(validationExamples.asSequence()).classification
        val validationElapsedNanos =
            SystemClock.elapsedRealtimeNanos() - validationStartedAt
        roundMetrics.add(
            listOf(
                csv(experimentDatasetName(resultRoot)),
                csv(partition),
                csv(experiment),
                csv(clientId),
                round.toString(),
                decimal(nanosToMs(trainingElapsedNanos)),
                decimal(nanosToMs(aggregationElapsedNanos)),
                decimal(nanosToMs(roundElapsedNanos + validationElapsedNanos)),
                decimal(nanosToMs(cumulativeElapsedNanos + validationElapsedNanos)),
                decimal(score.accuracy),
                decimal(score.meanCrossEntropy),
                decimal(score.macroF1)
            ).joinToString(",")
        )
        return validationElapsedNanos
    }

    private fun writeConfusionMatrix(file: File, matrix: List<List<Int>>) {
        file.writeText(
            buildString {
                appendLine("true_class,predicted_class,count")
                matrix.forEachIndexed { actual, row ->
                    row.forEachIndexed { predicted, count ->
                        appendLine("$actual,$predicted,$count")
                    }
                }
            }
        )
    }

    private fun lossRow(experiment: String, clientId: String, round: Int, loss: Float): String =
        "${csv(experiment)},${csv(clientId)},$round,${decimal(loss.toDouble())}"

    private fun experimentDatasetName(resultRoot: File): String =
        InstrumentationRegistry.getArguments().getString("dataset") ?: resultRoot.name

    private fun modelAssetSha256(context: Context): String {
        val digest = MessageDigest.getInstance("SHA-256")
        context.assets.open("model.tflite").use { input ->
            val buffer = ByteArray(8192)
            while (true) {
                val count = input.read(buffer)
                if (count < 0) break
                digest.update(buffer, 0, count)
            }

        }
        return digest.digest().joinToString("") {
            "%02x".format(Locale.US, it.toInt() and 0xff)
        }
    }

    private fun sha256File(file: File): String {
        val digest = MessageDigest.getInstance("SHA-256")
        file.inputStream().use { input ->
            val buffer = ByteArray(8192)
            while (true) {
                val count = input.read(buffer)
                if (count < 0) break
                digest.update(buffer, 0, count)
            }
        }
        return digest.digest().joinToString("") {
            "%02x".format(Locale.US, it.toInt() and 0xff)
        }
    }

    private fun requireArgument(value: String?, name: String): String =
        value?.takeIf { it.isNotBlank() } ?: error("Missing instrumentation argument: $name")

    private fun decimal(value: Double): String = "%.9f".format(Locale.US, value)

    private fun nanosToMs(value: Long): Double = value / 1_000_000.0

    private fun csv(value: String): String = "\"${value.replace("\"", "\"\"")}\""
}
