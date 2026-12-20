package com.fyp.collaborite.inference

import org.junit.Assert.assertEquals
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import java.io.File

class DatasetManifestTest {
    @get:Rule
    val temporaryFolder = TemporaryFolder()

    @Test
    fun readsValidManifestRows() {
        val root = temporaryFolder.newFolder()
        val image = File(root, "image.jpg")
        image.writeBytes(byteArrayOf(1))
        val manifest = File(root, "manifest.tsv")
        manifest.writeText(
            "sample_id\tsplit\tpartition\tclient_id\tlabel_index\trelative_path\n" +
                "sample-1\ttrain\tiid\t0\t2\timage.jpg\n"
        )

        val entries = DatasetManifest.read(root, manifest)

        assertEquals(1, entries.size)
        assertEquals(2, entries.single().labelIndex)
        assertEquals(image.canonicalFile, entries.single().imageFile)
    }

    @Test(expected = IllegalArgumentException::class)
    fun rejectsImagePathsOutsideDatasetRoot() {
        val root = temporaryFolder.newFolder()
        val manifest = File(root, "manifest.tsv")
        manifest.writeText(
            "sample_id\tsplit\tpartition\tclient_id\tlabel_index\trelative_path\n" +
                "sample-1\ttest\tiid\tall\t0\t../outside.jpg\n"
        )

        DatasetManifest.read(root, manifest)
    }
}
