package com.memeget.nativeapp.knowledge

import android.os.Debug
import android.util.Log
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import java.io.ByteArrayOutputStream
import java.io.File
import java.util.zip.GZIPOutputStream
import java.util.zip.ZipEntry
import java.util.zip.ZipOutputStream
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.roundToInt
import org.json.JSONArray
import org.json.JSONObject
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith

@RunWith(AndroidJUnit4::class)
class AtlasPackV2DeviceBenchmarkTest {

    @Test
    fun benchmarkLoadAndQueryOnDevice() {
        val context = InstrumentationRegistry.getInstrumentation().targetContext
        val externalPack = File(context.getExternalFilesDir(null), PACK_FILENAME)
        val internalPack = File(context.filesDir, PACK_FILENAME)
        val isSynthetic = !externalPack.isFile && !internalPack.isFile
        val packFile = when {
            externalPack.isFile -> externalPack
            internalPack.isFile -> internalPack
            else -> generateStressPack(File(context.cacheDir, "synthetic_atlas_v2_5k.pack"))
        }

        val query = FloatArray(DIM) { i -> if (i == 0) 1.0f else 0.0f }
        val result = AtlasPackV2.benchmarkLoadAndQuery(
            file = packFile,
            query = query,
            warmupRuns = 2,
            measuredRuns = 15,
        )
        val nativeHeapMb = Debug.getNativeHeapAllocatedSize() / (1024.0 * 1024.0)

        Log.i(
            TAG,
            "ATLAS_PACK_V2_BENCH: entities=${result.entityCount} packBytes=${result.packBytes} " +
                "loadMs=${"%.2f".format(result.loadMs)} p50Ms=${"%.2f".format(result.queryP50Ms)} " +
                "p95Ms=${"%.2f".format(result.queryP95Ms)} usedHeapMb=${"%.2f".format(result.usedHeapMb)} " +
                "nativeHeapMb=${"%.2f".format(nativeHeapMb)} top1=${result.top1Id} score=${"%.4f".format(result.top1Score)}",
        )

        assertTrue("Expected non-empty top1Id", result.top1Id.isNotEmpty())
        assertTrue("Expected positive loadMs", result.loadMs >= 0.0)
        assertTrue("Expected query p95 < 2000ms, got ${result.queryP95Ms}", result.queryP95Ms < 2000.0)
        assertTrue("Expected usedHeapMb < 512, got ${result.usedHeapMb}", result.usedHeapMb < 512.0)
        assertTrue("Expected nativeHeapMb < 512, got $nativeHeapMb", nativeHeapMb < 512.0)
        if (isSynthetic) {
            assertTrue("Expected synthetic top1Id == Q0, got ${result.top1Id}", result.top1Id == "Q0")
            assertTrue("Expected synthetic top1Score > 0.85, got ${result.top1Score}", result.top1Score > 0.85f)
        }
    }

    private fun generateStressPack(targetFile: File): File {
        val n = STRESS_ENTITY_COUNT
        val rowBytes = DIM / 2
        val packed = ByteArray(n * rowBytes)
        val scales = ByteArray(n * 2)

        val q0 = FloatArray(DIM) { i -> if (i == 0) 1.0f else 0.0f }
        val rot0 = AtlasPackV2.hadamardRotate(q0, AtlasPackV2.DEFAULT_HADAMARD_SEED)
        var maxAbs = 1e-6f
        for (v in rot0) maxAbs = max(maxAbs, abs(v))
        for (p in 0 until rowBytes) {
            val lo = ((rot0[2 * p] / maxAbs) * 7.0f).roundToInt().coerceIn(-7, 7) and 0x0F
            val hi = ((rot0[2 * p + 1] / maxAbs) * 7.0f).roundToInt().coerceIn(-7, 7) and 0x0F
            packed[p] = (lo or (hi shl 4)).toByte()
        }
        var state = 0x12345678
        for (idx in rowBytes until packed.size) {
            state = state * 1664525 + 1013904223
            val lo = ((state ushr 24) % 15 - 7) and 0x0F
            val hi = (((state ushr 16) and 0xFF) % 15 - 7) and 0x0F
            packed[idx] = (lo or (hi shl 4)).toByte()
        }

        val entities = JSONArray()
        for (i in 0 until n) {
            entities.put(
                JSONObject()
                    .put("id", "Q$i")
                    .put("name", "Stress Entity $i")
                    .put("aliases", JSONArray())
                    .put("kind", "format")
                    .put("summary", "Bench")
                    .put("basedOn", JSONArray())
                    .put("license", "CC0")
                    .put("source", "wikidata"),
            )
        }
        val cardsJson = JSONObject()
            .put("format", "memeget-atlas-cards")
            .put("version", 2)
            .put("entities", entities)
            .toString()
            .toByteArray(Charsets.UTF_8)
        val cardsGz = ByteArrayOutputStream().also { out ->
            GZIPOutputStream(out).use { it.write(cardsJson) }
        }.toByteArray()
        val empty = ByteArray(0)
        val attr = """{"source":"wikidata"}""".toByteArray(Charsets.UTF_8)

        val manifest = buildStressManifest(n, cardsJson, cardsGz, packed, scales, attr)

        ZipOutputStream(targetFile.outputStream()).use { zos ->
            writeZipEntry(zos, "manifest.json", manifest.toString().toByteArray(Charsets.UTF_8))
            writeZipEntry(zos, "cards.json.gz", cardsGz)
            writeZipEntry(zos, "signs.bin", empty)
            writeZipEntry(zos, "int8.bin", empty)
            writeZipEntry(zos, "int8-scales.bin", empty)
            writeZipEntry(zos, "int4.bin", packed)
            writeZipEntry(zos, "int4-scales.bin", scales)
            writeZipEntry(zos, "attribution.json", attr)
        }
        return targetFile
    }

    private fun buildStressManifest(
        n: Int,
        cardsJson: ByteArray,
        cardsGz: ByteArray,
        packed: ByteArray,
        scales: ByteArray,
        attr: ByteArray,
    ): JSONObject {
        val emptySha = AtlasPackV2.sha256Hex(ByteArray(0))
        return JSONObject()
            .put("format", AtlasPackV2.PACK_FORMAT)
            .put("version", AtlasPackV2.PACK_VERSION)
            .put("dim", DIM)
            .put("quant_mode", AtlasPackV2.QUANT_MODE_HADAMARD_INT4)
            .put("hadamard", JSONObject().put("seed", AtlasPackV2.DEFAULT_HADAMARD_SEED).put("clip_rms", 2.5))
            .put("entity_count", n)
            .put("layers", JSONObject().put("head_int8", 0).put("mid_int4", n).put("tail_binary", 0))
            .put("cards", JSONObject().put("sha256", AtlasPackV2.sha256Hex(cardsJson)).put("compressed_sha256", AtlasPackV2.sha256Hex(cardsGz)))
            .put("binary", JSONObject().put("file", "signs.bin").put("sha256", emptySha))
            .put("int8", JSONObject().put("file", "int8.bin").put("scales_file", "int8-scales.bin").put("sha256", emptySha).put("scales_sha256", emptySha))
            .put("int4", JSONObject().put("file", "int4.bin").put("scales_file", "int4-scales.bin").put("sha256", AtlasPackV2.sha256Hex(packed)).put("scales_sha256", AtlasPackV2.sha256Hex(scales)))
            .put("attribution", JSONObject().put("file", "attribution.json").put("sha256", AtlasPackV2.sha256Hex(attr)))
            .put("license", JSONObject().put("source", "wikidata").put("license", "CC0").put("allow_share_alike", false).put("fail_closed", true))
    }

    private fun writeZipEntry(zos: ZipOutputStream, name: String, data: ByteArray) {
        zos.putNextEntry(ZipEntry(name))
        zos.write(data)
        zos.closeEntry()
    }

    companion object {
        private const val TAG = "AtlasPackV2Bench"
        private const val PACK_FILENAME = "atlas_v2.pack"
        private const val DIM = 512
        private const val STRESS_ENTITY_COUNT = 5_000
    }
}
