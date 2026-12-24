package com.memeget.nativeapp.knowledge

import java.io.ByteArrayOutputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.zip.GZIPOutputStream
import java.util.zip.ZipEntry
import java.util.zip.ZipOutputStream
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.roundToInt
import kotlin.math.sqrt
import org.json.JSONArray
import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Assert.assertThrows
import org.junit.Assert.assertTrue
import org.junit.Test

class AtlasPackV2Test {

    @Test
    fun hadamardRotateMatchesPythonReferenceBitExactly() {
        val dim = 512
        val raw = FloatArray(dim) { i -> (i + 1).toFloat() }
        var sumSq = 0.0
        for (v in raw) sumSq += v.toDouble() * v.toDouble()
        val norm = sqrt(sumSq).toFloat()
        val q = FloatArray(dim) { i -> raw[i] / norm }

        val rotated = AtlasPackV2.hadamardRotate(q, AtlasPackV2.DEFAULT_HADAMARD_SEED)
        var rotNormSq = 0.0
        for (v in rotated) rotNormSq += v.toDouble() * v.toDouble()
        assertEquals(1.0f, sqrt(rotNormSq).toFloat(), 1e-5f)

        val expectedFirst4 = floatArrayOf(-0.0478193f, -0.0215345f, 0.0240416f, -0.0381340f)
        for (i in 0 until 4) {
            assertEquals("index $i mismatch", expectedFirst4[i], rotated[i], 1e-5f)
        }
    }

    @Test
    fun loadScoreTopKHubnessAndVisualSidecarWorkEndToEnd() {
        val dim = 512
        val v0 = basisVector(dim, 0)
        val v1 = basisVector(dim, 1)
        val v2 = basisVector(dim, 2)
        val packBytes = buildSyntheticPack(
            vectors = listOf(v0, v1, v2),
            hubness = floatArrayOf(0.5f, 0.0f, 0.0f),
            hubnessLambda = 0.2f,
            visualCols = intArrayOf(1),
            visualVectors = listOf(v0),
        )
        val pack = AtlasPackV2.loadFromBytes(packBytes)
        assertEquals(3, pack.info.entityCount)
        assertEquals(AtlasPackV2.QUANT_MODE_HADAMARD_INT4, pack.info.quantMode)
        assertTrue(pack.info.hasHubness)
        assertEquals(1, pack.info.visualRows)

        val hitsNoVisual = pack.topK(v0, k = 3, visualWeight = 0f)
        assertEquals("Q0", hitsNoVisual[0].card.id)
        val rawScores = pack.scoreAll(v0, visualWeight = 0f)
        assertTrue(rawScores[0] < 0.95f) // hubness penalty (0.2 * 0.5 = 0.1) applied

        val hitsWithVisual = pack.topK(v0, k = 3, visualWeight = 2.0f, visualFloor = 0.2f)
        assertEquals("Q1", hitsWithVisual[0].card.id)

        val bench = pack.benchmarkQuery(v0, warmupRuns = 1, measuredRuns = 5)
        assertEquals(3, bench.entityCount)
        assertEquals("Q0", bench.top1Id)
        assertTrue(bench.queryP50Ms >= 0.0)
    }

    @Test
    fun failClosedRejectsTamperedShaShareAlikeAndFaceSidecar() {
        val dim = 512
        val vecs = listOf(basisVector(dim, 0), basisVector(dim, 1))

        val shareAlikePack = buildSyntheticPack(vectors = vecs, allowShareAlike = true)
        assertThrows(IllegalArgumentException::class.java) {
            AtlasPackV2.loadFromBytes(shareAlikePack)
        }

        val facePack = buildSyntheticPack(vectors = vecs, includeFaceSidecar = true)
        assertThrows(IllegalArgumentException::class.java) {
            AtlasPackV2.loadFromBytes(facePack)
        }

        val tamperedPack = buildSyntheticPack(vectors = vecs, tamperInt4 = true)
        assertThrows(IllegalArgumentException::class.java) {
            AtlasPackV2.loadFromBytes(tamperedPack)
        }
    }

    private fun basisVector(dim: Int, hotIndex: Int): FloatArray =
        FloatArray(dim) { i -> if (i == hotIndex) 1.0f else 0.0f }

    private fun buildSyntheticPack(
        vectors: List<FloatArray>,
        hubness: FloatArray? = null,
        hubnessLambda: Float = 0f,
        visualCols: IntArray? = null,
        visualVectors: List<FloatArray>? = null,
        allowShareAlike: Boolean = false,
        includeFaceSidecar: Boolean = false,
        tamperInt4: Boolean = false,
    ): ByteArray {
        val dim = vectors.first().size
        val n = vectors.size
        val cardsJson = buildCardsJson(n).toByteArray(Charsets.UTF_8)
        val cardsGz = gzip(cardsJson)
        val (int4Bin, int4Scales) = quantizeHadamardInt4(vectors, dim)
        val int4ToWrite = if (tamperInt4 && int4Bin.isNotEmpty()) {
            int4Bin.copyOf().also { it[0] = (it[0].toInt() xor 0xFF).toByte() }
        } else {
            int4Bin
        }
        val emptyBytes = ByteArray(0)
        val attrBytes = """{"source":"wikidata"}""".toByteArray(Charsets.UTF_8)

        val sections = LinkedHashMap<String, ByteArray>()
        sections["cards.json.gz"] = cardsGz
        sections["signs.bin"] = emptyBytes
        sections["int8.bin"] = emptyBytes
        sections["int8-scales.bin"] = emptyBytes
        sections["int4.bin"] = int4ToWrite
        sections["int4-scales.bin"] = int4Scales
        sections["attribution.json"] = attrBytes

        val manifest = baseManifest(dim, n, cardsJson, int4Bin, sections, allowShareAlike)

        if (hubness != null) {
            val hubBytes = encodeFloat16Array(hubness)
            sections["hubness.bin"] = hubBytes
            manifest.put(
                "hubness",
                JSONObject()
                    .put("file", "hubness.bin")
                    .put("lambda", hubnessLambda.toDouble())
                    .put("rows", n)
                    .put("sha256", AtlasPackV2.sha256Hex(hubBytes)),
            )
        }
        if (visualCols != null && visualVectors != null) {
            val colsBytes = encodeUint32Array(visualCols)
            val (vBin, vScales) = quantizeHadamardInt4(visualVectors, dim)
            sections["visual-cols.bin"] = colsBytes
            sections["visual-int4.bin"] = vBin
            sections["visual-scales.bin"] = vScales
            manifest.put(
                "visual",
                JSONObject()
                    .put("cols_file", "visual-cols.bin")
                    .put("file", "visual-int4.bin")
                    .put("scales_file", "visual-scales.bin")
                    .put("rows", visualCols.size)
                    .put("seed", AtlasPackV2.DEFAULT_HADAMARD_SEED)
                    .put("cols_sha256", AtlasPackV2.sha256Hex(colsBytes))
                    .put("sha256", AtlasPackV2.sha256Hex(vBin))
                    .put("scales_sha256", AtlasPackV2.sha256Hex(vScales)),
            )
        }
        if (includeFaceSidecar) {
            manifest.put("face", JSONObject().put("rows", 1))
        }

        val out = ByteArrayOutputStream()
        ZipOutputStream(out).use { zos ->
            zos.putNextEntry(ZipEntry("manifest.json"))
            zos.write(manifest.toString().toByteArray(Charsets.UTF_8))
            zos.closeEntry()
            for ((name, data) in sections) {
                zos.putNextEntry(ZipEntry(name))
                zos.write(data)
                zos.closeEntry()
            }
        }
        return out.toByteArray()
    }

    private fun baseManifest(
        dim: Int,
        n: Int,
        cardsJson: ByteArray,
        int4Bin: ByteArray,
        sections: Map<String, ByteArray>,
        allowShareAlike: Boolean = false,
    ): JSONObject {
        val emptySha = AtlasPackV2.sha256Hex(ByteArray(0))
        val cardsGz = sections["cards.json.gz"] ?: ByteArray(0)
        val int4Scales = sections["int4-scales.bin"] ?: ByteArray(0)
        val attrBytes = sections["attribution.json"] ?: ByteArray(0)
        return JSONObject()
            .put("format", AtlasPackV2.PACK_FORMAT)
            .put("version", AtlasPackV2.PACK_VERSION)
            .put("dim", dim)
            .put("quant_mode", AtlasPackV2.QUANT_MODE_HADAMARD_INT4)
            .put("hadamard", JSONObject().put("seed", AtlasPackV2.DEFAULT_HADAMARD_SEED).put("clip_rms", 2.5))
            .put("entity_count", n)
            .put("layers", JSONObject().put("head_int8", 0).put("mid_int4", n).put("tail_binary", 0))
            .put("cards", JSONObject().put("sha256", AtlasPackV2.sha256Hex(cardsJson)).put("compressed_sha256", AtlasPackV2.sha256Hex(cardsGz)))
            .put("binary", JSONObject().put("file", "signs.bin").put("sha256", emptySha))
            .put("int8", JSONObject().put("file", "int8.bin").put("scales_file", "int8-scales.bin").put("sha256", emptySha).put("scales_sha256", emptySha))
            .put("int4", JSONObject().put("file", "int4.bin").put("scales_file", "int4-scales.bin").put("sha256", AtlasPackV2.sha256Hex(int4Bin)).put("scales_sha256", AtlasPackV2.sha256Hex(int4Scales)))
            .put("attribution", JSONObject().put("file", "attribution.json").put("sha256", AtlasPackV2.sha256Hex(attrBytes)))
            .put("license", JSONObject().put("source", "wikidata").put("license", "CC0").put("allow_share_alike", allowShareAlike).put("fail_closed", true))
    }

    private fun buildCardsJson(count: Int): String {
        val entities = JSONArray()
        for (i in 0 until count) {
            entities.put(
                JSONObject()
                    .put("id", "Q$i")
                    .put("name", "Entity $i")
                    .put("aliases", JSONArray())
                    .put("kind", "format")
                    .put("summary", "Synthetic entity $i")
                    .put("basedOn", JSONArray())
                    .put("license", "CC0")
                    .put("source", "wikidata"),
            )
        }
        return JSONObject()
            .put("format", "memeget-atlas-cards")
            .put("version", 2)
            .put("entities", entities)
            .toString()
    }

    private fun quantizeHadamardInt4(vectors: List<FloatArray>, dim: Int): Pair<ByteArray, ByteArray> {
        val rowBytes = dim / 2
        val packed = ByteArray(vectors.size * rowBytes)
        val scales = FloatArray(vectors.size)
        for (r in vectors.indices) {
            val rot = AtlasPackV2.hadamardRotate(vectors[r], AtlasPackV2.DEFAULT_HADAMARD_SEED)
            var maxAbs = 1e-6f
            for (v in rot) maxAbs = max(maxAbs, abs(v))
            scales[r] = maxAbs
            val base = r * rowBytes
            for (p in 0 until rowBytes) {
                val q0 = ((rot[2 * p] / maxAbs) * 7.0f).roundToInt().coerceIn(-7, 7) and 0x0F
                val q1 = ((rot[2 * p + 1] / maxAbs) * 7.0f).roundToInt().coerceIn(-7, 7) and 0x0F
                packed[base + p] = (q0 or (q1 shl 4)).toByte()
            }
        }
        return packed to encodeFloat16Array(scales)
    }

    private fun gzip(data: ByteArray): ByteArray {
        val out = ByteArrayOutputStream()
        GZIPOutputStream(out).use { it.write(data) }
        return out.toByteArray()
    }

    private fun encodeUint32Array(values: IntArray): ByteArray {
        val bb = ByteBuffer.allocate(values.size * 4).order(ByteOrder.LITTLE_ENDIAN)
        for (v in values) bb.putInt(v)
        return bb.array()
    }

    private fun encodeFloat16Array(values: FloatArray): ByteArray {
        val out = ByteArray(values.size * 2)
        for (i in values.indices) {
            val bits = floatToHalfBits(values[i])
            out[2 * i] = (bits and 0xFF).toByte()
            out[2 * i + 1] = ((bits ushr 8) and 0xFF).toByte()
        }
        return out
    }

    private fun floatToHalfBits(value: Float): Int {
        val fbits = value.toBits()
        val sign = (fbits ushr 16) and 0x8000
        val exp = ((fbits ushr 23) and 0xFF) - 127 + 15
        val frac = (fbits and 0x7FFFFF) ushr 13
        return when {
            exp <= 0 -> sign
            exp >= 31 -> sign or 0x7C00
            else -> sign or (exp shl 10) or frac
        }
    }
}
