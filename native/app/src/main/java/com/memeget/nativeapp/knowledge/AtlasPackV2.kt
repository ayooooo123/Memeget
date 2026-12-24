package com.memeget.nativeapp.knowledge

import java.io.ByteArrayInputStream
import java.io.ByteArrayOutputStream
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.security.MessageDigest
import java.util.PriorityQueue
import java.util.zip.GZIPInputStream
import java.util.zip.ZipInputStream
import kotlin.math.PI
import kotlin.math.max
import kotlin.math.sin
import kotlin.math.sqrt
import org.json.JSONObject

internal data class AtlasPackHit(
    val index: Int,
    val card: AtlasCard,
    val score: Float,
)

internal data class AtlasPackInfo(
    val format: String,
    val version: Int,
    val dim: Int,
    val quantMode: String,
    val entityCount: Int,
    val hadamardSeed: Int?,
    val hasHubness: Boolean,
    val hubnessLambda: Float,
    val visualRows: Int,
    val licenseSummary: String,
    val packBytes: Long,
)

internal data class AtlasPackBenchmarkResult(
    val entityCount: Int,
    val packBytes: Long,
    val loadMs: Double,
    val queryP50Ms: Double,
    val queryP95Ms: Double,
    val usedHeapMb: Double,
    val top1Id: String,
    val top1Score: Float,
)

private data class AtlasPackPayload(
    val headRows: Int,
    val midRows: Int,
    val int8Codes: ByteArray,
    val int8InvNorms: FloatArray,
    val int4Codes: ByteArray,
    val int4InvNorms: FloatArray,
    val signBytes: ByteArray,
    val hubness: FloatArray?,
    val visualCols: IntArray?,
    val visualInt4: ByteArray?,
    val visualInvNorms: FloatArray?,
    val visualSeed: Int?,
)

internal class AtlasPackV2 private constructor(
    val info: AtlasPackInfo,
    val atlas: MemeAtlas,
    private val payload: AtlasPackPayload,
) {

    fun scoreAll(
        query: FloatArray,
        visualWeight: Float = 0f,
        visualFloor: Float = DEFAULT_VISUAL_FLOOR,
    ): FloatArray {
        val dim = info.dim
        require(query.size == dim) { "Query dim ${query.size} != pack dim $dim" }
        val qNorm = l2Normalize(query)
        val out = FloatArray(info.entityCount)

        if (info.quantMode == QUANT_MODE_HADAMARD_INT4) {
            val seed = info.hadamardSeed ?: DEFAULT_HADAMARD_SEED
            val qRot = hadamardRotate(qNorm, seed)
            scoreInt4Into(qRot, payload.int4Codes, payload.int4InvNorms, payload.midRows, out)
        } else {
            if (payload.headRows > 0) {
                scoreInt8Into(qNorm, payload.int8Codes, payload.int8InvNorms, payload.headRows, out)
            }
            if (payload.midRows > 0) {
                scoreInt4Into(qNorm, payload.int4Codes, payload.int4InvNorms, payload.midRows, out, payload.headRows)
            }
            val tailStart = payload.headRows + payload.midRows
            if (tailStart < info.entityCount && payload.signBytes.isNotEmpty()) {
                scoreTailSignsInto(qNorm, payload.signBytes, tailStart, info.entityCount, out)
            }
        }

        applyHubness(out)
        if (visualWeight > 0f) {
            applyVisualBoost(qNorm, visualWeight, visualFloor, out)
        }
        return out
    }

    fun topK(
        query: FloatArray,
        k: Int = 10,
        visualWeight: Float = 0f,
        visualFloor: Float = DEFAULT_VISUAL_FLOOR,
    ): List<AtlasPackHit> {
        if (k <= 0 || info.entityCount == 0) return emptyList()
        val scores = scoreAll(query, visualWeight = visualWeight, visualFloor = visualFloor)
        val limit = minOf(k, scores.size)
        val heap = PriorityQueue<Int>(limit + 1) { a, b ->
            val cmp = scores[a].compareTo(scores[b])
            if (cmp != 0) cmp else b.compareTo(a)
        }
        for (i in scores.indices) {
            if (heap.size < limit) {
                heap.add(i)
            } else {
                val worst = heap.peek() ?: continue
                if (scores[i] > scores[worst] || (scores[i] == scores[worst] && i < worst)) {
                    heap.poll()
                    heap.add(i)
                }
            }
        }
        val indices = ArrayList<Int>(heap.size)
        while (heap.isNotEmpty()) {
            val idx = heap.poll() ?: break
            indices.add(idx)
        }
        indices.sortWith { a, b ->
            val cmp = scores[b].compareTo(scores[a])
            if (cmp != 0) cmp else a.compareTo(b)
        }
        val cards = atlas.cards
        return indices.map { idx -> AtlasPackHit(index = idx, card = cards[idx], score = scores[idx]) }
    }

    fun benchmarkQuery(
        query: FloatArray,
        warmupRuns: Int = 2,
        measuredRuns: Int = 20,
        loadMs: Double = 0.0,
    ): AtlasPackBenchmarkResult {
        require(measuredRuns > 0) { "measuredRuns must be > 0" }
        var lastTop = emptyList<AtlasPackHit>()
        repeat(max(0, warmupRuns)) {
            lastTop = topK(query, k = 10)
        }
        val timesMs = DoubleArray(measuredRuns)
        for (i in 0 until measuredRuns) {
            val t0 = System.nanoTime()
            lastTop = topK(query, k = 10)
            timesMs[i] = (System.nanoTime() - t0) / 1_000_000.0
        }
        timesMs.sort()
        val p50 = timesMs[((timesMs.size - 1) * 0.50).toInt().coerceIn(0, timesMs.size - 1)]
        val p95 = timesMs[((timesMs.size - 1) * 0.95).toInt().coerceIn(0, timesMs.size - 1)]
        val rt = Runtime.getRuntime()
        val usedMb = (rt.totalMemory() - rt.freeMemory()) / (1024.0 * 1024.0)
        val top1 = lastTop.firstOrNull()
        return AtlasPackBenchmarkResult(
            entityCount = info.entityCount,
            packBytes = info.packBytes,
            loadMs = loadMs,
            queryP50Ms = p50,
            queryP95Ms = p95,
            usedHeapMb = usedMb,
            top1Id = top1?.card?.id ?: "",
            top1Score = top1?.score ?: 0f,
        )
    }

    private fun applyHubness(out: FloatArray) {
        val hub = payload.hubness ?: return
        val lambda = info.hubnessLambda
        if (lambda == 0f) return
        for (i in out.indices) {
            out[i] -= lambda * hub[i]
        }
    }

    private fun applyVisualBoost(
        qNorm: FloatArray,
        visualWeight: Float,
        visualFloor: Float,
        out: FloatArray,
    ) {
        val cols = payload.visualCols ?: return
        val codes = payload.visualInt4 ?: return
        val invNorms = payload.visualInvNorms ?: return
        if (cols.isEmpty()) return
        val vSeed = payload.visualSeed
        val qVec = if (vSeed != null) hadamardRotate(qNorm, vSeed) else qNorm
        val vScores = FloatArray(cols.size)
        scoreInt4Into(qVec, codes, invNorms, cols.size, vScores)
        for (i in cols.indices) {
            val delta = vScores[i] - visualFloor
            if (delta > 0f) {
                val col = cols[i]
                if (col in out.indices) {
                    out[col] += visualWeight * delta
                }
            }
        }
    }

    companion object {
        const val PACK_FORMAT = "memeget-atlas-pack-v2"
        const val PACK_VERSION = 2
        const val QUANT_MODE_HADAMARD_INT4 = "hadamard_int4"
        const val QUANT_MODE_LAYERED = "layered"
        const val DEFAULT_HADAMARD_SEED = 2026
        const val DEFAULT_VISUAL_FLOOR = 0.64f
        const val SEED_2026_DIM_512_SIGNS_HEX =
            "097de3ee016384d48f2782642e9497170a67fe0809dc2ebade33e26607cc5fa1" +
                "e88bdf07422532c28370056e63aa6dd23c56cf1e8b1468e4b11a5f1c3b0131e8"

        fun loadFromFile(file: File): AtlasPackV2 = loadFromBytes(file.readBytes())

        fun benchmarkLoadAndQuery(
            file: File,
            query: FloatArray,
            warmupRuns: Int = 2,
            measuredRuns: Int = 20,
        ): AtlasPackBenchmarkResult {
            val t0 = System.nanoTime()
            val pack = loadFromFile(file)
            val loadMs = (System.nanoTime() - t0) / 1_000_000.0
            return pack.benchmarkQuery(query, warmupRuns = warmupRuns, measuredRuns = measuredRuns, loadMs = loadMs)
        }

        fun loadFromBytes(bytes: ByteArray): AtlasPackV2 {
            val entries = readZipEntries(bytes)
            val manifestBytes = entries["manifest.json"]
                ?: throw IllegalArgumentException("Missing manifest.json in atlas pack")
            val manifest = JSONObject(manifestBytes.toString(Charsets.UTF_8))
            validateManifestHeader(manifest)
            verifyAllSectionChecksums(manifest, entries)

            val cardsGz = entries["cards.json.gz"]
                ?: throw IllegalArgumentException("Missing pack section: cards.json.gz")
            val cardsJsonBytes = GZIPInputStream(ByteArrayInputStream(cardsGz)).use { it.readBytes() }
            val expectedCardsSha = manifest.getJSONObject("cards").getString("sha256")
            require(sha256Hex(cardsJsonBytes) == expectedCardsSha) { "cards.json checksum mismatch" }
            val atlas = MemeAtlas.loadFromStream(ByteArrayInputStream(cardsJsonBytes))

            val entityCount = manifest.getInt("entity_count")
            require(atlas.cards.size == entityCount) {
                "Entity count mismatch: manifest=$entityCount cards=${atlas.cards.size}"
            }
            return buildPack(manifest, atlas, entries, bytes.size.toLong())
        }

        fun hadamardRotate(
            vec: FloatArray,
            seed: Int = DEFAULT_HADAMARD_SEED,
            signsHex: String? = null,
        ): FloatArray {
            val dim = vec.size
            require(dim > 0) { "Vector dim must be > 0" }
            val neededBytes = (dim + 7) ushr 3
            val signBytes = if (signsHex != null) {
                decodeHex(signsHex).also {
                    require(it.size >= neededBytes) { "signsHex too short: need $neededBytes bytes, got ${it.size}" }
                }
            } else {
                require(seed == DEFAULT_HADAMARD_SEED && dim == 512) {
                    "Unsupported Hadamard seed=$seed dim=$dim without explicit signsHex"
                }
                SEED_2026_DIM_512_SIGN_BYTES
            }
            val out = FloatArray(dim)
            for (k in 0 until dim) {
                val bit = (signBytes[k ushr 3].toInt() ushr (k and 7)) and 1
                out[k] = if (bit == 1) vec[k] else -vec[k]
            }
            var block = 1
            while (dim % (block * 2) == 0) {
                block *= 2
            }
            val invSqrt = (1.0 / sqrt(block.toDouble())).toFloat()
            var base = 0
            while (base < dim) {
                fwhtInPlace(out, base, block, invSqrt)
                base += block
            }
            return out
        }

        internal fun halfToFloat(bits: Int): Float {
            val sign = (bits ushr 15) and 0x1
            val exp = (bits ushr 10) and 0x1F
            val frac = bits and 0x3FF
            val resultBits = when (exp) {
                0 -> {
                    if (frac == 0) {
                        sign shl 31
                    } else {
                        var f = frac
                        var e = -14
                        while ((f and 0x400) == 0) {
                            f = f shl 1
                            e--
                        }
                        f = f and 0x3FF
                        (sign shl 31) or ((e + 127) shl 23) or (f shl 13)
                    }
                }
                31 -> (sign shl 31) or (0xFF shl 23) or (frac shl 13)
                else -> (sign shl 31) or ((exp + 112) shl 23) or (frac shl 13)
            }
            return Float.fromBits(resultBits)
        }

        internal fun sha256Hex(data: ByteArray): String {
            val digest = MessageDigest.getInstance("SHA-256").digest(data)
            val sb = StringBuilder(digest.size * 2)
            for (b in digest) {
                val v = b.toInt() and 0xFF
                sb.append(HEX_CHARS[v ushr 4])
                sb.append(HEX_CHARS[v and 0x0F])
            }
            return sb.toString()
        }

        private fun buildPack(
            manifest: JSONObject,
            atlas: MemeAtlas,
            entries: Map<String, ByteArray>,
            packBytes: Long,
        ): AtlasPackV2 {
            val dim = manifest.getInt("dim")
            val quantMode = manifest.getString("quant_mode")
            val entityCount = manifest.getInt("entity_count")
            val layers = manifest.getJSONObject("layers")
            val headRows = layers.getInt("head_int8")
            val midRows = layers.getInt("mid_int4")
            val hadamardObj = manifest.optJSONObject("hadamard")
            val hadamardSeed = hadamardObj?.optInt("seed", DEFAULT_HADAMARD_SEED)

            val int8Codes = entries["int8.bin"] ?: throw IllegalArgumentException("Missing int8.bin")
            val int4Codes = entries["int4.bin"] ?: throw IllegalArgumentException("Missing int4.bin")
            val signBytes = entries["signs.bin"] ?: throw IllegalArgumentException("Missing signs.bin")
            val int8InvNorms = computeInt8InvNorms(int8Codes, headRows, dim)
            val int4InvNorms = computeInt4InvNorms(int4Codes, midRows, dim)

            val hubObj = manifest.optJSONObject("hubness")
            val hubLambda = hubObj?.optDouble("lambda", 0.0)?.toFloat() ?: 0f
            val hubness = if (hubObj != null) {
                val hubFile = hubObj.getString("file")
                val hubBytes = entries[hubFile] ?: throw IllegalArgumentException("Missing $hubFile")
                decodeFloat16Array(hubBytes, entityCount)
            } else {
                null
            }

            val visObj = manifest.optJSONObject("visual")
            val visualCols = visObj?.let {
                val colsFile = it.getString("cols_file")
                val colsBytes = entries[colsFile] ?: throw IllegalArgumentException("Missing $colsFile")
                require(colsBytes.size % 4 == 0) { "uint32 buffer size ${colsBytes.size} not divisible by 4" }
                val bb = ByteBuffer.wrap(colsBytes).order(ByteOrder.LITTLE_ENDIAN)
                IntArray(colsBytes.size / 4) { bb.int }
            }
            val visualInt4 = visObj?.let {
                val visFile = it.getString("file")
                entries[visFile] ?: throw IllegalArgumentException("Missing $visFile")
            }
            val visualInvNorms = if (visualCols != null && visualInt4 != null) {
                computeInt4InvNorms(visualInt4, visualCols.size, dim)
            } else {
                null
            }
            val visualSeed = visObj?.optInt("seed", DEFAULT_HADAMARD_SEED)
            val licenseSummary = manifest.optJSONObject("license")?.optString("license", "CC0") ?: "CC0"

            val info = AtlasPackInfo(
                format = manifest.getString("format"),
                version = manifest.getInt("version"),
                dim = dim,
                quantMode = quantMode,
                entityCount = entityCount,
                hadamardSeed = hadamardSeed,
                hasHubness = hubness != null,
                hubnessLambda = hubLambda,
                visualRows = visualCols?.size ?: 0,
                licenseSummary = licenseSummary,
                packBytes = packBytes,
            )
            return AtlasPackV2(
                info = info,
                atlas = atlas,
                payload = AtlasPackPayload(
                    headRows = headRows,
                    midRows = midRows,
                    int8Codes = int8Codes,
                    int8InvNorms = int8InvNorms,
                    int4Codes = int4Codes,
                    int4InvNorms = int4InvNorms,
                    signBytes = signBytes,
                    hubness = hubness,
                    visualCols = visualCols,
                    visualInt4 = visualInt4,
                    visualInvNorms = visualInvNorms,
                    visualSeed = visualSeed,
                ),
            )
        }

        private fun validateManifestHeader(manifest: JSONObject) {
            val format = manifest.optString("format", "")
            val version = manifest.optInt("version", -1)
            require(format == PACK_FORMAT && version == PACK_VERSION) {
                "Unsupported atlas pack format=$format version=$version"
            }
            val quantMode = manifest.optString("quant_mode", "")
            require(quantMode == QUANT_MODE_HADAMARD_INT4 || quantMode == QUANT_MODE_LAYERED) {
                "Unsupported quant_mode=$quantMode"
            }
            val dim = manifest.optInt("dim", 0)
            require(dim > 0 && dim % 2 == 0) { "Invalid pack dim=$dim" }
            val license = manifest.optJSONObject("license")
                ?: throw IllegalArgumentException("Missing license section in manifest")
            require(!license.optBoolean("allow_share_alike", true)) {
                "Rejected atlas pack: share-alike license is disallowed"
            }
            require(manifest.optJSONObject("face") == null) {
                "Rejected atlas pack: biometric face sidecar is disallowed"
            }
        }

        private fun verifyAllSectionChecksums(
            manifest: JSONObject,
            entries: Map<String, ByteArray>,
        ) {
            val checks = LinkedHashMap<String, String>()
            checks["cards.json.gz"] = manifest.getJSONObject("cards").getString("compressed_sha256")
            checks["signs.bin"] = manifest.getJSONObject("binary").getString("sha256")
            val int8 = manifest.getJSONObject("int8")
            checks[int8.getString("file")] = int8.getString("sha256")
            checks[int8.getString("scales_file")] = int8.getString("scales_sha256")
            val int4 = manifest.getJSONObject("int4")
            checks[int4.getString("file")] = int4.getString("sha256")
            checks[int4.getString("scales_file")] = int4.getString("scales_sha256")
            val attr = manifest.getJSONObject("attribution")
            checks[attr.getString("file")] = attr.getString("sha256")

            manifest.optJSONObject("hubness")?.let { hub ->
                checks[hub.getString("file")] = hub.getString("sha256")
            }
            manifest.optJSONObject("visual")?.let { vis ->
                checks[vis.getString("cols_file")] = vis.getString("cols_sha256")
                checks[vis.getString("file")] = vis.getString("sha256")
                checks[vis.getString("scales_file")] = vis.getString("scales_sha256")
            }
            manifest.optJSONObject("visual_attribution")?.let { visAttr ->
                checks[visAttr.getString("file")] = visAttr.getString("sha256")
            }

            for ((name, expected) in checks) {
                val data = entries[name] ?: throw IllegalArgumentException("Missing pack section: $name")
                val actual = sha256Hex(data)
                require(actual == expected) { "Checksum mismatch for $name" }
            }
        }

        private const val HEX_CHARS = "0123456789abcdef"
        private val SEED_2026_DIM_512_SIGN_BYTES = decodeHex(SEED_2026_DIM_512_SIGNS_HEX)
    }
}

private fun readZipEntries(bytes: ByteArray): Map<String, ByteArray> {
    val map = LinkedHashMap<String, ByteArray>()
    ZipInputStream(ByteArrayInputStream(bytes)).use { zis ->
        var entry = zis.nextEntry
        while (entry != null) {
            if (!entry.isDirectory) {
                val out = ByteArrayOutputStream()
                zis.copyTo(out)
                map[entry.name] = out.toByteArray()
            }
            zis.closeEntry()
            entry = zis.nextEntry
        }
    }
    return map
}

private fun decodeHex(hex: String): ByteArray {
    require(hex.length % 2 == 0) { "Hex string length must be even" }
    val out = ByteArray(hex.length / 2)
    for (i in out.indices) {
        val hi = Character.digit(hex[2 * i], 16)
        val lo = Character.digit(hex[2 * i + 1], 16)
        require(hi >= 0 && lo >= 0) { "Invalid hex character at index ${2 * i}" }
        out[i] = ((hi shl 4) or lo).toByte()
    }
    return out
}

private fun fwhtInPlace(arr: FloatArray, offset: Int, len: Int, invSqrt: Float) {
    var h = 1
    while (h < len) {
        var i = offset
        val end = offset + len
        while (i < end) {
            for (j in i until i + h) {
                val a = arr[j]
                val b = arr[j + h]
                arr[j] = a + b
                arr[j + h] = a - b
            }
            i += h * 2
        }
        h *= 2
    }
    for (i in offset until offset + len) {
        arr[i] *= invSqrt
    }
}

private fun l2Normalize(vec: FloatArray): FloatArray {
    var sumSq = 0.0
    for (v in vec) {
        sumSq += v.toDouble() * v.toDouble()
    }
    val norm = sqrt(sumSq).toFloat()
    if (norm <= 0f) return FloatArray(vec.size)
    val inv = 1.0f / norm
    return FloatArray(vec.size) { i -> vec[i] * inv }
}

private fun computeInt4InvNorms(codes: ByteArray, rows: Int, dim: Int): FloatArray {
    if (rows == 0) return FloatArray(0)
    val rowBytes = dim / 2
    require(codes.size == rows * rowBytes) {
        "int4.bin size ${codes.size} != expected ${rows * rowBytes}"
    }
    val invNorms = FloatArray(rows)
    var base = 0
    for (r in 0 until rows) {
        var sumSq = 0
        for (p in 0 until rowBytes) {
            val b = codes[base + p].toInt() and 0xFF
            val lo = b and 0x0F
            val hi = b ushr 4
            val sLo = if (lo >= 8) lo - 16 else lo
            val sHi = if (hi >= 8) hi - 16 else hi
            sumSq += sLo * sLo + sHi * sHi
        }
        invNorms[r] = if (sumSq > 0) (1.0 / sqrt(sumSq.toDouble())).toFloat() else 0f
        base += rowBytes
    }
    return invNorms
}

private fun computeInt8InvNorms(codes: ByteArray, rows: Int, dim: Int): FloatArray {
    if (rows == 0) return FloatArray(0)
    require(codes.size == rows * dim) {
        "int8.bin size ${codes.size} != expected ${rows * dim}"
    }
    val invNorms = FloatArray(rows)
    var base = 0
    for (r in 0 until rows) {
        var sumSq = 0
        for (j in 0 until dim) {
            val v = codes[base + j].toInt()
            sumSq += v * v
        }
        invNorms[r] = if (sumSq > 0) (1.0 / sqrt(sumSq.toDouble())).toFloat() else 0f
        base += dim
    }
    return invNorms
}

private fun scoreInt4Into(
    query: FloatArray,
    codes: ByteArray,
    invNorms: FloatArray,
    rows: Int,
    out: FloatArray,
    outOffset: Int = 0,
) {
    val rowBytes = query.size / 2
    val lut = FloatArray(rowBytes * 256)
    for (p in 0 until rowBytes) {
        val q0 = query[2 * p]
        val q1 = query[2 * p + 1]
        val lutBase = p shl 8
        for (b in 0 until 256) {
            val lo = b and 0x0F
            val hi = b ushr 4
            val sLo = if (lo >= 8) (lo - 16).toFloat() else lo.toFloat()
            val sHi = if (hi >= 8) (hi - 16).toFloat() else hi.toFloat()
            lut[lutBase + b] = q0 * sLo + q1 * sHi
        }
    }
    var base = 0
    for (r in 0 until rows) {
        var dot = 0f
        for (p in 0 until rowBytes) {
            dot += lut[(p shl 8) + (codes[base + p].toInt() and 0xFF)]
        }
        out[outOffset + r] = dot * invNorms[r]
        base += rowBytes
    }
}

private fun scoreInt8Into(
    query: FloatArray,
    codes: ByteArray,
    invNorms: FloatArray,
    rows: Int,
    out: FloatArray,
    outOffset: Int = 0,
) {
    val dim = query.size
    var base = 0
    for (r in 0 until rows) {
        var dot = 0f
        for (j in 0 until dim) {
            dot += query[j] * codes[base + j].toFloat()
        }
        out[outOffset + r] = dot * invNorms[r]
        base += dim
    }
}

private fun scoreTailSignsInto(
    query: FloatArray,
    signBytes: ByteArray,
    tailStart: Int,
    entityCount: Int,
    out: FloatArray,
) {
    val dim = query.size
    val rowBytes = dim / 8
    val qSign = FloatArray(dim) { i -> if (query[i] >= 0f) 1f else -1f }
    val halfPi = (0.5 * PI).toFloat()
    val invDim = 1.0f / dim.toFloat()
    for (r in tailStart until entityCount) {
        val base = r * rowBytes
        var corr = 0f
        for (bIdx in 0 until rowBytes) {
            val byteVal = signBytes[base + bIdx].toInt() and 0xFF
            corr += signByteCorrelation(qSign, bIdx shl 3, byteVal)
        }
        out[r] = sin((halfPi * (corr * invDim)).toDouble()).toFloat()
    }
}

private fun signByteCorrelation(qSign: FloatArray, bitBase: Int, byteVal: Int): Float {
    var acc = 0f
    for (bit in 0 until 8) {
        val s = if (((byteVal ushr bit) and 1) == 1) 1f else -1f
        acc += qSign[bitBase + bit] * s
    }
    return acc
}

private fun decodeFloat16Array(bytes: ByteArray, expectedCount: Int): FloatArray {
    require(bytes.size == expectedCount * 2) {
        "float16 buffer size ${bytes.size} != expected ${expectedCount * 2}"
    }
    val out = FloatArray(expectedCount)
    for (i in 0 until expectedCount) {
        val lo = bytes[2 * i].toInt() and 0xFF
        val hi = bytes[2 * i + 1].toInt() and 0xFF
        out[i] = AtlasPackV2.halfToFloat(lo or (hi shl 8))
    }
    return out
}
