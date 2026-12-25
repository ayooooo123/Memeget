package com.memeget.nativeapp

import android.content.ContentValues
import android.content.Context
import android.database.Cursor
import android.database.sqlite.SQLiteDatabase
import android.os.CancellationSignal
import com.memeget.nativeapp.data.FloatBlob
import com.memeget.nativeapp.data.SearchRanking
import com.memeget.nativeapp.data.SearchText
import com.memeget.nativeapp.data.SearchVocab
import com.memeget.nativeapp.data.SocialReplyIntent
import com.memeget.nativeapp.data.SqliteLibraryDbHelper
import com.memeget.nativeapp.data.OcrRegionCodec
import com.memeget.nativeapp.data.TagMerge
import com.memeget.nativeapp.data.TagPropagation
import com.memeget.nativeapp.data.MemeClusters
import com.memeget.nativeapp.inference.ModelRegistry
import com.memeget.nativeapp.knowledge.CuratedLabels
import com.memeget.nativeapp.knowledge.LookalikeVote
import com.memeget.nativeapp.knowledge.OpenVocabConcepts
import com.memeget.nativeapp.knowledge.Titles
import com.memeget.nativeapp.storage.TeachingPackIo
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.async
import kotlinx.coroutines.awaitAll
import kotlinx.coroutines.coroutineScope
import kotlinx.coroutines.launch
import kotlinx.coroutines.InternalCoroutinesApi
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.flow
import kotlinx.coroutines.flow.flowOn
import kotlinx.coroutines.job
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withContext
import org.json.JSONArray
import org.json.JSONObject
import java.util.PriorityQueue
import java.util.concurrent.atomic.AtomicLong
import java.util.concurrent.locks.ReentrantLock

internal class SqliteLibraryStore(val context: Context) : LibraryStore {

    private val dbHelper = SqliteLibraryDbHelper(context)
    private val writeMutex = Mutex()
    private val _revision = MutableStateFlow(0L)
    override val revision: StateFlow<Long> = _revision.asStateFlow()
    private val _labelRevision = MutableStateFlow(0L)
    override val labelRevision: StateFlow<Long> = _labelRevision.asStateFlow()

    private val copyQueryCache = java.util.concurrent.ConcurrentHashMap<String, Map<Long, Int>>()

    private fun getCopyCountsForQuery(key: String): Map<Long, Int> {
        if (key.isBlank()) return emptyMap()
        return copyQueryCache.computeIfAbsent(key) {
            val out = HashMap<Long, Int>()
            try {
                getReadableDb().rawQuery(
                    "SELECT meme_id, count FROM copy_queries WHERE query = ?",
                    arrayOf(key),
                ).use { c ->
                    while (c.moveToNext()) {
                        out[c.getLong(0)] = c.getInt(1)
                    }
                }
            } catch (_: Exception) {}
            out
        }
    }

    @Volatile private var cachedVocab: SearchVocab? = null
    @Volatile private var cachedVocabRevision: Long = -1L

    private fun bumpRevision() {
        _revision.value += 1L
    }

    private fun bumpLabels() {
        _labelRevision.value += 1L
    }

    /** Moves whenever the exemplars table changes; keys [teachingCache]. */
    private val teachingGeneration = AtomicLong()
    @Volatile private var teachingCache: Pair<Long, List<Exemplar>>? = null

    /** Call after an exemplar write commits, so a concurrent load can't cache the old list as current. */
    private fun bumpTeachings() {
        teachingGeneration.incrementAndGet()
    }

    /** Teachings whose vectors compare with library vectors; reloaded only after teachings change. */
    private suspend fun comparableTeachings(): List<Exemplar> {
        val generation = teachingGeneration.get()
        teachingCache?.let { (cachedAt, teachings) -> if (cachedAt == generation) return teachings }
        val teachings = exemplars().filter {
            it.vector.size == 512 &&
                it.origin != "archive-d1" &&
                (ModelRegistry.isCompatiblePrimaryModel(it.model) || it.model == TeachingPackIo.PACK_MODEL)
        }
        return teachings
    }

    /** Per label, the newest teaching that shows exactly this picture ([exemplars] lists newest first). */
    private fun teachingsShowing(image: FloatArray, teachings: List<Exemplar>): Map<String, Exemplar> {
        if (image.size != 512) return emptyMap()
        val byLabel = LinkedHashMap<String, Exemplar>()
        for (e in teachings) {
            if (FloatBlob.dot(image, e.vector) >= LookalikeVote.SAME_IMAGE_COS) byLabel.putIfAbsent(TagMerge.normalizeTagLabel(e.label), e)
        }
        return byLabel
    }

    /** A meme's labels and searchable text. */
    private data class Labeled(
        val tags: List<Tag>,
        val terms: String,
        val rejected: List<String>,
        val cloudCaption: String,
        val cloudTerms: String,
    )

    /**
     * Applies teachings of a meme's own picture the way the person meant them: a positive becomes
     * a confirmed tag; a "not X" becomes a rejection that also strips X from tags and searchable
     * text. Neither overrides the meme's own decisions (its human tags and rejections). Null when
     * nothing changes.
     */
    private fun attachTeachings(current: Labeled, byLabel: Map<String, Exemplar>): Labeled? {
        var tags = current.tags
        var terms = current.terms
        var cloudCaption = current.cloudCaption
        var cloudTerms = current.cloudTerms
        val rejected = LinkedHashSet(current.rejected.map { TagMerge.normalizeTagLabel(it) })
        var changed = false
        for ((label, e) in byLabel) {
            val human = tags.any { TagMerge.isHumanTag(it) && TagMerge.normalizeTagLabel(it.label) == label }
            if (e.positive) {
                if (human || label in rejected) continue
                val provenance = if (e.pack.isNotBlank()) "teaching:${e.pack}" else "teaching"
                val upserted = TagMerge.upsertDurableTag(tags, terms, Tag(label, e.category, 1f, "exemplar", "user", "confirmed", provenance))
                tags = upserted.first
                terms = upserted.second
                changed = true
            } else if (!human && rejected.add(label)) {
                tags = tags.filter { TagMerge.normalizeTagLabel(it.label) != label }
                terms = TagMerge.withoutRejectedTerms(terms, listOf(label))
                cloudTerms = TagMerge.withoutRejectedTerms(cloudTerms, listOf(label))
                cloudCaption = TagMerge.captionWithoutRejected(cloudCaption, label)
                changed = true
            }
        }
        return if (changed) Labeled(tags, terms, rejected.toList(), cloudCaption, cloudTerms) else null
    }

    private fun getReadableDb(): SQLiteDatabase = dbHelper.readableDatabase
    private fun getWritableDb(): SQLiteDatabase = dbHelper.writableDatabase

    private fun writeErrorLocked(db: SQLiteDatabase, name: String, stage: String, reason: String) {
        db.delete("index_errors", "name = ? AND stage = ?", arrayOf(name, stage))
        val cv = ContentValues().apply {
            put("name", name)
            put("stage", stage)
            put("reason", reason)
            put("created_at", System.currentTimeMillis())
        }
        db.insert("index_errors", null, cv)
    }

    companion object {
        /** Speech model that produced the library's transcripts; see [requeueTranscripts]. */
        private const val SPEECH_MODEL_SETTING = "audio.model"

        fun serializeTags(tags: List<Tag>): String {
            val array = JSONArray()
            for (t in tags) {
                val obj = JSONObject()
                obj.put("label", t.label)
                obj.put("category", t.category)
                obj.put("score", t.score.toDouble())
                obj.put("source", t.source)
                obj.put("scoreDomain", t.scoreDomain)
                obj.put("confirmation", t.confirmation)
                obj.put("provenance", t.provenance)
                array.put(obj)
            }
            return array.toString()
        }

        fun deserializeTags(json: String?): List<Tag> {
            if (json.isNullOrBlank() || json == "[]") return emptyList()
            val list = ArrayList<Tag>()
            try {
                val array = JSONArray(json)
                for (i in 0 until array.length()) {
                    val obj = array.getJSONObject(i)
                    list.add(
                        Tag(
                            label = obj.optString("label", ""),
                            category = obj.optString("category", "topic"),
                            score = obj.optDouble("score", 0.0).toFloat(),
                            source = obj.optString("source", "prompt"),
                            scoreDomain = obj.optString("scoreDomain", "uncalibrated"),
                            confirmation = obj.optString("confirmation", "unreviewed"),
                            provenance = obj.optString("provenance", ""),
                        )
                    )
                }
            } catch (_: Exception) {}
            return list
        }

        fun serializeStrings(list: List<String>): String {
            val arr = JSONArray()
            for (s in list) {
                if (s.isNotBlank()) arr.put(s.trim())
            }
            return arr.toString()
        }

        fun deserializeStrings(json: String?): List<String> {
            if (json.isNullOrBlank() || json == "[]") return emptyList()
            val list = ArrayList<String>()
            try {
                val arr = JSONArray(json)
                for (i in 0 until arr.length()) {
                    val s = arr.getString(i).trim()
                    if (s.isNotBlank()) list.add(s)
                }
            } catch (_: Exception) {}
            return list
        }

        fun serializeCloudResult(res: CloudResult): String {
            val obj = JSONObject()
            obj.put("contentHash", res.contentHash)
            obj.put("model", res.model)
            obj.put("caption", res.caption)
            obj.put("terms", res.terms)
            obj.put("schemaVersion", res.schemaVersion)
            obj.put("promptHash", res.promptHash)
            obj.put("createdAt", res.createdAt)
            obj.put("expectedEvidence", res.expectedEvidence)
            obj.put("embeddingModel", res.embeddingModel)
            obj.put("expectedVectorHash", res.expectedVectorHash)
            if (res.providerConfidence != null) {
                obj.put("providerConfidence", res.providerConfidence.toDouble())
            }

            val probObj = JSONObject()
            for ((k, v) in res.probabilities) {
                probObj.put(k, v.toDouble())
            }
            obj.put("probabilities", probObj)

            val tagsArr = JSONArray()
            for (t in res.tags) {
                val tObj = JSONObject()
                tObj.put("label", t.label)
                tObj.put("category", t.category)
                tObj.put("score", t.score.toDouble())
                tObj.put("source", t.source)
                tObj.put("scoreDomain", t.scoreDomain)
                tObj.put("confirmation", t.confirmation)
                tObj.put("provenance", t.provenance)
                tagsArr.put(tObj)
            }
            obj.put("tags", tagsArr)
            return obj.toString()
        }

        fun deserializeCloudResult(json: String?): CloudResult? {
            if (json.isNullOrBlank() || json == "{}") return null
            return try {
                val obj = JSONObject(json)
                val probObj = obj.optJSONObject("probabilities")
                val probs = mutableMapOf<String, Float>()
                if (probObj != null) {
                    val keys = probObj.keys()
                    while (keys.hasNext()) {
                        val k = keys.next()
                        probs[k] = probObj.optDouble(k, 0.0).toFloat()
                    }
                }
                val tagsArr = obj.optJSONArray("tags")
                val tags = mutableListOf<Tag>()
                if (tagsArr != null) {
                    for (i in 0 until tagsArr.length()) {
                        val tObj = tagsArr.getJSONObject(i)
                        tags.add(
                            Tag(
                                label = tObj.optString("label", ""),
                                category = tObj.optString("category", "topic"),
                                score = tObj.optDouble("score", 0.0).toFloat(),
                                source = tObj.optString("source", "cloud"),
                                scoreDomain = tObj.optString("scoreDomain", "uncalibrated"),
                                confirmation = tObj.optString("confirmation", "unreviewed"),
                                provenance = tObj.optString("provenance", ""),
                            )
                        )
                    }
                }
                val conf = if (obj.has("providerConfidence") && !obj.isNull("providerConfidence")) {
                    obj.optDouble("providerConfidence", 0.0).toFloat()
                } else null

                CloudResult(
                    contentHash = obj.optString("contentHash", ""),
                    model = obj.optString("model", ""),
                    caption = obj.optString("caption", ""),
                    tags = tags,
                    terms = obj.optString("terms", ""),
                    probabilities = probs,
                    providerConfidence = conf,
                    schemaVersion = obj.optInt("schemaVersion", 1),
                    promptHash = obj.optString("promptHash", ""),
                    createdAt = obj.optLong("createdAt", System.currentTimeMillis()),
                    expectedEvidence = obj.optString("expectedEvidence", ""),
                    embeddingModel = obj.optString("embeddingModel", ""),
                    expectedVectorHash = obj.optString("expectedVectorHash", ""),
                )
            } catch (_: Exception) {
                null
            }
        }

        fun cursorToMeme(c: Cursor): Meme {
            val id = c.getLong(c.getColumnIndexOrThrow("id"))
            val uri = c.getString(c.getColumnIndexOrThrow("uri"))
            val name = c.getString(c.getColumnIndexOrThrow("name"))
            val kind = c.getString(c.getColumnIndexOrThrow("kind"))
            val ocr = c.getString(c.getColumnIndexOrThrow("ocr_text")) ?: ""
            val caption = c.getString(c.getColumnIndexOrThrow("caption")) ?: ""
            val transcript = c.getString(c.getColumnIndexOrThrow("transcript")) ?: ""
            val tagsJson = c.getString(c.getColumnIndexOrThrow("tags")) ?: "[]"
            val extraTerms = c.getString(c.getColumnIndexOrThrow("extra_terms")) ?: ""
            val thumbUri = c.getString(c.getColumnIndexOrThrow("thumb_uri")) ?: ""
            val modifiedAt = c.getLong(c.getColumnIndexOrThrow("modified_at"))
            val pending = c.getInt(c.getColumnIndexOrThrow("pending")) != 0
            val visionState = c.getString(c.getColumnIndexOrThrow("vision_state")) ?: "pending"
            val audioState = c.getString(c.getColumnIndexOrThrow("audio_state")) ?: "none"
            val contentHash = c.getString(c.getColumnIndexOrThrow("content_hash")) ?: ""
            val cloudCaption = c.getString(c.getColumnIndexOrThrow("cloud_caption")) ?: ""
            val cloudTerms = c.getString(c.getColumnIndexOrThrow("cloud_terms")) ?: ""
            val legacyImported = c.getInt(c.getColumnIndexOrThrow("legacy_imported")) != 0

            val cloudObsCol = c.getColumnIndex("cloud_observation")
            val cloudObsJson = if (cloudObsCol >= 0 && !c.isNull(cloudObsCol)) c.getString(cloudObsCol) else null

            val rejCol = c.getColumnIndex("rejected_labels")
            val rejJson = if (rejCol >= 0 && !c.isNull(rejCol)) c.getString(rejCol) else null

            return Meme(
                id = id,
                uri = uri,
                name = name,
                kind = kind,
                ocr = ocr,
                caption = caption,
                transcript = transcript,
                tags = deserializeTags(tagsJson),
                extraTerms = extraTerms,
                thumbUri = thumbUri,
                modifiedAt = modifiedAt,
                pending = pending,
                visionState = visionState,
                audioState = audioState,
                contentHash = contentHash,
                cloudCaption = cloudCaption,
                cloudTerms = cloudTerms,
                legacyImported = legacyImported,
                cloudObservation = deserializeCloudResult(cloudObsJson),
                rejectedLabels = deserializeStrings(rejJson),
                indexError = c.getString(c.getColumnIndexOrThrow("index_error")) ?: "",
                analysisImported = c.getColumnIndex("analysis_imported").let { it >= 0 && c.getInt(it) != 0 },
                indexedAt = c.getColumnIndex("indexed_at").let { if (it >= 0) c.getLong(it) else 0L },
                vlmOcr = c.getColumnIndex("vlm_ocr").let { if (it >= 0 && !c.isNull(it)) c.getString(it) ?: "" else "" },
                copyCount = c.getColumnIndex("copy_count").let { if (it >= 0 && !c.isNull(it)) c.getInt(it) else 0 },
                lastCopiedAt = c.getColumnIndex("last_copied_at").let { if (it >= 0 && !c.isNull(it)) c.getLong(it) else 0L },
                ocrRegions = c.getColumnIndex("ocr_regions_json").let { idx ->
                    if (idx >= 0 && !c.isNull(idx)) OcrRegionCodec.deserialize(c.getString(idx)) else null
                },
            )
        }

        private val dirtySearchByDb = java.util.WeakHashMap<SQLiteDatabase, LinkedHashSet<Long>>()

        private fun markSearchDirty(db: SQLiteDatabase, id: Long) {
            if (id <= 0L) return
            synchronized(dirtySearchByDb) {
                dirtySearchByDb.getOrPut(db) { LinkedHashSet() }.add(id)
            }
        }

        private fun drainDirtySearchIds(db: SQLiteDatabase): Set<Long> = synchronized(dirtySearchByDb) {
            val cur = dirtySearchByDb.remove(db) ?: return emptySet()
            LinkedHashSet(cur)
        }

        private fun hasDirtySearchIds(db: SQLiteDatabase): Boolean = synchronized(dirtySearchByDb) {
            !dirtySearchByDb[db].isNullOrEmpty()
        }

        private val EMPTY_BYTES = ByteArray(0)
        private val EMPTY_LONGS = LongArray(0)
        private val EMPTY_BOOLEANS = BooleanArray(0)
        private val EMPTY_FLOATS = FloatArray(0)

        fun updateFtsRow(
            db: SQLiteDatabase,
            id: Long,
            name: String,
            ocr: String,
            caption: String,
            transcript: String,
            tags: List<Tag>,
            extraTerms: String,
            cloudCaption: String = "",
            cloudTerms: String = "",
            vlmOcr: String = "",
        ) {
            val tagLabels = tags.joinToString(" ") { it.label }
            val fullOcr = SearchText.mergeOcrTexts(ocr, vlmOcr)
            val fullCaption = if (cloudCaption.isNotBlank()) {
                if (caption.isNotBlank()) "$caption $cloudCaption" else cloudCaption
            } else caption
            val fullExtra = if (cloudTerms.isNotBlank()) {
                if (extraTerms.isNotBlank()) "$extraTerms $cloudTerms" else cloudTerms
            } else extraTerms

            db.execSQL("DELETE FROM meme_search_fts WHERE rowid = ?", arrayOf(id))
            db.execSQL(
                "INSERT INTO meme_search_fts (rowid, name, ocr, caption, transcript, tags, extra_terms) VALUES (?, ?, ?, ?, ?, ?, ?)",
                arrayOf(id, name, fullOcr, fullCaption, transcript, tagLabels, fullExtra)
            )
            markSearchDirty(db, id)
        }
    }

    /** The full-text index's words and counts; cheap enough to reload whenever the library changed. */
    private suspend fun getSearchVocab(): SearchVocab {
        val rev = _revision.value
        val cur = cachedVocab
        if (cur != null && cachedVocabRevision == rev) return cur
        val counts = HashMap<String, Int>()
        // col = '*' totals each word over every column, as the meme text the index holds.
        getReadableDb().rawQuery("SELECT term, occurrences FROM meme_search_terms WHERE col = '*'", null).use { cursor ->
            while (cursor.moveToNext()) counts[cursor.getString(0)] = cursor.getInt(1)
        }
        currentCoroutineContext().ensureActive()
        val vocab = SearchVocab.fromCounts(counts)
        cachedVocab = vocab
        cachedVocabRevision = rev
        return vocab
    }

    // Field-tiered, contiguous-matrix resident RAM index for libraries <= 6,000 memes:
    // scores every keystroke in <2 ms with zero SQLite queries, zero FTS segment merges, and surgical 1-row updates.
    private class ResidentSearchEntry(
        var meme: Meme,
        val labels: List<String>,
        val normalizedTagSet: Set<String>,
        val compatibleModel: Boolean,
        val imageInt8: ByteArray,
        val imageRabit64: LongArray,
        val cslsHubness: Float,
        val captionInt8: ByteArray?,
        val captionFp32ForMean: FloatArray?,
        val scenesInt8: ByteArray?,
        val sceneCount: Int,
        val document: String,
        val humanTagWords: Set<String>,
        val tagWords: Set<String>,
        val quoteWords: Set<String>,
        val captionWords: Set<String>,
        val extraWords: Set<String>,
        val docWords: Set<String>,
        val realPhraseDoc: String,
    ) {
        val paddedPhraseDoc: String = SearchText.padPhraseDoc(realPhraseDoc)
    }

    private class ResidentSearchIndex(
        val byId: LinkedHashMap<Long, ResidentSearchEntry>,
        val entries: List<ResidentSearchEntry>,
        val vocab: SearchVocab,
        val docFreq: Map<String, Int>,
        val tagLabels: List<String>,
        val imageMatInt8: ByteArray,
        val imageRabit64: LongArray,
        val hasImage: BooleanArray,
        val imgCslsHubness: FloatArray,
        val scenePoolInt8: ByteArray?,
        val sceneOffsets: IntArray,
        val captionMatInt8: ByteArray?,
        val hasCaption: BooleanArray,
        val capHubness: FloatArray,
    ) {
        @Volatile var formats: List<FormatGroup>? = null
        var vectorsReady: Boolean = true
    }

    @Volatile private var cachedCslsBank: FloatArray? = null
    private fun ensureCslsBank(): FloatArray {
        cachedCslsBank?.let { return it }
        val bank = OpenVocabConcepts.load(context)?.buildCslsQueryBank(256) ?: FloatArray(0)
        cachedCslsBank = bank
        return bank
    }

    private val maxResidentMemes = 30_000
    private val residentLock = ReentrantLock()
    private val residentBuildMutex = Mutex()
    private val residentBuildEpoch = AtomicLong(0L)
    private inline fun <T> withResidentLock(block: () -> T): T {
        residentLock.lock()
        try { return block() } finally { residentLock.unlock() }
    }
    @Volatile private var cachedResidentIndex: ResidentSearchIndex? = null
    @Volatile private var ftsCompactedOnce = false

    override suspend fun warmSearchIndex() = withContext(Dispatchers.IO) {
        val db = getReadableDb()
        // Stage 1: publish metadata + tokenized lexical index first so text matches return in ~150 ms.
        ensureResidentIndex(db, signal = null, needVectors = false)
        // Stage 2: hydrate primary vector blobs + fp16 concepts + batched CSLS hubness in parallel.
        ensureResidentIndex(db, signal = null, needVectors = true)
        // Compact FTS only after the resident index is live so write locks never stall startup or first search.
        if (!ftsCompactedOnce) {
            ftsCompactedOnce = true
            runCatching {
                getWritableDb().execSQL("INSERT INTO meme_search_fts(meme_search_fts) VALUES('merge=300,6')")
            }
        }
        Unit
    }

    override suspend fun memeFormats(): List<FormatGroup> {
        // Wait for the vector-hydrated index rather than answer "no groups": a caller asking before Stage 2 finishes
        // (the Folders screen on a fresh launch) would otherwise keep an empty answer until the library next changed.
        val resident = cachedResidentIndex?.takeIf { it.vectorsReady }
            ?: withContext(Dispatchers.IO) { ensureResidentIndex(getReadableDb(), CancellationSignal(), needVectors = true) }
            ?: return emptyList()
        resident.formats?.let { return it }
        return withContext(Dispatchers.Default) {
            val entries = resident.entries
            val formats = MemeClusters.formats(
                ids = LongArray(entries.size) { entries[it].meme.id },
                modifiedAt = LongArray(entries.size) { entries[it].meme.modifiedAt },
                vectors = resident.imageMatInt8,
                dim = 512,
                ocrKeys = entries.map { SearchText.phraseKey(it.meme.ocr) },
                labels = entries.map { it.labels },
                rabit64 = resident.imageRabit64,
                hasVector = resident.hasImage,
            )
            resident.formats = formats
            formats
        }
    }

    override suspend fun copiedCount(): Int = withContext(Dispatchers.IO) {
        cachedResidentIndex?.let { idx -> return@withContext idx.entries.count { it.meme.copyCount > 0 } }
        getReadableDb().rawQuery("SELECT COUNT(*) FROM memes WHERE copy_count > 0", null).use { c ->
            if (c.moveToNext()) c.getInt(0) else 0
        }
    }

    override suspend fun taughtLabelNames(): List<String> = withContext(Dispatchers.IO) {
        val out = LinkedHashSet<String>()
        getReadableDb().rawQuery("SELECT DISTINCT label FROM exemplars WHERE is_positive = 1 ORDER BY id DESC", null).use { c ->
            while (c.moveToNext()) {
                val l = c.getString(0)?.trim().orEmpty()
                if (l.isNotEmpty()) out += l
            }
        }
        out.toList()
    }

    private fun patchResidentCopyCount(id: Long, now: Long) {
        withResidentLock {
            val idx = cachedResidentIndex ?: return
            val entry = idx.byId[id] ?: return
            entry.meme = entry.meme.copy(copyCount = entry.meme.copyCount + 1, lastCopiedAt = now)
        }
    }

    private fun evictResidentIds(ids: List<Long>) {
        if (ids.isEmpty()) return
        withResidentLock {
            residentBuildEpoch.incrementAndGet()
            val idx = cachedResidentIndex ?: return
            val nextMap = LinkedHashMap(idx.byId)
            var removed = false
            for (id in ids) if (nextMap.remove(id) != null) removed = true
            if (removed) {
                cachedResidentIndex = if (nextMap.isEmpty()) {
                    null
                } else {
                    packResidentIndex(nextMap, vectorsReady = idx.vectorsReady)
                }
            }
        }
    }

    private fun clearResidentIndex() {
        withResidentLock {
            residentBuildEpoch.incrementAndGet()
            cachedResidentIndex = null
        }
        copyQueryCache.clear()
    }

    private fun buildTextEntry(meme: Meme): ResidentSearchEntry {
        val labels = meme.tags.map { it.label }
        val humanLabels = meme.tags.filter(TagMerge::isHumanTag).map { it.label }
        val normTags = labels.mapTo(HashSet(labels.size * 2)) { TagMerge.normalizeTagLabel(it) }
        val doc = SearchText.assembleSearchText(
            meme.ocr, meme.name, meme.caption, meme.transcript, labels, meme.extraTerms,
            meme.cloudCaption, meme.cloudTerms, meme.vlmOcr,
        )
        val humanTagW = if (humanLabels.isNotEmpty()) SearchText.wordTokenSet(humanLabels.joinToString(" ")) else emptySet()
        val tagW = if (labels.isNotEmpty()) SearchText.wordTokenSet(labels.joinToString(" ")) else emptySet()
        val quoteW = SearchText.wordTokenSet("${meme.ocr} ${meme.vlmOcr} ${meme.transcript}")
        val capW = SearchText.wordTokenSet("${meme.caption} ${meme.cloudCaption}")
        val extraW = SearchText.wordTokenSet("${meme.extraTerms} ${meme.cloudTerms} ${meme.name}")
        val allW = HashSet<String>(tagW.size + quoteW.size + capW.size + extraW.size + 4).apply {
            addAll(tagW); addAll(quoteW); addAll(capW); addAll(extraW)
        }
        val realPhrase = SearchText.phraseKey(doc)
        return ResidentSearchEntry(
            meme = meme,
            labels = labels,
            normalizedTagSet = normTags,
            compatibleModel = false,
            imageInt8 = EMPTY_BYTES,
            imageRabit64 = EMPTY_LONGS,
            cslsHubness = 0f,
            captionInt8 = null,
            captionFp32ForMean = null,
            scenesInt8 = null,
            sceneCount = 0,
            document = doc,
            humanTagWords = humanTagW,
            tagWords = tagW,
            quoteWords = quoteW,
            captionWords = capW,
            extraWords = extraW,
            docWords = allW,
            realPhraseDoc = realPhrase,
        )
    }

    private fun quantizeSceneVectors(scn: FloatArray, count: Int): ByteArray {
        val buf = ByteArray(count * 512)
        val tmp = FloatArray(512)
        for (s in 0 until count) {
            System.arraycopy(scn, s * 512, tmp, 0, 512)
            SearchRanking.quantizeUnitVec512(tmp, buf, s * 512)
        }
        return buf
    }

    private fun attachEntryVectors(
        base: ResidentSearchEntry,
        vec: Triple<FloatArray, FloatArray?, FloatArray?>?,
        cslsHub: Float,
    ): ResidentSearchEntry {
        val img = vec?.first?.takeIf { it.size == 512 }
        val compat = img != null
        val imgI8 = if (compat) ByteArray(512) else EMPTY_BYTES
        val rabit = if (compat) LongArray(8) else EMPTY_LONGS
        if (img != null) SearchRanking.quantizeUnitVec512(img, imgI8, 0, rabit, 0)
        val cap = if (compat) vec?.second?.takeIf { it.size == 512 } else null
        val capI8 = cap?.let { ByteArray(512).also { dst -> SearchRanking.quantizeUnitVec512(it, dst) } }
        val scn = if (compat) vec?.third?.takeIf { it.size >= 512 } else null
        val sCount = if (scn != null) scn.size / 512 else 0
        val scnI8 = if (scn != null && sCount > 0) quantizeSceneVectors(scn, sCount) else null
        return ResidentSearchEntry(
            meme = base.meme,
            labels = base.labels,
            normalizedTagSet = base.normalizedTagSet,
            compatibleModel = compat,
            imageInt8 = imgI8,
            imageRabit64 = rabit,
            cslsHubness = if (compat) cslsHub else 0f,
            captionInt8 = capI8,
            captionFp32ForMean = cap,
            scenesInt8 = scnI8,
            sceneCount = sCount,
            document = base.document,
            humanTagWords = base.humanTagWords,
            tagWords = base.tagWords,
            quoteWords = base.quoteWords,
            captionWords = base.captionWords,
            extraWords = base.extraWords,
            docWords = base.docWords,
            realPhraseDoc = base.realPhraseDoc,
        )
    }

    private fun hydrateEntryChunk(
        chunk: List<ResidentSearchEntry>,
        vecsById: Map<Long, Triple<FloatArray, FloatArray?, FloatArray?>>,
        cslsBank: FloatArray,
    ): List<ResidentSearchEntry> {
        val compatIndices = IntArray(chunk.size)
        var compatCount = 0
        for (i in chunk.indices) {
            val v = vecsById[chunk[i].meme.id]
            if (v != null && v.first.size == 512) {
                compatIndices[compatCount++] = i
            }
        }
        val hubs = if (compatCount > 0 && cslsBank.isNotEmpty()) {
            val flat = FloatArray(compatCount * 512)
            for (k in 0 until compatCount) {
                val img = vecsById[chunk[compatIndices[k]].meme.id]?.first ?: continue
                System.arraycopy(img, 0, flat, k * 512, 512)
            }
            SearchRanking.computeCandidateCslsHubnessBatch(flat, compatCount, cslsBank, cslsBank.size / 512, 10)
        } else EMPTY_FLOATS
        val hubByPos = FloatArray(chunk.size)
        for (k in 0 until compatCount) {
            if (k < hubs.size) hubByPos[compatIndices[k]] = hubs[k]
        }
        return List(chunk.size) { i ->
            attachEntryVectors(chunk[i], vecsById[chunk[i].meme.id], hubByPos[i])
        }
    }

    private suspend fun tokenizeMemesParallel(memes: List<Meme>): List<ResidentSearchEntry> {
        if (memes.size < 256) return memes.map(::buildTextEntry)
        val workers = minOf(4, Runtime.getRuntime().availableProcessors().coerceAtLeast(2))
        val step = (memes.size + workers - 1) / workers
        return coroutineScope {
            (0 until workers).mapNotNull { w ->
                val from = w * step
                val to = minOf(memes.size, from + step)
                if (from >= to) null else async(Dispatchers.Default) {
                    val slice = ArrayList<ResidentSearchEntry>(to - from)
                    for (i in from until to) slice.add(buildTextEntry(memes[i]))
                    slice
                }
            }.awaitAll().flatten()
        }
    }

    private suspend fun hydrateEntriesParallel(
        entries: List<ResidentSearchEntry>,
        vecsById: Map<Long, Triple<FloatArray, FloatArray?, FloatArray?>>,
        cslsBank: FloatArray,
    ): List<ResidentSearchEntry> {
        if (entries.size < 128) return hydrateEntryChunk(entries, vecsById, cslsBank)
        val workers = minOf(4, Runtime.getRuntime().availableProcessors().coerceAtLeast(2))
        val step = (entries.size + workers - 1) / workers
        return coroutineScope {
            (0 until workers).mapNotNull { w ->
                val from = w * step
                val to = minOf(entries.size, from + step)
                if (from >= to) null else async(Dispatchers.Default) {
                    hydrateEntryChunk(entries.subList(from, to), vecsById, cslsBank)
                }
            }.awaitAll().flatten()
        }
    }

    private fun packTextOnlyIndex(byId: LinkedHashMap<Long, ResidentSearchEntry>): ResidentSearchIndex {
        val list = ArrayList(byId.values)
        val df = HashMap<String, Int>(4096)
        val allTagLabels = LinkedHashSet<String>()
        for (e in list) {
            for (l in e.labels) if (l.isNotBlank()) allTagLabels.add(l)
            for (w in e.docWords) df[w] = (df[w] ?: 0) + 1
        }
        return ResidentSearchIndex(
            byId = byId,
            entries = list,
            vocab = SearchVocab.fromCounts(df),
            docFreq = df,
            tagLabels = allTagLabels.sorted(),
            imageMatInt8 = EMPTY_BYTES,
            imageRabit64 = EMPTY_LONGS,
            hasImage = EMPTY_BOOLEANS,
            imgCslsHubness = EMPTY_FLOATS,
            scenePoolInt8 = null,
            sceneOffsets = IntArray(1),
            captionMatInt8 = null,
            hasCaption = EMPTY_BOOLEANS,
            capHubness = EMPTY_FLOATS,
        ).apply { vectorsReady = false }
    }

    private fun computeTextStats(
        list: List<ResidentSearchEntry>,
    ): Triple<SearchVocab, Map<String, Int>, List<String>> {
        val df = HashMap<String, Int>(4096)
        val allTagLabels = LinkedHashSet<String>()
        for (e in list) {
            for (l in e.labels) if (l.isNotBlank()) allTagLabels.add(l)
            for (w in e.docWords) df[w] = (df[w] ?: 0) + 1
        }
        return Triple(SearchVocab.fromCounts(df), df, allTagLabels.sorted())
    }

    private fun packScenePool(list: List<ResidentSearchEntry>, offsets: IntArray, totalScenes: Int): ByteArray? {
        if (totalScenes <= 0) return null
        val pool = ByteArray(totalScenes * 512)
        for ((i, e) in list.withIndex()) {
            val sb = e.scenesInt8 ?: continue
            if (e.sceneCount > 0) System.arraycopy(sb, 0, pool, offsets[i] * 512, e.sceneCount * 512)
        }
        return pool
    }

    private fun computeCaptionHubness(
        capMatI8: ByteArray,
        hasCap: BooleanArray,
        capMean: FloatArray,
    ): FloatArray {
        val n = hasCap.size
        val dim = 512
        val capHub = FloatArray(n)
        var normSq = 0.0
        for (d in 0 until dim) normSq += capMean[d].toDouble() * capMean[d]
        val inv = if (normSq > 1e-12) (1.0 / kotlin.math.sqrt(normSq)).toFloat() else 0f
        if (inv <= 0f) return capHub
        for (d in 0 until dim) capMean[d] *= inv
        for (i in 0 until n) {
            if (!hasCap[i]) continue
            val off = i * dim
            var dot = 0f
            for (d in 0 until dim) dot += (capMatI8[off + d].toFloat() / 127f) * capMean[d]
            capHub[i] = dot
        }
        return capHub
    }

    private fun packCaptionMatrices(
        list: List<ResidentSearchEntry>,
    ): Triple<ByteArray?, BooleanArray, FloatArray> {
        val n = list.size
        val dim = 512
        val hasCap = BooleanArray(n)
        val capMean = FloatArray(dim)
        var capCount = 0
        for ((i, e) in list.withIndex()) {
            val cb = e.captionInt8 ?: continue
            hasCap[i] = true
            capCount++
            val fp = e.captionFp32ForMean
            if (fp != null && fp.size == dim) {
                for (d in 0 until dim) capMean[d] += fp[d]
            } else {
                for (d in 0 until dim) capMean[d] += cb[d].toFloat() / 127f
            }
        }
        if (capCount == 0) return Triple(null, hasCap, FloatArray(n))
        val capMatI8 = ByteArray(n * dim)
        for ((i, e) in list.withIndex()) {
            val cb = e.captionInt8 ?: continue
            System.arraycopy(cb, 0, capMatI8, i * dim, dim)
        }
        return Triple(capMatI8, hasCap, computeCaptionHubness(capMatI8, hasCap, capMean))
    }

    private fun packResidentIndex(
        byId: LinkedHashMap<Long, ResidentSearchEntry>,
        vectorsReady: Boolean = true,
        reuseTextStatsFrom: ResidentSearchIndex? = null,
    ): ResidentSearchIndex {
        if (!vectorsReady) return packTextOnlyIndex(byId)
        val list = ArrayList(byId.values)
        val n = list.size
        val dim = 512
        val imgMatI8 = ByteArray(n * dim)
        val imgRabit = LongArray(n * 8)
        val hasImg = BooleanArray(n)
        val imgCsls = FloatArray(n)
        val sceneOffsets = IntArray(n + 1)
        var totalScenes = 0
        for ((i, e) in list.withIndex()) {
            sceneOffsets[i] = totalScenes
            totalScenes += e.sceneCount
            if (e.compatibleModel) {
                System.arraycopy(e.imageInt8, 0, imgMatI8, i * dim, dim)
                System.arraycopy(e.imageRabit64, 0, imgRabit, i * 8, 8)
                hasImg[i] = true
                imgCsls[i] = e.cslsHubness
            }
        }
        sceneOffsets[n] = totalScenes
        val scenePoolI8 = packScenePool(list, sceneOffsets, totalScenes)
        val (capMatI8, hasCap, capHub) = packCaptionMatrices(list)
        val stats = if (reuseTextStatsFrom != null) {
            Triple(reuseTextStatsFrom.vocab, reuseTextStatsFrom.docFreq, reuseTextStatsFrom.tagLabels)
        } else {
            computeTextStats(list)
        }
        return ResidentSearchIndex(
            byId = byId,
            entries = list,
            vocab = stats.first,
            docFreq = stats.second,
            tagLabels = stats.third,
            imageMatInt8 = imgMatI8,
            imageRabit64 = imgRabit,
            hasImage = hasImg,
            imgCslsHubness = imgCsls,
            scenePoolInt8 = scenePoolI8,
            sceneOffsets = sceneOffsets,
            captionMatInt8 = capMatI8,
            hasCaption = hasCap,
            capHubness = capHub,
        ).apply { this.vectorsReady = true }
    }

    private fun readMemesMetadata(
        db: SQLiteDatabase,
        onlyIds: Set<Long>?,
        signal: CancellationSignal?,
    ): List<Meme> {
        val whereSql = if (onlyIds != null) {
            if (onlyIds.isEmpty()) return emptyList()
            " WHERE id IN (${onlyIds.joinToString(",")})"
        } else ""
        val out = ArrayList<Meme>(onlyIds?.size ?: 2500)
        // Pass 1: compact metadata columns only (omitting large cloud_observation JSON to avoid 2 MB CursorWindow faults).
        // ast-grep-ignore: kt-no-raw-sql-interpolation -- internal WHERE clause over validated Long IDs
        db.rawQuery(
            """
            SELECT id, uri, name, kind, ocr_text, vlm_ocr, caption, transcript, tags, extra_terms,
                   thumb_uri, modified_at, pending, vision_state, audio_state, content_hash,
                   cloud_caption, cloud_terms, legacy_imported, rejected_labels, index_error,
                   analysis_imported, indexed_at, copy_count, last_copied_at
            FROM memes$whereSql
            """.trimIndent(),
            null,
            signal,
        ).use { cursor ->
            while (cursor.moveToNext()) out.add(cursorToMeme(cursor))
        }
        return out
    }

    private fun readPrimaryVectors(
        db: SQLiteDatabase,
        onlyIds: Set<Long>?,
        signal: CancellationSignal?,
    ): HashMap<Long, Triple<FloatArray, FloatArray?, FloatArray?>> {
        val emptyVec = EMPTY_FLOATS
        val vecWhere = if (onlyIds != null) {
            if (onlyIds.isEmpty()) return HashMap()
            "WHERE model IN (?, ?) AND id IN (${onlyIds.joinToString(",")})"
        } else {
            "WHERE model IN (?, ?)"
        }
        val vecsById = HashMap<Long, Triple<FloatArray, FloatArray?, FloatArray?>>(onlyIds?.size?.times(2) ?: 4096)
        // Pass 2: primary search vectors only (skipping 768-d DINO visual blobs cuts cursor transfer in half!).
        // ast-grep-ignore: kt-no-raw-sql-interpolation -- internal WHERE clause with bound fingerprint args
        db.rawQuery(
            "SELECT id, image, caption, scenes FROM vectors $vecWhere",
            arrayOf(ModelRegistry.PRIMARY_MODEL_FINGERPRINT, ModelRegistry.LEGACY_S2_MODEL_FINGERPRINT),
            signal,
        ).use { vc ->
            while (vc.moveToNext()) {
                val id = vc.getLong(0)
                val img = if (!vc.isNull(1)) FloatBlob.fromBytes(vc.getBlob(1)) else emptyVec
                val cap = if (!vc.isNull(2)) FloatBlob.fromBytes(vc.getBlob(2)) else null
                val scn = if (!vc.isNull(3)) FloatBlob.fromBytes(vc.getBlob(3)) else null
                vecsById[id] = Triple(img, cap, scn)
            }
        }
        return vecsById
    }

    private suspend fun patchDirtyIntoMap(
        db: SQLiteDatabase,
        target: LinkedHashMap<Long, ResidentSearchEntry>,
        onlyIds: Set<Long>,
        includeVectors: Boolean,
        signal: CancellationSignal?,
    ) {
        if (onlyIds.isEmpty()) return
        val memes = readMemesMetadata(db, onlyIds, signal)
        val presentIds = HashSet<Long>(memes.size * 2)
        for (m in memes) presentIds.add(m.id)
        for (id in onlyIds) if (id !in presentIds) target.remove(id)
        if (memes.isEmpty()) return
        val textEntries = tokenizeMemesParallel(memes)
        val finalEntries = if (includeVectors) {
            val vecs = readPrimaryVectors(db, onlyIds, signal)
            val bank = ensureCslsBank()
            hydrateEntriesParallel(textEntries, vecs, bank)
        } else textEntries
        for (e in finalEntries) target[e.meme.id] = e
    }

    private fun publishResidentSnapshot(snapshot: ResidentSearchIndex, startEpoch: Long): ResidentSearchIndex {
        withResidentLock {
            if (residentBuildEpoch.get() != startEpoch) return snapshot
            val prior = cachedResidentIndex
            if (prior != null) {
                for ((id, oldEntry) in prior.byId) {
                    val fresh = snapshot.byId[id] ?: continue
                    if (oldEntry.meme.copyCount > fresh.meme.copyCount) {
                        fresh.meme = fresh.meme.copy(
                            copyCount = oldEntry.meme.copyCount,
                            lastCopiedAt = oldEntry.meme.lastCopiedAt,
                        )
                    }
                }
            }
            cachedResidentIndex = snapshot
        }
        return snapshot
    }

    private suspend fun hydrateStage1ToStage2(
        db: SQLiteDatabase,
        stage1: ResidentSearchIndex,
        signal: CancellationSignal?,
        startEpoch: Long,
    ): ResidentSearchIndex {
        val (bank, vecsById) = coroutineScope {
            val bankDef = async(Dispatchers.Default) { ensureCslsBank() }
            val vecsDef = async(Dispatchers.IO) { readPrimaryVectors(db, onlyIds = null, signal = signal) }
            bankDef.await() to vecsDef.await()
        }
        val hydrated = hydrateEntriesParallel(stage1.entries, vecsById, bank)
        val map = LinkedHashMap<Long, ResidentSearchEntry>(hydrated.size * 2)
        for (e in hydrated) map[e.meme.id] = e
        val lateDirty = drainDirtySearchIds(db)
        if (lateDirty.isNotEmpty()) {
            patchDirtyIntoMap(db, map, lateDirty, includeVectors = true, signal = signal)
        }
        val packed = packResidentIndex(
            byId = map,
            vectorsReady = true,
            reuseTextStatsFrom = if (lateDirty.isEmpty()) stage1 else null,
        )
        return publishResidentSnapshot(packed, startEpoch)
    }

    /**
     * Two-stage non-blocking resident index loader:
     * - Stage 1 (`needVectors = false`): loads metadata + tokenized text only (~150 ms) so lexical search stays in-RAM.
     * - Stage 2 (`needVectors = true`): hydrates primary vectors + fp16 concepts + batched CSLS in parallel (~500 ms).
     * Readers targeting an already-published stage return lock-free; concurrent builders coalesce via [residentBuildMutex].
     */
    private suspend fun updateExistingResidentIndex(
        db: SQLiteDatabase,
        existing: ResidentSearchIndex,
        dirty: Set<Long>,
        signal: CancellationSignal?,
        needVectors: Boolean,
        startEpoch: Long,
    ): ResidentSearchIndex? {
        if (dirty.isEmpty()) {
            return if (!needVectors || existing.vectorsReady) existing
            else hydrateStage1ToStage2(db, existing, signal, startEpoch)
        }
        val canPatch = dirty.size <= 256 && existing.byId.size + dirty.size <= maxResidentMemes
        if (!canPatch) return null
        val base = if (!existing.vectorsReady && needVectors) {
            hydrateStage1ToStage2(db, existing, signal, startEpoch)
        } else existing
        val patched = LinkedHashMap(base.byId)
        patchDirtyIntoMap(db, patched, dirty, includeVectors = base.vectorsReady, signal = signal)
        if (patched.isEmpty() || patched.size > maxResidentMemes) {
            clearResidentIndex()
            return null
        }
        return publishResidentSnapshot(packResidentIndex(patched, vectorsReady = base.vectorsReady), startEpoch)
    }

    private suspend fun buildColdResidentIndex(
        db: SQLiteDatabase,
        signal: CancellationSignal?,
        needVectors: Boolean,
        startEpoch: Long,
    ): ResidentSearchIndex? {
        val total = db.rawQuery("SELECT COUNT(*) FROM memes", null).use { c ->
            if (c.moveToNext()) c.getInt(0) else 0
        }
        if (total <= 0 || total > maxResidentMemes) {
            clearResidentIndex()
            return null
        }
        val memes = readMemesMetadata(db, onlyIds = null, signal = signal)
        if (memes.isEmpty()) return null
        val textEntries = tokenizeMemesParallel(memes)
        val textMap = LinkedHashMap<Long, ResidentSearchEntry>(textEntries.size * 2)
        for (e in textEntries) textMap[e.meme.id] = e
        val stage1 = publishResidentSnapshot(packResidentIndex(textMap, vectorsReady = false), startEpoch)
        return if (!needVectors) stage1 else hydrateStage1ToStage2(db, stage1, signal, startEpoch)
    }

    private suspend fun ensureResidentIndex(
        db: SQLiteDatabase,
        signal: CancellationSignal?,
        needVectors: Boolean,
    ): ResidentSearchIndex? {
        val fast = cachedResidentIndex
        val fastSatisfies = fast != null && (!needVectors || fast.vectorsReady)
        if (fastSatisfies && !hasDirtySearchIds(db)) return fast
        return residentBuildMutex.withLock {
            val startEpoch = residentBuildEpoch.get()
            val dirty = drainDirtySearchIds(db)
            val existing = cachedResidentIndex
            if (existing != null) {
                val updated = updateExistingResidentIndex(db, existing, dirty, signal, needVectors, startEpoch)
                if (updated != null || cachedResidentIndex == null) return@withLock updated
            }
            buildColdResidentIndex(db, signal, needVectors, startEpoch)
        }
    }

    @Volatile private var cachedCuratedAssoc: Map<String, Set<String>>? = null
    private fun curatedAliasesForQuery(exactTerms: List<String>): Set<String> {
        if (exactTerms.isEmpty()) return emptySet()
        val map = cachedCuratedAssoc ?: runCatching {
            val (defs, _) = CuratedLabels.loadDefinitions(context)
            val built = HashMap<String, MutableSet<String>>()
            for (d in defs) {
                val allWords = SearchText.wordTokenSet((listOf(d.label) + d.associations + d.names).joinToString(" "))
                if (allWords.size <= 1) continue
                for (key in listOf(d.label) + d.names) {
                    val norm = SearchText.normalizedConcept(key)
                    if (norm.isNotEmpty()) built.getOrPut(norm) { LinkedHashSet() }.addAll(allWords)
                }
            }
            built.also { cachedCuratedAssoc = it }
        }.getOrNull() ?: return emptySet()
        val joined = exactTerms.joinToString(" ")
        val out = LinkedHashSet<String>()
        map[joined]?.let(out::addAll)
        for (t in exactTerms) {
            map[t]?.let(out::addAll)
            for (p in OpenVocabConcepts.parentAliasesFor(t)) {
                out.addAll(SearchText.wordTokenSet(p))
            }
        }
        out.removeAll(exactTerms.toSet())
        return out
    }

    override suspend fun humanLabels(): List<HumanLabeled> = withContext(Dispatchers.IO) {
        val out = ArrayList<HumanLabeled>()
        getReadableDb().rawQuery(
            """
            SELECT m.id, m.tags, m.rejected_labels, v.image
            FROM memes m
            JOIN vectors v ON m.id = v.id
            WHERE v.model IN (?, ?) AND (m.tags LIKE '%"confirmation":"confirmed"%' OR m.rejected_labels <> '[]')
            ORDER BY m.id ASC
            """.trimIndent(),
            arrayOf(ModelRegistry.PRIMARY_MODEL_FINGERPRINT, ModelRegistry.LEGACY_S2_MODEL_FINGERPRINT)
        ).use { c ->
            while (c.moveToNext()) {
                val image = FloatBlob.fromBytes(c.getBlob(3) ?: continue)
                if (image.size != 512) continue
                // Filename-only legacy restores are not certified matches to these bytes.
                val labels = deserializeTags(c.getString(1)).filter {
                    it.label.isNotBlank() && TagMerge.isHumanTag(it) && !it.provenance.startsWith("legacy-")
                }
                val rejected = deserializeStrings(c.getString(2))
                if (labels.isNotEmpty() || rejected.isNotEmpty()) out += HumanLabeled(c.getLong(0), image, labels, rejected)
            }
        }
        out
    }

    override suspend fun machineReferenceLabels(): List<HumanLabeled> = withContext(Dispatchers.IO) {
        val out = ArrayList<HumanLabeled>()
        getReadableDb().rawQuery(
            """
            SELECT m.id, m.tags, v.image
            FROM memes m
            JOIN vectors v ON m.id = v.id
            WHERE v.model IN (?, ?) AND m.tags LIKE '%"provenance":"d1-omni%'
            ORDER BY m.id ASC
            """.trimIndent(),
            arrayOf(ModelRegistry.PRIMARY_MODEL_FINGERPRINT, ModelRegistry.LEGACY_S2_MODEL_FINGERPRINT)
        ).use { c ->
            while (c.moveToNext()) {
                val image = FloatBlob.fromBytes(c.getBlob(2) ?: continue)
                if (image.size != 512) continue
                val labels = deserializeTags(c.getString(1)).filter {
                    it.label.isNotBlank() &&
                        it.provenance.startsWith("d1-omni") &&
                        it.category in setOf("person", "character", "tv", "movie", "format") &&
                        it.label !in setOf("reaction image", "screenshot", "photo", "drawing", "portrait", "cartoon", "text meme", "image macro", "caption meme", "illustration", "selfie", "viral video", "parody", "quote")
                }
                if (labels.isNotEmpty()) out += HumanLabeled(c.getLong(0), image, labels, emptyList())
            }
        }
        out
    }

    override suspend fun imageVectors(): Map<Long, FloatArray> = withContext(Dispatchers.IO) {
        val out = HashMap<Long, FloatArray>()
        getReadableDb().rawQuery("SELECT id, image FROM vectors WHERE model IN (?, ?)", arrayOf(ModelRegistry.PRIMARY_MODEL_FINGERPRINT, ModelRegistry.LEGACY_S2_MODEL_FINGERPRINT)).use { c ->
            while (c.moveToNext()) {
                val image = FloatBlob.fromBytes(c.getBlob(1) ?: continue)
                if (image.size == 512) out[c.getLong(0)] = image
            }
        }
        out
    }

    override suspend fun idsWithScoreDomain(scoreDomain: String): Set<Long> = withContext(Dispatchers.IO) {
        val out = HashSet<Long>()
        getReadableDb().rawQuery("SELECT id FROM memes WHERE tags LIKE ?", arrayOf("%\"scoreDomain\":\"$scoreDomain\"%")).use { c ->
            while (c.moveToNext()) out += c.getLong(0)
        }
        out
    }

    override suspend fun folders(): List<Folder> = withContext(Dispatchers.IO) {
        val db = getReadableDb()
        val list = ArrayList<Folder>()
        val cursor = db.rawQuery("SELECT uri, name, added_at FROM folders ORDER BY added_at ASC", null)
        cursor.use { c ->
            while (c.moveToNext()) {
                list.add(
                    Folder(
                        uri = c.getString(0),
                        name = c.getString(1),
                        addedAt = c.getLong(2),
                    )
                )
            }
        }
        list
    }

    override suspend fun addFolder(uri: String, name: String) = withContext(Dispatchers.IO) {
        writeMutex.withLock {
            val db = getWritableDb()
            db.beginTransaction()
            try {
                val cv = ContentValues().apply {
                    put("uri", uri)
                    put("name", name)
                    put("added_at", System.currentTimeMillis())
                }
                db.insertWithOnConflict("folders", null, cv, SQLiteDatabase.CONFLICT_REPLACE)
                db.setTransactionSuccessful()
            } finally {
                db.endTransaction()
            }
            bumpRevision()
        }
    }

    override suspend fun removeFolder(uri: String) = withContext(Dispatchers.IO) {
        writeMutex.withLock {
            val db = getWritableDb()
            db.beginTransaction()
            try {
                db.delete("folders", "uri = ?", arrayOf(uri))
                db.setTransactionSuccessful()
            } finally {
                db.endTransaction()
            }
            bumpRevision()
        }
    }

    override suspend fun insertPending(
        uri: String,
        name: String,
        kind: String,
        modifiedAt: Long,
        contentHash: String,
    ): Long = withContext(Dispatchers.IO) {
        writeMutex.withLock {
            val db = getWritableDb()
            db.beginTransaction()
            try {
                val existingCursor = db.rawQuery("SELECT id, content_hash FROM memes WHERE uri = ?", arrayOf(uri))
                val (existingId, existingHash) = existingCursor.use {
                    if (it.moveToNext()) Pair(it.getLong(0), it.getString(1) ?: "") else Pair(null, null)
                }
                if (existingId != null) {
                    if (contentHash.isNotBlank() && contentHash != existingHash) {
                        val updateCv = ContentValues().apply {
                            put("content_hash", contentHash)
                            put("modified_at", if (modifiedAt > 0L) modifiedAt else System.currentTimeMillis())
                            put("pending", 1)
                            put("index_error", "")
                            put("vision_state", "pending")
                            putNull("ocr_regions_json")
                        }
                        db.update("memes", updateCv, "id = ?", arrayOf(existingId.toString()))
                        val hashCv = ContentValues().apply {
                            put("hash", contentHash)
                            put("uri", uri)
                        }
                        db.insertWithOnConflict("content_hashes", null, hashCv, SQLiteDatabase.CONFLICT_REPLACE)
                    }
                    markSearchDirty(db, existingId)
                    db.setTransactionSuccessful()
                    return@withLock existingId
                }

                val now = System.currentTimeMillis()
                val mTime = if (modifiedAt > 0L) modifiedAt else now
                val cv = ContentValues().apply {
                    put("uri", uri)
                    put("name", name)
                    put("kind", kind)
                    put("indexed_at", now)
                    put("modified_at", mTime)
                    put("pending", 1)
                    put("vision_state", "pending")
                    put("audio_state", if (kind == "video") "pending" else "none")
                    put("content_hash", contentHash)
                }
                val id = db.insertWithOnConflict("memes", null, cv, SQLiteDatabase.CONFLICT_IGNORE)
                if (contentHash.isNotBlank()) {
                    val hashCv = ContentValues().apply {
                        put("hash", contentHash)
                        put("uri", uri)
                    }
                    db.insertWithOnConflict("content_hashes", null, hashCv, SQLiteDatabase.CONFLICT_IGNORE)
                }
                if (id > 0L) markSearchDirty(db, id)
                db.setTransactionSuccessful()
                id
            } finally {
                db.endTransaction()
            }
        }.also {
            bumpRevision()
        }
    }

    override suspend fun meme(id: Long): Meme? = withContext(Dispatchers.IO) {
        val db = getReadableDb()
        val cursor = db.rawQuery("SELECT * FROM memes WHERE id = ?", arrayOf(id.toString()))
        cursor.use { c ->
            if (c.moveToNext()) cursorToMeme(c) else null
        }
    }

    override suspend fun memeByUri(uri: String): Meme? = withContext(Dispatchers.IO) {
        val db = getReadableDb()
        val cursor = db.rawQuery("SELECT * FROM memes WHERE uri = ?", arrayOf(uri))
        cursor.use { c ->
            if (c.moveToNext()) cursorToMeme(c) else null
        }
    }

    override suspend fun page(
        limit: Int,
        after: PageCursor?,
        kind: String?,
        tag: String?,
    ): List<Meme> = withContext(Dispatchers.IO) {
        val db = getReadableDb()
        val whereClauses = ArrayList<String>()
        val args = ArrayList<String>()

        if (after != null) {
            whereClauses.add("(modified_at < ? OR (modified_at = ? AND id < ?))")
            args.add(after.modifiedAt.toString())
            args.add(after.modifiedAt.toString())
            args.add(after.id.toString())
        }
        if (!kind.isNullOrBlank()) {
            whereClauses.add("kind = ?")
            args.add(kind)
        }
        if (!tag.isNullOrBlank()) {
            whereClauses.add("tags LIKE ?")
            args.add("%\"label\":\"$tag\"%")
        }

        val whereSql = if (whereClauses.isNotEmpty()) "WHERE " + whereClauses.joinToString(" AND ") else ""
        val sql = "SELECT * FROM memes $whereSql ORDER BY modified_at DESC, id DESC LIMIT ?"
        args.add(limit.toString())

        val list = ArrayList<Meme>()
        val cursor = db.rawQuery(sql, args.toTypedArray())
        cursor.use { c ->
            while (c.moveToNext()) {
                list.add(cursorToMeme(c))
            }
        }
        list
    }

    @OptIn(InternalCoroutinesApi::class)
    override suspend fun search(
        text: String,
        vector: FloatArray?,
        kind: String?,
        tag: String?,
        limit: Int,
        after: SearchCursor?,
    ): List<SearchHit> = withContext(Dispatchers.IO) {
        require(limit in 1..256) { "Search page size must be 1–256" }
        val db = getReadableDb()
        val cleanQuery = text.trim()
        val semantic = vector != null && vector.isNotEmpty()
        if (cleanQuery.isEmpty() && !semantic) {
            return@withContext page(limit, after?.let { PageCursor(it.modifiedAt, it.id) }, kind, tag)
                .map { SearchHit(it, 1f) }
        }
        val coroutine = currentCoroutineContext()
        val distilled = SocialReplyIntent.distill(cleanQuery, keepShort = !semantic)
        val exactTerms = distilled.exactTerms
        val openConcepts = if (semantic) OpenVocabConcepts.load(context) else null
        val conceptProto = openConcepts?.conceptPrototype(distilled.cleanedText)
        val semanticTerms = if (semantic && vector != null) {
            (distilled.socialTerms + openConcepts?.semanticQueryTerms(vector).orEmpty() + curatedAliasesForQuery(exactTerms)) - exactTerms.toSet()
        } else {
            (distilled.socialTerms + curatedAliasesForQuery(exactTerms)) - exactTerms.toSet()
        }
        val phrase = SearchText.phraseKey(distilled.cleanedText)
        val hasPhrase = !distilled.isPastedPost && !distilled.pureSlangReaction && SearchText.phraseTokenCount(phrase) >= 2
        val copyCounts = getCopyCountsForQuery(SearchText.phraseKey(text))
        val comparator = compareBy<SearchHit>({ it.score }, { it.meme.modifiedAt }, { it.meme.id })
        val top = PriorityQueue(limit, comparator)
        val signal = CancellationSignal()
        val cancellation = coroutine.job.invokeOnCompletion(onCancelling = true, invokeImmediately = true) { cause ->
            if (cause != null) signal.cancel()
        }
        val emptyVector = FloatArray(0)
        val tagKey = tag?.takeIf { it.isNotBlank() }?.let(TagMerge::normalizeTagLabel)
        try {
            val resident = ensureResidentIndex(db, signal, needVectors = semantic)
            if (resident != null) {
                val paddedPhrase = if (hasPhrase) " $phrase " else ""
                // 100% RAM-only fast path: zero SQLite queries, zero FTS segment merges, NEON batch dense cosines!
                val rEntries = resident.entries
                val totalDocs = rEntries.size.coerceAtLeast(1)
                val expanded = if (exactTerms.isEmpty()) SearchVocab.ExpandedQueryTerms(emptyList(), emptyList())
                    else resident.vocab.expandSeparated(exactTerms, lastIsPrefix = !distilled.isPastedPost && !text.endsWith(" "))
                val hasNonScaffold = exactTerms.size >= 2 && exactTerms.any { it !in SocialReplyIntent.SCAFFOLD_WORDS }
                var totalExactW = 0f
                val exactWeights = FloatArray(exactTerms.size) { idx ->
                    val term = exactTerms[idx]
                    val df = resident.docFreq[term] ?: 0
                    var w = kotlin.math.ln(1.0 + (totalDocs + 1.0) / (df + 1.0)).toFloat()
                    if (hasNonScaffold && term in SocialReplyIntent.SCAFFOLD_WORDS) w = 0.005f
                    totalExactW += w
                    w
                }
                val denseScores = if (semantic && vector != null) {
                    SearchRanking.batchDenseScoresQuantized(
                        queryVec = vector,
                        protoVec = conceptProto,
                        imageMatInt8 = resident.imageMatInt8,
                        imageRabit64 = resident.imageRabit64,
                        hasImage = resident.hasImage,
                        imgCslsHubness = resident.imgCslsHubness,
                        scenePoolInt8 = resident.scenePoolInt8,
                        sceneOffsets = resident.sceneOffsets,
                        captionMatInt8 = resident.captionMatInt8,
                        hasCaption = resident.hasCaption,
                        capHubness = resident.capHubness,
                        count = rEntries.size,
                    )
                } else null

                var anyWholeOrFuzzyMatch = false
                if (!semantic) {
                    for (entry in rEntries) {
                        if (!kind.isNullOrBlank() && entry.meme.kind != kind) continue
                        if (tagKey != null && tagKey !in entry.normalizedTagSet) continue
                        if (exactTerms.any { it in entry.docWords } ||
                            semanticTerms.any { it in entry.docWords } ||
                            expanded.typoCorrections.any { it in entry.docWords } ||
                            expanded.prefixCompletions.any { it in entry.docWords }
                        ) {
                            anyWholeOrFuzzyMatch = true
                            break
                        }
                    }
                }
                for (idx in rEntries.indices) {
                    if ((idx and 127) == 127) coroutine.ensureActive()
                    val entry = rEntries[idx]
                    val meme = entry.meme
                    if (!kind.isNullOrBlank() && meme.kind != kind) continue
                    if (tagKey != null && tagKey !in entry.normalizedTagSet) continue
                    val phraseHit = hasPhrase && SearchText.containsPaddedPhrase(entry.paddedPhraseDoc, paddedPhrase)
                    val baseDense = if (denseScores != null) denseScores[idx] else 0f
                    val score = SearchRanking.calibratedResidentScore(
                        semantic = semantic,
                        baseDenseScore = baseDense,
                        queryVec = vector,
                        conceptProto = conceptProto,
                        scenesFlat = null,
                        imageCos = 0f,
                        exactTerms = exactTerms,
                        exactTermWeights = exactWeights,
                        totalExactWeight = totalExactW,
                        semanticTerms = semanticTerms,
                        typoTerms = expanded.typoCorrections,
                        prefixTerms = expanded.prefixCompletions,
                        humanTagWords = entry.humanTagWords,
                        tagWords = entry.tagWords,
                        quoteWords = entry.quoteWords,
                        captionWords = entry.captionWords,
                        extraWords = entry.extraWords,
                        allDocWords = entry.docWords,
                        phraseMatched = phraseHit,
                        pureSlangReaction = distilled.pureSlangReaction,
                        copyCount = meme.copyCount,
                    )
                    val count = copyCounts[meme.id] ?: 0
                    val sentBoost = SearchRanking.copyQueryBoost(count)
                    val finalScore = when {
                        sentBoost > 0f && (!score.isFinite() || score <= 0f) -> sentBoost
                        !score.isFinite() -> continue
                        !semantic && score <= 0f -> {
                            if (!anyWholeOrFuzzyMatch && exactTerms.any { entry.document.contains(it) }) 0.05f + sentBoost else continue
                        }
                        else -> score + sentBoost
                    }
                    if (after != null) {
                        val comparison = compareValues(finalScore, after.score).takeIf { it != 0 }
                            ?: compareValues(meme.modifiedAt, after.modifiedAt).takeIf { it != 0 }
                            ?: compareValues(meme.id, after.id)
                        if (comparison >= 0) continue
                    }
                    val candidate = SearchHit(meme, finalScore)
                    if (top.size < limit) top.offer(candidate)
                    else if (comparator.compare(candidate, top.peek()) > 0) {
                        top.poll()
                        top.offer(candidate)
                    }
                }
                val rows = ArrayList<SearchHit>(top.size)
                while (top.isNotEmpty()) rows.add(top.poll())
                rows.reverse()
                return@withContext rows
            }

            // Fallback streaming SQLite path for libraries > 6,000 items
            val vocab = if (exactTerms.isEmpty()) null else getSearchVocab()
            val expanded = if (vocab == null) SearchVocab.ExpandedQueryTerms(emptyList(), emptyList())
                else vocab.expandSeparated(exactTerms, lastIsPrefix = !distilled.isPastedPost && !text.endsWith(" "))
            val ftsExactQuery = SearchRanking.buildFtsMatchQuery(exactTerms)
            val ftsLexicalQuery = SearchRanking.buildFtsMatchQuery(exactTerms, (distilled.socialTerms + expanded.all).toList())
            val totalDocs = db.rawQuery("SELECT COUNT(*) FROM memes", null).use { c ->
                if (c.moveToNext()) c.getInt(0).coerceAtLeast(1) else 1
            }
            val exactWeights = FloatArray(exactTerms.size) { idx ->
                val term = exactTerms[idx]
                val df = vocab?.frequency(term) ?: 0
                var w = kotlin.math.ln(1.0 + (totalDocs + 1.0) / (df + 1.0)).toFloat()
                if (term in SocialReplyIntent.SCAFFOLD_WORDS && exactTerms.size >= 2) w *= 0.22f
                w
            }
            val seenIds = HashSet<Long>()
            fun scan(useFts: Boolean) {
                val args = ArrayList<String>()
                val filters = ArrayList<String>()
                val rank: String
                val from: String
                // Semantic scans score every meme; pre-query FTS strictly on exactTerms so prefix/typo expansions
                // never hijack BM25 column weights.
                val ftsRanks: Map<Long, ByteArray>? = if (useFts && semantic && ftsExactQuery.isNotBlank()) {
                    HashMap<Long, ByteArray>().also { ranks ->
                        db.rawQuery(
                            "SELECT rowid, matchinfo(meme_search_fts, 'pcx') FROM meme_search_fts WHERE meme_search_fts MATCH ?",
                            arrayOf(ftsExactQuery), signal,
                        ).use { c -> while (c.moveToNext()) ranks[c.getLong(0)] = c.getBlob(1) }
                    }
                } else null
                if (ftsRanks != null) {
                    rank = "NULL AS fts_rank"
                    from = "memes m LEFT JOIN vectors v ON m.id = v.id"
                } else if (useFts && !semantic) {
                    rank = "matchinfo(meme_search_fts, 'pcx') AS fts_rank"
                    from = "meme_search_fts JOIN memes m ON m.id = meme_search_fts.rowid LEFT JOIN vectors v ON m.id = v.id"
                    filters.add("meme_search_fts MATCH ?")
                    args.add(ftsLexicalQuery)
                } else {
                    rank = "NULL AS fts_rank"
                    from = "memes m LEFT JOIN vectors v ON m.id = v.id"
                    if (!semantic && exactTerms.isNotEmpty()) {
                        val fields = listOf("ocr_text", "vlm_ocr", "name", "caption", "transcript", "tags", "extra_terms", "cloud_caption", "cloud_terms")
                        filters.add(exactTerms.joinToString(" OR ", "(", ")") {
                            fields.joinToString(" OR ", "(", ")") { field ->
                                args.add("%${it.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")}%")
                                "m.$field LIKE ? ESCAPE '\\'"
                            }
                        })
                    }
                }
                if (!kind.isNullOrBlank()) {
                    filters.add("m.kind = ?")
                    args.add(kind)
                }
                val where = if (filters.isEmpty()) "" else " WHERE ${filters.joinToString(" AND ")}"
                val sql = "SELECT m.*, v.image, v.caption AS caption_vec, v.scenes AS scenes_vec, v.model AS vec_model, $rank FROM $from$where"
                db.rawQuery(sql, args.toTypedArray(), signal).use { cursor ->
                    val imageColumn = cursor.getColumnIndexOrThrow("image")
                    val captionColumn = cursor.getColumnIndexOrThrow("caption_vec")
                    val scenesColumn = cursor.getColumnIndexOrThrow("scenes_vec")
                    val modelColumn = cursor.getColumnIndexOrThrow("vec_model")
                    val rankColumn = cursor.getColumnIndexOrThrow("fts_rank")
                    var count = 0
                    while (cursor.moveToNext()) {
                        if (++count % 32 == 0) coroutine.ensureActive()
                        val meme = cursorToMeme(cursor)
                        seenIds.add(meme.id)
                        if (tagKey != null && meme.tags.none { TagMerge.normalizeTagLabel(it.label) == tagKey }) continue
                        val labels = meme.tags.map { it.label }
                        val compatible = semantic && !cursor.isNull(modelColumn) && ModelRegistry.isCompatiblePrimaryModel(cursor.getString(modelColumn))
                        val image = if (compatible && !cursor.isNull(imageColumn)) FloatBlob.fromBytes(cursor.getBlob(imageColumn)) else emptyVector
                        val caption = if (compatible && !cursor.isNull(captionColumn)) FloatBlob.fromBytes(cursor.getBlob(captionColumn)) else null
                        val scenes = if (compatible && !cursor.isNull(scenesColumn)) FloatBlob.fromBytes(cursor.getBlob(scenesColumn)) else null
                        val document = SearchText.assembleSearchText(
                            meme.ocr, meme.name, meme.caption, meme.transcript, labels, meme.extraTerms,
                            meme.cloudCaption, meme.cloudTerms, meme.vlmOcr,
                        )
                        val rankBlob = if (ftsRanks != null) ftsRanks[meme.id] else if (!cursor.isNull(rankColumn)) cursor.getBlob(rankColumn) else null
                        val bm25 = if (rankBlob != null) SearchRanking.calculateFts4Bm25(rankBlob, totalDocs = totalDocs) else 0f
                        val phraseHit = hasPhrase && SearchText.containsPhrase(SearchText.phraseKey(document), phrase)
                        val score = SearchRanking.calibratedSearchScore(
                            queryVec = vector,
                            conceptProto = conceptProto,
                            exactTerms = exactTerms,
                            exactTermWeights = exactWeights,
                            semanticTerms = semanticTerms,
                            typoTerms = expanded.typoCorrections,
                            prefixTerms = expanded.prefixCompletions,
                            imageVec = image,
                            captionVec = caption,
                            scenesFlat = scenes,
                            document = document,
                            tagLabels = labels,
                            bm25Exact = bm25,
                            phraseMatched = phraseHit,
                            copyCount = meme.copyCount,
                        )
                        val count = copyCounts[meme.id] ?: 0
                        val sentBoost = SearchRanking.copyQueryBoost(count)
                        val finalScore = when {
                            sentBoost > 0f && (!score.isFinite() || score <= 0f) -> sentBoost
                            !score.isFinite() -> continue
                            !semantic && score <= 0f -> {
                                if (!useFts && exactTerms.any { document.contains(it) }) 0.05f + sentBoost else continue
                            }
                            else -> score + sentBoost
                        }
                        if (after != null) {
                            val comparison = compareValues(finalScore, after.score).takeIf { it != 0 }
                                ?: compareValues(meme.modifiedAt, after.modifiedAt).takeIf { it != 0 }
                                ?: compareValues(meme.id, after.id)
                            if (comparison >= 0) continue
                        }
                        val candidate = SearchHit(meme, finalScore)
                        if (top.size < limit) top.offer(candidate)
                        else if (comparator.compare(candidate, top.peek()) > 0) {
                            top.poll()
                            top.offer(candidate)
                        }
                    }
                }
            }
            var useFts = if (semantic) ftsExactQuery.isNotBlank() else ftsLexicalQuery.isNotBlank()
            if (useFts && !semantic) {
                val args = arrayListOf(ftsLexicalQuery)
                val kindClause = if (kind.isNullOrBlank()) "" else {
                    args.add(kind)
                    " AND m.kind = ?"
                }
                // ast-grep-ignore: kt-no-raw-sql-interpolation -- static optional kind filter clause with bound args
                useFts = db.rawQuery(
                    "SELECT m.tags FROM meme_search_fts JOIN memes m ON m.id = meme_search_fts.rowid WHERE meme_search_fts MATCH ?$kindClause",
                    args.toTypedArray(), signal,
                ).use { cursor ->
                    var found = false
                    while (cursor.moveToNext()) {
                        coroutine.ensureActive()
                        if (tagKey == null || deserializeTags(cursor.getString(0)).any { TagMerge.normalizeTagLabel(it.label) == tagKey }) {
                            found = true
                            break
                        }
                    }
                    found
                }
            }
            scan(useFts)
            for ((boostId, count) in copyCounts) {
                if (boostId in seenIds) continue
                val meme = meme(boostId) ?: continue
                if (!kind.isNullOrBlank() && meme.kind != kind) continue
                if (tagKey != null && meme.tags.none { TagMerge.normalizeTagLabel(it.label) == tagKey }) continue
                val sentBoost = SearchRanking.copyQueryBoost(count)
                val finalScore = sentBoost
                if (after != null) {
                    val comparison = compareValues(finalScore, after.score).takeIf { it != 0 }
                        ?: compareValues(meme.modifiedAt, after.modifiedAt).takeIf { it != 0 }
                        ?: compareValues(meme.id, after.id)
                    if (comparison >= 0) continue
                }
                val candidate = SearchHit(meme, finalScore)
                if (top.size < limit) top.offer(candidate)
                else if (comparator.compare(candidate, top.peek()) > 0) {
                    top.poll()
                    top.offer(candidate)
                }
            }
            val rows = ArrayList<SearchHit>(top.size)
            while (top.isNotEmpty()) rows.add(top.poll())
            rows.reverse()
            rows
        } catch (failure: RuntimeException) {
            coroutine.ensureActive()
            throw failure
        } finally {
            cancellation.dispose()
        }
    }

    @OptIn(InternalCoroutinesApi::class)
    override suspend fun similar(id: Long, limit: Int): List<SearchHit> = withContext(Dispatchers.IO) {
        val targetVectors = vectors(id) ?: return@withContext emptyList()
        if (targetVectors.image.isEmpty() || !ModelRegistry.isCompatiblePrimaryModel(targetVectors.model)) {
            return@withContext emptyList()
        }

        val db = getReadableDb()
        val targetRecord = TagPropagation.VisualRecord(
            imageEmbedding = targetVectors.image,
            imageModel = targetVectors.model,
            visualEmbedding = targetVectors.visual,
            visualModel = targetVectors.visualModel,
        )

        data class ScoredSimilar(val meme: Meme, val score: Float)
        val candidateComparator = compareBy<ScoredSimilar>({ it.score }, { it.meme.modifiedAt }, { it.meme.id })
        val kCapacity = minOf(256, maxOf(1, limit))
        val topKHeap = PriorityQueue<ScoredSimilar>(kCapacity + 1, candidateComparator)

        val coroutine = currentCoroutineContext()
        val cancellationSignal = CancellationSignal()
        val cancellation = coroutine.job.invokeOnCompletion(onCancelling = true, invokeImmediately = true) { cause ->
            if (cause != null) cancellationSignal.cancel()
        }
        try {
            db.rawQuery(
                """
                SELECT m.*, v.image, v.caption as caption_vec, v.visual, v.visual_model, v.model as vec_model
                FROM memes m
                JOIN vectors v ON m.id = v.id
                WHERE m.id != ? AND m.pending = 0 AND v.model IN (?, ?)
                """.trimIndent(),
                arrayOf(id.toString(), ModelRegistry.PRIMARY_MODEL_FINGERPRINT, ModelRegistry.LEGACY_S2_MODEL_FINGERPRINT),
                cancellationSignal,
            ).use { c ->
                var rowCount = 0
                val imgCol = c.getColumnIndexOrThrow("image")
                val visCol = c.getColumnIndexOrThrow("visual")
                val visModCol = c.getColumnIndexOrThrow("visual_model")

                while (c.moveToNext()) {
                    rowCount++
                    if (rowCount % 32 == 0) coroutine.ensureActive()

                    val meme = cursorToMeme(c)
                    val imgBlob = if (!c.isNull(imgCol)) c.getBlob(imgCol) else null ?: continue
                    val visBlob = if (!c.isNull(visCol)) c.getBlob(visCol) else null
                    val visModel = if (!c.isNull(visModCol)) c.getString(visModCol) ?: "" else ""

                    val candRecord = TagPropagation.VisualRecord(
                        imageEmbedding = FloatBlob.fromBytes(imgBlob),
                        imageModel = ModelRegistry.PRIMARY_MODEL_FINGERPRINT,
                        visualEmbedding = if (visBlob != null) FloatBlob.fromBytes(visBlob) else null,
                        visualModel = visModel,
                    )

                    val (a, b, _) = TagPropagation.selectPairVectors(targetRecord, candRecord)
                    if (a.isNotEmpty() && a.size == b.size) {
                        val score = FloatBlob.dot(a, b)
                        val cand = ScoredSimilar(meme, score)
                        if (topKHeap.size < kCapacity) {
                            topKHeap.offer(cand)
                        } else if (candidateComparator.compare(cand, topKHeap.peek()!!) > 0) {
                            topKHeap.poll()
                            topKHeap.offer(cand)
                        }
                    }
                }
            }
        } catch (failure: RuntimeException) {
            coroutine.ensureActive()
            throw failure
        } finally {
            cancellation.dispose()
        }

        val sortedList = ArrayList<ScoredSimilar>(topKHeap.size)
        while (topKHeap.isNotEmpty()) {
            sortedList.add(topKHeap.poll()!!)
        }
        sortedList.reverse()
        sortedList.take(limit).map { SearchHit(it.meme, it.score) }
    }

    override suspend fun vectors(id: Long): VectorRecord? = withContext(Dispatchers.IO) {
        val db = getReadableDb()
        val cursor = db.rawQuery("SELECT image, caption, visual, model, visual_model, scenes FROM vectors WHERE id = ?", arrayOf(id.toString()))
        cursor.use { c ->
            if (c.moveToNext()) {
                val imgBytes = c.getBlob(0) ?: return@withContext null
                val capBytes = if (!c.isNull(1)) c.getBlob(1) else null
                val visBytes = if (!c.isNull(2)) c.getBlob(2) else null
                val model = c.getString(3) ?: ""
                val visualModel = c.getString(4) ?: ""
                val scenesBytes = if (c.columnCount > 5 && !c.isNull(5)) c.getBlob(5) else null

                VectorRecord(
                    id = id,
                    image = FloatBlob.fromBytes(imgBytes),
                    caption = if (capBytes != null) FloatBlob.fromBytes(capBytes) else null,
                    visual = if (visBytes != null) FloatBlob.fromBytes(visBytes) else null,
                    model = model,
                    visualModel = visualModel,
                    scenes = if (scenesBytes != null) FloatBlob.fromBytes(scenesBytes) else null,
                )
            } else null
        }
    }

    override suspend fun vectorSample(limit: Int): List<VectorRecord> = withContext(Dispatchers.IO) {
        val db = getReadableDb()
        val list = ArrayList<VectorRecord>()
        val cursor = db.rawQuery(
            "SELECT id, image, caption, visual, model, visual_model, scenes FROM vectors WHERE model IN (?, ?) ORDER BY id DESC LIMIT ?",
            arrayOf(ModelRegistry.PRIMARY_MODEL_FINGERPRINT, ModelRegistry.LEGACY_S2_MODEL_FINGERPRINT, limit.toString())
        )
        cursor.use { c ->
            while (c.moveToNext()) {
                val id = c.getLong(0)
                val imgBytes = c.getBlob(1) ?: continue
                val capBytes = if (!c.isNull(2)) c.getBlob(2) else null
                val visBytes = if (!c.isNull(3)) c.getBlob(3) else null
                val model = c.getString(4) ?: ""
                val visualModel = c.getString(5) ?: ""
                val scenesBytes = if (c.columnCount > 6 && !c.isNull(6)) c.getBlob(6) else null

                list.add(
                    VectorRecord(
                        id = id,
                        image = FloatBlob.fromBytes(imgBytes),
                        caption = if (capBytes != null) FloatBlob.fromBytes(capBytes) else null,
                        visual = if (visBytes != null) FloatBlob.fromBytes(visBytes) else null,
                        model = model,
                        visualModel = visualModel,
                        scenes = if (scenesBytes != null) FloatBlob.fromBytes(scenesBytes) else null,
                    )
                )
            }
        }
        list
    }

    override suspend fun pending(limit: Int): List<Meme> = withContext(Dispatchers.IO) {
        val db = getReadableDb()
        val list = ArrayList<Meme>()
        val cursor = db.rawQuery("SELECT * FROM memes WHERE pending = 1 ORDER BY modified_at DESC, id DESC LIMIT ?", arrayOf(limit.toString()))
        cursor.use { c ->
            while (c.moveToNext()) {
                list.add(cursorToMeme(c))
            }
        }
        list
    }

    override fun allMemes(): Flow<Meme> = flow {
        var cursor: PageCursor? = null
        val batchSize = 100
        while (true) {
            val batch = page(limit = batchSize, after = cursor, kind = null, tag = null)
            if (batch.isEmpty()) break
            for (m in batch) {
                emit(m)
            }
            val last = batch.last()
            cursor = PageCursor(last.modifiedAt, last.id)
            if (batch.size < batchSize) break
        }
    }.flowOn(Dispatchers.IO)

    override suspend fun completeIndex(
        id: Long,
        analysis: LocalAnalysis,
        model: String,
        thumbUri: String,
    ) = withContext(Dispatchers.IO) {
        writeMutex.withLock {
            // Teachings imported before this meme had a vector attach to it now that it has one; read
            // under the writer lock so a teaching import committing alongside is never missed.
            val showing = if (ModelRegistry.isCompatiblePrimaryModel(model)) teachingsShowing(analysis.image, comparableTeachings()) else emptyMap()
            val db = getWritableDb()
            var labeled = false
            db.beginTransaction()
            try {
                val currentMeme = meme(id) ?: return@withLock
                val now = System.currentTimeMillis()

                // Fresh analysis replaces recomputed machine tags, and per-meme rejections veto machine
                // tags. Human tags come from the current row and always stay (tagging one by hand
                // withdraws a matching rejection).
                val rejected = currentMeme.rejectedLabels.map { TagMerge.normalizeTagLabel(it) }.toSet()
                val survivingMachine = currentMeme.tags.filter { !TagMerge.isHumanTag(it) && TagMerge.survivesReclassification(it) }
                val machine = (survivingMachine + analysis.tags.filterNot(TagMerge::isHumanTag))
                    .filter { !rejected.contains(TagMerge.normalizeTagLabel(it.label)) }
                var mergedTerms = analysis.extraTerms
                for (st in survivingMachine) {
                    if (!rejected.contains(TagMerge.normalizeTagLabel(st.label))) {
                        mergedTerms = TagMerge.termsWithLabel(mergedTerms, st.label)
                    }
                }
                val classified = Labeled(
                    tags = TagMerge.mergeDurableTags(currentMeme.tags.filter(TagMerge::isHumanTag) + machine),
                    terms = TagMerge.withoutRejectedTerms(mergedTerms, rejected),
                    rejected = currentMeme.rejectedLabels,
                    cloudCaption = currentMeme.cloudCaption,
                    cloudTerms = currentMeme.cloudTerms,
                )
                val attached = attachTeachings(classified, showing)
                val result = attached ?: classified
                val human = result.tags.any(TagMerge::isHumanTag) || result.rejected.isNotEmpty()
                val safeCaption = result.rejected.fold(currentMeme.caption) { text, label ->
                    TagMerge.captionWithoutRejected(text, label)
                }


                val memeCv = ContentValues().apply {
                    put("ocr_text", analysis.ocr)
                    if (analysis.ocrRegions != null) {
                        put("ocr_regions_json", OcrRegionCodec.serialize(analysis.ocrRegions))
                    } else {
                        putNull("ocr_regions_json")
                    }
                    if (safeCaption != currentMeme.caption) put("caption", safeCaption)
                    put("tags", serializeTags(result.tags))
                    put("extra_terms", result.terms)
                    if (attached != null) {
                        put("rejected_labels", serializeStrings(result.rejected))
                        put("cloud_caption", result.cloudCaption)
                        put("cloud_terms", result.cloudTerms)
                    }
                    put("pending", 0)
                    put("analysis_imported", 0)
                    put("index_error", "")
                    put("indexed_at", now)
                    if (thumbUri.isNotBlank()) {
                        put("thumb_uri", thumbUri)
                    }
                }
                db.update("memes", memeCv, "id = ?", arrayOf(id.toString()))

                // Preserve existing compatible caption & visual vectors without blindly wiping them
                val existingVec = vectors(id)
                // A labeled meme's new vector changes what its labels teach.
                labeled = attached != null ||
                    human && (existingVec == null || existingVec.model != model || !existingVec.image.contentEquals(analysis.image))
                val scenesFlat = if (analysis.sceneImages.size > 1) {
                    val dim = analysis.image.size
                    val validScenes = analysis.sceneImages.filter { it.size == dim }
                    if (validScenes.size > 1) {
                        FloatArray(validScenes.size * dim).also { flat ->
                            for ((sIdx, sv) in validScenes.withIndex()) {
                                System.arraycopy(sv, 0, flat, sIdx * dim, dim)
                            }
                        }
                    } else null
                } else null

                val vecCv = ContentValues().apply {
                    put("id", id)
                    put("image", FloatBlob.toBytes(analysis.image))
                    put("model", model)
                    if (scenesFlat != null) {
                        put("scenes", FloatBlob.toBytes(scenesFlat))
                    } else if (existingVec?.scenes != null && existingVec.model == model && analysis.sceneImages.isEmpty()) {
                        put("scenes", FloatBlob.toBytes(existingVec.scenes))
                    }
                    if (existingVec != null) {
                        if (safeCaption == currentMeme.caption && existingVec.caption != null && existingVec.model == model) {
                            put("caption", FloatBlob.toBytes(existingVec.caption))
                        }
                        if (existingVec.visual != null) {
                            put("visual", FloatBlob.toBytes(existingVec.visual))
                            put("visual_model", existingVec.visualModel)
                        }
                    }
                }
                db.insertWithOnConflict("vectors", null, vecCv, SQLiteDatabase.CONFLICT_REPLACE)

                updateFtsRow(
                    db = db,
                    id = id,
                    name = currentMeme.name,
                    ocr = analysis.ocr,
                    caption = safeCaption,
                    transcript = currentMeme.transcript,
                    tags = result.tags,
                    extraTerms = result.terms,
                    cloudCaption = result.cloudCaption,
                    cloudTerms = result.cloudTerms,
                    vlmOcr = currentMeme.vlmOcr,
                )
                db.setTransactionSuccessful()
            } finally {
                db.endTransaction()
            }
            bumpRevision()
            if (labeled) bumpLabels()
        }
    }

    override suspend fun ocrRegions(id: Long): List<TextRegion>? = withContext(Dispatchers.IO) {
        getReadableDb().rawQuery(
            "SELECT ocr_regions_json FROM memes WHERE id = ?",
            arrayOf(id.toString()),
        ).use { c ->
            if (!c.moveToFirst() || c.isNull(0)) return@withContext null
            OcrRegionCodec.deserialize(c.getString(0))
        }
    }

    override suspend fun setOcrRegions(id: Long, regions: List<TextRegion>): Unit = withContext(Dispatchers.IO) {
        val serialized = OcrRegionCodec.serialize(regions)
        writeMutex.withLock {
            val db = getWritableDb()
            val cv = ContentValues().apply { put("ocr_regions_json", serialized) }
            db.update("memes", cv, "id = ?", arrayOf(id.toString()))
        }
    }

    override suspend fun setVlmOcr(id: Long, vlmOcr: String) = withContext(Dispatchers.IO) {
        val cleaned = vlmOcr.trim()
        writeMutex.withLock {
            val db = getWritableDb()
            db.beginTransaction()
            try {
                val currentMeme = meme(id) ?: return@withLock
                val cv = ContentValues().apply { put("vlm_ocr", cleaned) }
                db.update("memes", cv, "id = ?", arrayOf(id.toString()))
                updateFtsRow(
                    db = db,
                    id = id,
                    name = currentMeme.name,
                    ocr = currentMeme.ocr,
                    caption = currentMeme.caption,
                    transcript = currentMeme.transcript,
                    tags = currentMeme.tags,
                    extraTerms = currentMeme.extraTerms,
                    cloudCaption = currentMeme.cloudCaption,
                    cloudTerms = currentMeme.cloudTerms,
                    vlmOcr = cleaned,
                )
                db.setTransactionSuccessful()
            } finally {
                db.endTransaction()
            }
            bumpRevision()
        }
    }

    override suspend fun recordCopy(id: Long, query: String) = withContext(Dispatchers.IO) {
        val now = System.currentTimeMillis()
        val key = SearchText.phraseKey(query)
        writeMutex.withLock {
            val db = getWritableDb()
            val memeUpdated = db.compileStatement(
                "UPDATE memes SET copy_count = copy_count + 1, last_copied_at = ? WHERE id = ?"
            ).use {
                it.bindLong(1, now)
                it.bindLong(2, id)
                it.executeUpdateDelete() > 0
            }
            if (memeUpdated) {
                patchResidentCopyCount(id, now)
                if (key.isNotBlank()) {
                    val updated = db.compileStatement(
                        "UPDATE copy_queries SET count = count + 1, last_at = ? WHERE query = ? AND meme_id = ?"
                    ).use { stmt ->
                        stmt.bindLong(1, now)
                        stmt.bindString(2, key)
                        stmt.bindLong(3, id)
                        stmt.executeUpdateDelete()
                    }
                    if (updated == 0) {
                        try {
                            db.compileStatement(
                                "INSERT INTO copy_queries (query, meme_id, count, last_at) VALUES (?, ?, 1, ?)"
                            ).use { stmt ->
                                stmt.bindString(1, key)
                                stmt.bindLong(2, id)
                                stmt.bindLong(3, now)
                                stmt.executeInsert()
                            }
                        } catch (_: Exception) {
                            db.compileStatement(
                                "UPDATE copy_queries SET count = count + 1, last_at = ? WHERE query = ? AND meme_id = ?"
                            ).use { stmt ->
                                stmt.bindLong(1, now)
                                stmt.bindString(2, key)
                                stmt.bindLong(3, id)
                                stmt.executeUpdateDelete()
                            }
                        }
                    }
                    copyQueryCache.clear()
                }
                bumpRevision()
            }
        }
    }

    override suspend fun ocrTexts(): List<Pair<Long, String>> = withContext(Dispatchers.IO) {
        val out = ArrayList<Pair<Long, String>>()
        getReadableDb().rawQuery("SELECT id, ocr_text FROM memes WHERE ocr_text != ''", null).use { c ->
            while (c.moveToNext()) out += c.getLong(0) to c.getString(1)
        }
        out
    }

    override suspend fun transcripts(): List<Pair<Long, String>> = withContext(Dispatchers.IO) {
        val db = getReadableDb()
        val out = ArrayList<Pair<Long, String>>()
        db.rawQuery("SELECT id, transcript FROM memes WHERE transcript != ''", null).use { c ->
            while (c.moveToNext()) {
                val t = c.getString(1).orEmpty()
                if (t.isNotEmpty()) {
                    out.add(c.getLong(0) to t)
                }
            }
        }
        out
    }

    override suspend fun recentlyCopied(limit: Int, kind: String?): List<Meme> = withContext(Dispatchers.IO) {
        val db = getReadableDb()
        val args = ArrayList<String>(2)
        val kindSql = if (kind.isNullOrBlank()) "" else {
            args.add(kind)
            " AND kind = ?"
        }
        args.add(limit.coerceIn(1, 256).toString())
        val out = ArrayList<Meme>()
        // ast-grep-ignore: kt-no-raw-sql-interpolation -- static optional kind filter clause with bound args
        db.rawQuery(
            "SELECT * FROM memes WHERE copy_count > 0$kindSql ORDER BY last_copied_at DESC, copy_count DESC, id DESC LIMIT ?",
            args.toTypedArray(),
        ).use { c ->
            while (c.moveToNext()) out += cursorToMeme(c)
        }
        out
    }

    override suspend fun setCaption(
        id: Long,
        caption: String,
        tags: List<Tag>,
        vector: FloatArray?,
        state: String,
    ) {
        setCaption(id, caption, tags, vector, state, vlmOcr = "")
    }

    override suspend fun setCaption(
        id: Long,
        caption: String,
        tags: List<Tag>,
        vector: FloatArray?,
        state: String,
        vlmOcr: String,
    ) = withContext(Dispatchers.IO) {
        writeMutex.withLock {
            val db = getWritableDb()
            db.beginTransaction()
            try {
                val currentMeme = meme(id) ?: return@withLock
                val rejected = currentMeme.rejectedLabels.map { TagMerge.normalizeTagLabel(it) }.toSet()
                val safeCaption = rejected.fold(caption) { text, label ->
                    TagMerge.captionWithoutRejected(text, label)
                }
                val validTags = tags.filter {
                    !rejected.contains(TagMerge.normalizeTagLabel(it.label))
                }
                val mergedTags = TagMerge.mergeDurableTags(currentMeme.tags + validTags)
                var updatedExtra = currentMeme.extraTerms
                for (vt in validTags) {
                    updatedExtra = TagMerge.termsWithLabel(updatedExtra, vt.label)
                }
                updatedExtra = TagMerge.withoutRejectedTerms(updatedExtra, rejected)
                val effectiveVlmOcr = when {
                    vlmOcr.isNotBlank() -> vlmOcr.trim()
                    state == "done" && safeCaption != currentMeme.caption -> ""
                    else -> currentMeme.vlmOcr
                }

                val cv = ContentValues().apply {
                    put("caption", safeCaption)
                    put("tags", serializeTags(mergedTags))
                    put("extra_terms", updatedExtra)
                    put("vision_state", state)
                    put("vlm_ocr", effectiveVlmOcr)
                }
                db.update("memes", cv, "id = ?", arrayOf(id.toString()))

                if (vector != null && vector.isNotEmpty() && safeCaption == caption) {
                    val vecCv = ContentValues().apply { put("caption", FloatBlob.toBytes(vector)) }
                    db.update("vectors", vecCv, "id = ? AND model IN (?, ?)", arrayOf(id.toString(), ModelRegistry.PRIMARY_MODEL_FINGERPRINT, ModelRegistry.LEGACY_S2_MODEL_FINGERPRINT))
                } else if (safeCaption != currentMeme.caption || safeCaption != caption) {
                    val vecCv = ContentValues().apply { putNull("caption") }
                    db.update("vectors", vecCv, "id = ?", arrayOf(id.toString()))
                }
                updateFtsRow(
                    db = db,
                    id = id,
                    name = currentMeme.name,
                    ocr = currentMeme.ocr,
                    caption = safeCaption,
                    transcript = currentMeme.transcript,
                    tags = mergedTags,
                    extraTerms = updatedExtra,
                    cloudCaption = currentMeme.cloudCaption,
                    cloudTerms = currentMeme.cloudTerms,
                    vlmOcr = effectiveVlmOcr,
                )
                db.setTransactionSuccessful()
            } finally {
                db.endTransaction()
            }
            bumpRevision()
        }
    }

    override suspend fun setTranscript(id: Long, text: String, state: String) = withContext(Dispatchers.IO) {
        writeMutex.withLock {
            val db = getWritableDb()
            db.beginTransaction()
            try {
                val currentMeme = meme(id) ?: return@withLock
                val cv = ContentValues().apply {
                    put("transcript", text)
                    put("audio_state", state)
                }
                db.update("memes", cv, "id = ?", arrayOf(id.toString()))
                updateFtsRow(
                    db = db,
                    id = id,
                    name = currentMeme.name,
                    ocr = currentMeme.ocr,
                    caption = currentMeme.caption,
                    transcript = text,
                    tags = currentMeme.tags,
                    extraTerms = currentMeme.extraTerms,
                    cloudCaption = currentMeme.cloudCaption,
                    cloudTerms = currentMeme.cloudTerms,
                    vlmOcr = currentMeme.vlmOcr,
                )
                db.setTransactionSuccessful()
            } finally {
                db.endTransaction()
            }
            bumpRevision()
        }
    }

    override suspend fun setAudioState(id: Long, state: String) = withContext(Dispatchers.IO) {
        writeMutex.withLock {
            getWritableDb().compileStatement("UPDATE memes SET audio_state = ? WHERE id = ?").use {
                it.bindString(1, state)
                it.bindLong(2, id)
                it.executeUpdateDelete()
            }
            bumpRevision()
        }
    }

    override suspend fun setVisionState(id: Long, state: String) = withContext(Dispatchers.IO) {
        writeMutex.withLock {
            getWritableDb().compileStatement("UPDATE memes SET vision_state = ? WHERE id = ?").use {
                it.bindString(1, state)
                it.bindLong(2, id)
                it.executeUpdateDelete()
            }
            bumpRevision()
        }
    }

    override suspend fun setVisual(id: Long, vector: FloatArray, model: String) = withContext(Dispatchers.IO) {
        writeMutex.withLock {
            val db = getWritableDb()
            db.beginTransaction()
            try {
                val vecCv = ContentValues().apply {
                    put("visual", FloatBlob.toBytes(vector))
                    put("visual_model", model)
                }
                db.update("vectors", vecCv, "id = ?", arrayOf(id.toString()))
                val memeCv = ContentValues().apply {
                    put("visual_model", model)
                }
                db.update("memes", memeCv, "id = ?", arrayOf(id.toString()))
                db.setTransactionSuccessful()
            } finally {
                db.endTransaction()
            }
            bumpRevision()
        }
    }

    override suspend fun setThumb(id: Long, uri: String) = withContext(Dispatchers.IO) {
        writeMutex.withLock {
            val db = getWritableDb()
            db.beginTransaction()
            try {
                val cv = ContentValues().apply {
                    put("thumb_uri", uri)
                }
                db.update("memes", cv, "id = ?", arrayOf(id.toString()))
                markSearchDirty(db, id)
                db.setTransactionSuccessful()
            } finally {
                db.endTransaction()
            }
            bumpRevision()
        }
    }

    override suspend fun setContentHash(id: Long, hash: String) = withContext(Dispatchers.IO) {
        writeMutex.withLock {
            val db = getWritableDb()
            db.beginTransaction()
            try {
                // Imported analysis describes the exported bytes; once the bytes differ it no longer
                // applies, even if the new analysis has not been committed yet.
                val before = meme(id)
                val cv = ContentValues().apply {
                    put("content_hash", hash)
                    if (before != null && before.contentHash != hash) put("analysis_imported", 0)
                }
                db.update("memes", cv, "id = ?", arrayOf(id.toString()))

                val m = meme(id)
                if (m != null && hash.isNotBlank()) {
                    val hashCv = ContentValues().apply {
                        put("hash", hash)
                        put("uri", m.uri)
                    }
                    db.insertWithOnConflict("content_hashes", null, hashCv, SQLiteDatabase.CONFLICT_IGNORE)
                }
                db.setTransactionSuccessful()
            } finally {
                db.endTransaction()
            }
            bumpRevision()
        }
    }

    override suspend fun requeue(ids: List<Long>) = withContext(Dispatchers.IO) {
        if (ids.isEmpty()) return@withContext
        writeMutex.withLock {
            val db = getWritableDb()
            db.beginTransaction()
            try {
                val idList = ids.joinToString(",")
                // ast-grep-ignore: kt-no-raw-sql-interpolation -- comma-joined Long IDs only
                db.execSQL("UPDATE memes SET pending = 1, index_error = '' WHERE id IN ($idList)")
                db.setTransactionSuccessful()
            } finally {
                db.endTransaction()
            }
            bumpRevision()
        }
    }

    override suspend fun requeueFailed(): Int = withContext(Dispatchers.IO) {
        writeMutex.withLock {
            val count = getWritableDb().compileStatement(
                "UPDATE memes SET pending = 1, index_error = '' WHERE index_error <> ''"
            ).use { it.executeUpdateDelete() }
            if (count > 0) bumpRevision()
            count
        }
    }

    override suspend fun requeueTranscripts(model: String): Int = withContext(Dispatchers.IO) {
        writeMutex.withLock {
            val db = getWritableDb()
            db.beginTransaction()
            val marked = try {
                val recorded = db.rawQuery("SELECT value FROM settings WHERE key = ?", arrayOf(SPEECH_MODEL_SETTING)).use { c ->
                    if (c.moveToNext()) c.getString(0) else null
                }
                if (recorded == model) return@withLock 0
                // State only, so a transcript another writer saved meanwhile is never overwritten.
                val count = db.compileStatement(
                    "UPDATE memes SET audio_state = 'pending' WHERE kind = 'video' AND audio_state <> 'pending'"
                ).use { it.executeUpdateDelete() }
                val cv = ContentValues().apply {
                    put("key", SPEECH_MODEL_SETTING)
                    put("value", model)
                }
                db.insertWithOnConflict("settings", null, cv, SQLiteDatabase.CONFLICT_REPLACE)
                db.setTransactionSuccessful()
                count
            } finally {
                db.endTransaction()
            }
            if (marked > 0) bumpRevision()
            marked
        }
    }

    override suspend fun enrichmentCounts(): EnrichmentCounts = withContext(Dispatchers.IO) {
        getReadableDb().rawQuery(
            """
            SELECT COUNT(*),
                   SUM(pending = 0 AND index_error = ''),
                   SUM(pending = 1 AND index_error = ''),
                   SUM(index_error <> ''),
                   SUM(pending = 0 AND index_error = '' AND vision_state = 'pending'),
                   SUM(pending = 0 AND vision_state = 'failed'),
                   SUM(kind = 'video'),
                   SUM(kind = 'video' AND pending = 0 AND index_error = '' AND audio_state = 'pending'),
                   SUM(kind = 'video' AND audio_state = 'failed'),
                   SUM(kind = 'video' AND pending = 0 AND index_error = '' AND thumb_uri = ''),
                   SUM(pending = 0 AND index_error = '' AND vision_state = 'done'),
                   SUM(kind = 'video' AND pending = 0 AND index_error = '' AND audio_state = 'done')
            FROM memes
            """.trimIndent(),
            null,
        ).use { c ->
            if (!c.moveToNext()) return@use EnrichmentCounts()
            EnrichmentCounts(
                total = c.getInt(0),
                indexed = c.getInt(1),
                waiting = c.getInt(2),
                indexFailed = c.getInt(3),
                captionsWaiting = c.getInt(4),
                captionsFailed = c.getInt(5),
                videos = c.getInt(6),
                transcriptsWaiting = c.getInt(7),
                transcriptsFailed = c.getInt(8),
                postersMissing = c.getInt(9),
                captionsDone = c.getInt(10),
                transcriptsDone = c.getInt(11),
            )
        }
    }

    override suspend fun idsMissingVisual(): Set<Long> = withContext(Dispatchers.IO) {
        // No vectors row and a row with a NULL visual both count, matching `vectors(id)?.visual == null`.
        getReadableDb().rawQuery(
            "SELECT m.id FROM memes m LEFT JOIN vectors v ON v.id = m.id WHERE v.visual IS NULL",
            null,
        ).use { c ->
            val ids = HashSet<Long>(c.count)
            while (c.moveToNext()) ids += c.getLong(0)
            ids
        }
    }

    override suspend fun captionsWithoutVectors(model: String, limit: Int): List<Long> = withContext(Dispatchers.IO) {
        getReadableDb().rawQuery(
            """
            SELECT m.id FROM memes m JOIN vectors v ON v.id = m.id AND v.model = ?
            WHERE m.vision_state = 'done' AND m.caption <> '' AND v.caption IS NULL
            ORDER BY m.id LIMIT ?
            """.trimIndent(),
            arrayOf(model, limit.toString()),
        ).use { c -> buildList { while (c.moveToNext()) add(c.getLong(0)) } }
    }

    override suspend fun setCaptionVector(id: Long, caption: String, vector: FloatArray): Boolean = withContext(Dispatchers.IO) {
        writeMutex.withLock {
            val written = getWritableDb().compileStatement(
                """
                UPDATE vectors SET caption = ? WHERE id = ? AND model IN (?, ?)
                AND EXISTS (SELECT 1 FROM memes WHERE id = ? AND caption = ? AND vision_state = 'done')
                """.trimIndent(),
            ).use {
                it.bindBlob(1, FloatBlob.toBytes(vector))
                it.bindLong(2, id)
                it.bindString(3, ModelRegistry.PRIMARY_MODEL_FINGERPRINT)
                it.bindString(4, ModelRegistry.LEGACY_S2_MODEL_FINGERPRINT)
                it.bindLong(5, id)
                it.bindString(6, caption)
                it.executeUpdateDelete() > 0
            }
            if (written) {
                markSearchDirty(getWritableDb(), id)
                bumpRevision()
            }
            written
        }
    }

    override suspend fun recoverKilled(stage: String, inFlightKey: String, onceKey: String): KilledRecovery? =
        withContext(Dispatchers.IO) {
            val column = when (stage) {
                "vision" -> "vision_state"
                "audio" -> "audio_state"
                else -> throw IllegalArgumentException("No enrichment stage named $stage")
            }
            writeMutex.withLock {
                val db = getWritableDb()
                fun read(key: String): String? =
                    db.rawQuery("SELECT value FROM settings WHERE key = ?", arrayOf(key)).use { if (it.moveToNext()) it.getString(0) else null }
                fun write(key: String, value: String) {
                    db.insertWithOnConflict("settings", null, ContentValues().apply { put("key", key); put("value", value) }, SQLiteDatabase.CONFLICT_REPLACE)
                }
                db.beginTransaction()
                val outcome = try {
                    val id = read(inFlightKey)?.toLongOrNull()
                    val recovery = if (id == null) null else {
                        write(inFlightKey, "")
                        // ast-grep-ignore: kt-no-raw-sql-interpolation -- static internal column name with bound id arg
                        val stranded = db.rawQuery("SELECT 1 FROM memes WHERE id = ? AND $column = 'failed'", arrayOf(id.toString())).use { it.moveToNext() }
                        val once = read(onceKey).orEmpty().split(',').mapNotNull(String::toLongOrNull).toSet()
                        when {
                            !stranded -> null
                            id in once -> KilledRecovery(id, retried = false)
                            else -> {
                                // ast-grep-ignore: kt-no-raw-sql-interpolation -- static internal column name with bound id arg
                                db.execSQL("UPDATE memes SET $column = 'pending' WHERE id = ?", arrayOf<Any>(id))
                                write(onceKey, (once + id).joinToString(","))
                                KilledRecovery(id, retried = true)
                            }
                        }
                    }
                    db.setTransactionSuccessful()
                    recovery
                } finally {
                    db.endTransaction()
                }
                if (outcome?.retried == true) bumpRevision()
                outcome
            }
        }

    override suspend fun requeueFailedEnrichment(stage: String): Int = withContext(Dispatchers.IO) {
        val sql = when (stage) {
            "vision" -> "UPDATE memes SET vision_state = 'pending' WHERE vision_state = 'failed'"
            "audio" -> "UPDATE memes SET audio_state = 'pending' WHERE kind = 'video' AND audio_state = 'failed'"
            else -> throw IllegalArgumentException("No enrichment stage named $stage")
        }
        writeMutex.withLock {
            val count = getWritableDb().compileStatement(sql).use { it.executeUpdateDelete() }
            if (count > 0) bumpRevision()
            count
        }
    }

    override suspend fun requeueAllTranscripts(): Int = withContext(Dispatchers.IO) {
        writeMutex.withLock {
            // State only, as for a new speech model: a transcript stays searchable until its replacement is saved.
            val count = getWritableDb().compileStatement(
                "UPDATE memes SET audio_state = 'pending' WHERE kind = 'video' AND audio_state <> 'pending'"
            ).use { it.executeUpdateDelete() }
            if (count > 0) bumpRevision()
            count
        }
    }

    override suspend fun markIndexFailed(id: Long, reason: String) = withContext(Dispatchers.IO) {
        writeMutex.withLock {
            val db = getWritableDb()
            db.beginTransaction()
            try {
                val failureReason = reason.ifBlank { "Analysis failed" }
                db.execSQL("UPDATE memes SET pending = 0, index_error = ? WHERE id = ?", arrayOf(failureReason, id))
                var memeName = "meme $id"
                db.rawQuery("SELECT name FROM memes WHERE id = ?", arrayOf(id.toString())).use { c ->
                    if (c.moveToNext()) memeName = c.getString(0) ?: memeName
                }
                writeErrorLocked(db, memeName, "index", failureReason)
                db.setTransactionSuccessful()
            } finally {
                db.endTransaction()
            }
            bumpRevision()
        }
    }

    override suspend fun setCloud(id: Long, result: CloudResult): Boolean = withContext(Dispatchers.IO) {
        if (result.expectedEvidence.isBlank()) return@withContext false

        writeMutex.withLock {
            val db = getWritableDb()
            db.beginTransaction()
            try {
                val currentMeme = meme(id) ?: return@withLock false
                val currentVec = vectors(id)

                if (currentMeme.contentHash != result.contentHash) {
                    return@withLock false
                }

                val expectedStamp = cloudEvidenceStamp(currentMeme)
                if (result.expectedEvidence != expectedStamp) {
                    return@withLock false
                }

                val curModel = currentVec?.model ?: ""
                if (result.embeddingModel != curModel) {
                    return@withLock false
                }
                val curVecStamp = cloudVectorStamp(currentVec)
                if (result.expectedVectorHash != curVecStamp) {
                    return@withLock false
                }

                val rejected = currentMeme.rejectedLabels.map { TagMerge.normalizeTagLabel(it) }.toSet()
                val cloudTags = result.tags
                    .filter { !rejected.contains(TagMerge.normalizeTagLabel(it.label)) }
                    .map {
                        it.copy(
                            source = "cloud",
                            scoreDomain = if (it.scoreDomain.isNotBlank()) it.scoreDomain else "uncalibrated",
                            confirmation = "unreviewed",
                            provenance = if (it.provenance.isNotBlank()) it.provenance else result.model,
                        )
                    }

                // Keep manual truth; never let cloud overwrite manual or exemplar
                val nonCloudTags = currentMeme.tags.filter { it.source != "cloud" }
                val mergedTags = TagMerge.mergeDurableTags(nonCloudTags + cloudTags)
                val cloudTerms = TagMerge.withoutRejectedTerms(result.terms, rejected)

                val cv = ContentValues().apply {
                    put("cloud_caption", result.caption)
                    put("cloud_terms", cloudTerms)
                    put("tags", serializeTags(mergedTags))
                    put("cloud_observation", serializeCloudResult(result))
                }
                db.update("memes", cv, "id = ?", arrayOf(id.toString()))
                updateFtsRow(
                    db = db,
                    id = id,
                    name = currentMeme.name,
                    ocr = currentMeme.ocr,
                    caption = currentMeme.caption,
                    transcript = currentMeme.transcript,
                    tags = mergedTags,
                    extraTerms = currentMeme.extraTerms,
                    cloudCaption = result.caption,
                    cloudTerms = cloudTerms,
                    vlmOcr = currentMeme.vlmOcr,
                )
                db.setTransactionSuccessful()
            } finally {
                db.endTransaction()
            }
            bumpRevision()
            true
        }
    }

    override suspend fun forgetCloud() = withContext(Dispatchers.IO) {
        writeMutex.withLock {
            val db = getWritableDb()
            db.beginTransaction()
            try {
                db.execSQL("UPDATE memes SET cloud_caption = '', cloud_terms = '', cloud_observation = ''")
                val cursor = db.rawQuery("SELECT id, tags, name, ocr_text, caption, transcript, extra_terms, vlm_ocr FROM memes", null)
                cursor.use { c ->
                    while (c.moveToNext()) {
                        val id = c.getLong(0)
                        val rawTags = c.getString(1)
                        val name = c.getString(2)
                        val ocr = c.getString(3)
                        val cap = c.getString(4)
                        val trans = c.getString(5)
                        val extra = c.getString(6)
                        val vlmOcr = if (!c.isNull(7)) c.getString(7) ?: "" else ""

                        val filtered = deserializeTags(rawTags).filter {
                            it.source != "cloud" && it.source != "cloud_hint" || it.confirmation == "confirmed"
                        }
                        val cv = ContentValues().apply {
                            put("tags", serializeTags(filtered))
                        }
                        db.update("memes", cv, "id = ?", arrayOf(id.toString()))
                        updateFtsRow(db, id, name, ocr, cap, trans, filtered, extra, vlmOcr = vlmOcr)
                    }
                }
                db.setTransactionSuccessful()
            } finally {
                db.endTransaction()
            }
            bumpRevision()
        }
    }

    override suspend fun manualTag(
        ids: List<Long>,
        label: String,
        category: String,
        spread: Boolean,
    ): Int = withContext(Dispatchers.IO) {
        if (ids.isEmpty() || label.isBlank()) return@withContext 0
        val normLabel = TagMerge.normalizeTagLabel(label)

        writeMutex.withLock {
            val db = getWritableDb()
            db.beginTransaction()
            val affected = try {
                var directlyTagged = 0
                val directTags = Tag(
                    label = normLabel,
                    category = category,
                    score = 1.0f,
                    source = "manual",
                    scoreDomain = "user",
                    confirmation = "confirmed",
                    provenance = "user",
                )

                for (id in ids) {
                    val currentMeme = meme(id) ?: continue
                    val (updatedTags, updatedTerms) = TagMerge.upsertDurableTag(currentMeme.tags, currentMeme.extraTerms, directTags)
                    // Tagging X by hand is the newest decision: it withdraws an earlier "not X".
                    val updatedRejected = currentMeme.rejectedLabels.filter { TagMerge.normalizeTagLabel(it) != normLabel }
                    val cv = ContentValues().apply {
                        put("tags", serializeTags(updatedTags))
                        put("extra_terms", updatedTerms)
                        put("rejected_labels", serializeStrings(updatedRejected))
                    }
                    db.update("memes", cv, "id = ?", arrayOf(id.toString()))
                    updateFtsRow(
                        db = db,
                        id = id,
                        name = currentMeme.name,
                        ocr = currentMeme.ocr,
                        caption = currentMeme.caption,
                        transcript = currentMeme.transcript,
                        tags = updatedTags,
                        extraTerms = updatedTerms,
                        cloudCaption = currentMeme.cloudCaption,
                        cloudTerms = currentMeme.cloudTerms,
                        vlmOcr = currentMeme.vlmOcr,
                    )
                }

                var spreadCount = 0
                if (spread) {
                    val sources = ArrayList<TagPropagation.VisualRecord>()
                    for (id in ids) {
                        val vr = vectors(id) ?: continue
                        if (vr.image.isNotEmpty() && ModelRegistry.isCompatiblePrimaryModel(vr.model)) {
                            sources.add(TagPropagation.VisualRecord(vr.image, ModelRegistry.PRIMARY_MODEL_FINGERPRINT, vr.visual, vr.visualModel))
                        }
                    }

                    if (sources.isNotEmpty()) {
                        val idSet = ids.toSet()
                        val hits = ArrayList<TagPropagation.PropagationHit>()
                        val cursor = db.rawQuery(
                            """
                            SELECT m.id, m.tags, v.image, v.visual, v.visual_model, v.model, m.rejected_labels
                            FROM memes m
                            JOIN vectors v ON m.id = v.id
                            WHERE m.pending = 0 AND v.model IN (?, ?)
                            """.trimIndent(),
                            arrayOf(ModelRegistry.PRIMARY_MODEL_FINGERPRINT, ModelRegistry.LEGACY_S2_MODEL_FINGERPRINT)
                        )
                        cursor.use { c ->
                            val idCol = c.getColumnIndexOrThrow("id")
                            val tagsCol = c.getColumnIndexOrThrow("tags")
                            val imgCol = c.getColumnIndexOrThrow("image")
                            val visCol = c.getColumnIndexOrThrow("visual")
                            val visModCol = c.getColumnIndexOrThrow("visual_model")
                            val rejCol = c.getColumnIndex("rejected_labels")

                            while (c.moveToNext()) {
                                val candidateId = c.getLong(idCol)
                                if (idSet.contains(candidateId)) continue

                                val rejList = if (rejCol >= 0 && !c.isNull(rejCol)) deserializeStrings(c.getString(rejCol)) else emptyList()
                                if (rejList.any { TagMerge.normalizeTagLabel(it) == normLabel }) continue

                                val tags = deserializeTags(c.getString(tagsCol))
                                val hasDurable = tags.any {
                                    TagMerge.normalizeTagLabel(it.label) == normLabel && TagMerge.isDurableTag(it)
                                }
                                val imgBlob = c.getBlob(imgCol) ?: continue
                                val visBlob = if (!c.isNull(visCol)) c.getBlob(visCol) else null
                                val visModel = if (!c.isNull(visModCol)) c.getString(visModCol) ?: "" else ""

                                val candRecord = TagPropagation.VisualRecord(
                                    imageEmbedding = FloatBlob.fromBytes(imgBlob),
                                    imageModel = ModelRegistry.PRIMARY_MODEL_FINGERPRINT,
                                    visualEmbedding = if (visBlob != null) FloatBlob.fromBytes(visBlob) else null,
                                    visualModel = visModel,
                                )

                                val hit = TagPropagation.scorePropagationCandidate(
                                    sources = sources,
                                    candidate = TagPropagation.Candidate(candidateId, hasDurable, candRecord),
                                )
                                if (hit != null) hits.add(hit)
                            }
                        }

                        val winners = TagPropagation.rankPropagationHits(hits)
                        for (winner in winners) {
                            val m = meme(winner.id) ?: continue
                            if (m.rejectedLabels.any { TagMerge.normalizeTagLabel(it) == normLabel }) continue

                            val propTag = TagPropagation.propagatedTag(normLabel, winner.score)
                            val (updatedTags, updatedTerms) = TagMerge.upsertDurableTag(m.tags, m.extraTerms, propTag)
                            val cv = ContentValues().apply {
                                put("tags", serializeTags(updatedTags))
                                put("extra_terms", updatedTerms)
                            }
                            db.update("memes", cv, "id = ?", arrayOf(winner.id.toString()))
                            updateFtsRow(
                                db = db,
                                id = winner.id,
                                name = m.name,
                                ocr = m.ocr,
                                caption = m.caption,
                                transcript = m.transcript,
                                tags = updatedTags,
                                extraTerms = updatedTerms,
                                cloudCaption = m.cloudCaption,
                                cloudTerms = m.cloudTerms,
                                vlmOcr = m.vlmOcr,
                            )
                        }
                    }
                }

                db.setTransactionSuccessful()
                directlyTagged + spreadCount
            } finally {
                db.endTransaction()
            }
            bumpRevision()
            bumpLabels()
            affected
        }
    }

    override suspend fun removeTag(id: Long, label: String) = withContext(Dispatchers.IO) {
        val normLabel = TagMerge.normalizeTagLabel(label)
        writeMutex.withLock {
            var removedExemplar = false
            val db = getWritableDb()
            db.beginTransaction()
            try {
                val m = meme(id) ?: return@withLock
                val filtered = m.tags.filter { TagMerge.normalizeTagLabel(it.label) != normLabel }
                val updatedRejected = m.rejectedLabels.filter { TagMerge.normalizeTagLabel(it) != normLabel }
                val cleanedExtraTerms = TagMerge.withoutRejectedTerms(m.extraTerms, listOf(normLabel))
                val cv = ContentValues().apply {
                    put("tags", serializeTags(filtered))
                    put("extra_terms", cleanedExtraTerms)
                    put("rejected_labels", serializeStrings(updatedRejected))
                }
                db.update("memes", cv, "id = ?", arrayOf(id.toString()))
                if (m.uri.isNotBlank()) {
                    removedExemplar = db.delete(
                        "exemplars",
                        "source_uri = ? AND label = ?",
                        arrayOf(m.uri, normLabel),
                    ) > 0
                }
                updateFtsRow(
                    db = db,
                    id = id,
                    name = m.name,
                    ocr = m.ocr,
                    caption = m.caption,
                    transcript = m.transcript,
                    tags = filtered,
                    extraTerms = cleanedExtraTerms,
                    cloudCaption = m.cloudCaption,
                    cloudTerms = m.cloudTerms,
                    vlmOcr = m.vlmOcr,
                )
                db.setTransactionSuccessful()
            } finally {
                db.endTransaction()
            }
            bumpRevision()
            bumpLabels()
            if (removedExemplar) bumpTeachings()
        }
    }

    override suspend fun teach(
        id: Long,
        label: String,
        category: String,
        positive: Boolean,
        associations: List<String>,
        confirmedCloudTag: Tag?,
    ) = withContext(Dispatchers.IO) {
        val normLabel = TagMerge.normalizeTagLabel(label)
        if (normLabel.isEmpty()) return@withContext

        writeMutex.withLock {
            val db = getWritableDb()
            db.beginTransaction()
            try {
                val currentMeme = meme(id) ?: return@withLock
                val currentVectors = vectors(id)
                val now = System.currentTimeMillis()
                val reviewedCloudTag = confirmedCloudTag?.let { observed ->
                    require(positive && TagMerge.normalizeTagLabel(observed.label) == normLabel &&
                        observed.category == category && observed.confirmation == "unreviewed" &&
                        (observed.source == "cloud" || observed.source == "cloud_hint") &&
                        currentMeme.tags.contains(observed)) {
                        "The cloud suggestion changed before confirmation"
                    }
                    observed.copy(label = normLabel, confirmation = "confirmed")
                }

                if (currentMeme.uri.isNotBlank()) {
                    db.delete("exemplars", "source_uri = ? AND label = ?", arrayOf(currentMeme.uri, normLabel))
                }

                if (positive) {
                    if (currentVectors != null && currentVectors.image.isNotEmpty() && ModelRegistry.isCompatiblePrimaryModel(currentVectors.model)) {
                        val cv = ContentValues().apply {
                            put("label", normLabel)
                            put("category", category)
                            put("vector", FloatBlob.toBytes(currentVectors.image))
                            put("associations", JSONArray(associations).toString())
                            put("source_uri", currentMeme.uri)
                            put("is_positive", 1)
                            put("origin", if (reviewedCloudTag != null) "cloud-confirmed" else "self")
                            put("pack", reviewedCloudTag?.provenance.orEmpty())
                            put("model", ModelRegistry.PRIMARY_MODEL_FINGERPRINT)
                            put("created_at", now)
                        }
                        db.insert("exemplars", null, cv)
                    }

                    val updatedRejected = currentMeme.rejectedLabels.filter { TagMerge.normalizeTagLabel(it) != normLabel }

                    val teachTag = reviewedCloudTag ?: Tag(
                        label = normLabel,
                        category = category,
                        score = 1.0f,
                        source = "exemplar",
                        scoreDomain = "user",
                        confirmation = "confirmed",
                        provenance = "user",
                    )
                    val (updatedTags, updatedTerms) = TagMerge.upsertDurableTag(currentMeme.tags, currentMeme.extraTerms, teachTag)
                    val memeCv = ContentValues().apply {
                        put("tags", serializeTags(updatedTags))
                        put("extra_terms", updatedTerms)
                        put("rejected_labels", serializeStrings(updatedRejected))
                    }
                    db.update("memes", memeCv, "id = ?", arrayOf(id.toString()))
                    updateFtsRow(
                        db = db,
                        id = id,
                        name = currentMeme.name,
                        ocr = currentMeme.ocr,
                        caption = currentMeme.caption,
                        transcript = currentMeme.transcript,
                        tags = updatedTags,
                        extraTerms = updatedTerms,
                        cloudCaption = currentMeme.cloudCaption,
                        cloudTerms = currentMeme.cloudTerms,
                        vlmOcr = currentMeme.vlmOcr,
                    )
                } else {
                    // Negative correction: persist rejected_labels independently of vector availability
                    if (currentVectors != null && currentVectors.image.isNotEmpty() && ModelRegistry.isCompatiblePrimaryModel(currentVectors.model)) {
                        val cv = ContentValues().apply {
                            put("label", normLabel)
                            put("category", category)
                            put("vector", FloatBlob.toBytes(currentVectors.image))
                            put("associations", JSONArray(associations).toString())
                            put("source_uri", currentMeme.uri)
                            put("is_positive", 0)
                            put("origin", "self")
                            put("pack", "")
                            put("model", ModelRegistry.PRIMARY_MODEL_FINGERPRINT)
                            put("created_at", now)
                        }
                        db.insert("exemplars", null, cv)
                    }

                    val updatedRejected = (currentMeme.rejectedLabels + normLabel).distinct()
                    val filteredTags = currentMeme.tags.filter { TagMerge.normalizeTagLabel(it.label) != normLabel }

                    // Strip the rejected label's words from every searchable field.
                    val cleanedExtraTerms = TagMerge.withoutRejectedTerms(currentMeme.extraTerms, listOf(normLabel))
                    val cleanedCloudTerms = TagMerge.withoutRejectedTerms(currentMeme.cloudTerms, listOf(normLabel))
                    val updatedCloudCaption = TagMerge.captionWithoutRejected(currentMeme.cloudCaption, normLabel)
                    val updatedCaption = TagMerge.captionWithoutRejected(currentMeme.caption, normLabel)

                    val memeCv = ContentValues().apply {
                        put("tags", serializeTags(filteredTags))
                        put("caption", updatedCaption)
                        put("extra_terms", cleanedExtraTerms)
                        put("rejected_labels", serializeStrings(updatedRejected))
                        put("cloud_caption", updatedCloudCaption)
                        put("cloud_terms", cleanedCloudTerms)
                    }
                    db.update("memes", memeCv, "id = ?", arrayOf(id.toString()))
                    updateFtsRow(
                        db = db,
                        id = id,
                        name = currentMeme.name,
                        ocr = currentMeme.ocr,
                        caption = updatedCaption,
                        transcript = currentMeme.transcript,
                        tags = filteredTags,
                        extraTerms = cleanedExtraTerms,
                        cloudCaption = updatedCloudCaption,
                        cloudTerms = cleanedCloudTerms,
                        vlmOcr = currentMeme.vlmOcr,
                    )
                    if (updatedCaption != currentMeme.caption) {
                        db.update("vectors", ContentValues().apply { putNull("caption") }, "id = ?", arrayOf(id.toString()))
                    }
                }

                db.setTransactionSuccessful()
            } finally {
                db.endTransaction()
            }
            bumpRevision()
            bumpLabels()
            bumpTeachings()
        }
    }

    override suspend fun exemplars(): List<Exemplar> = withContext(Dispatchers.IO) {
        val db = getReadableDb()
        val list = ArrayList<Exemplar>()
        val cursor = db.rawQuery("SELECT id, label, category, vector, is_positive, associations, source_uri, model, origin, pack FROM exemplars ORDER BY created_at DESC", null)
        cursor.use { c ->
            while (c.moveToNext()) {
                val vecBytes = c.getBlob(3) ?: continue
                val rawAssoc = c.getString(5) ?: "[]"
                val assocList = ArrayList<String>()
                try {
                    val arr = JSONArray(rawAssoc)
                    for (i in 0 until arr.length()) assocList.add(arr.getString(i))
                } catch (_: Exception) {}

                list.add(
                    Exemplar(
                        id = c.getLong(0),
                        label = c.getString(1),
                        category = c.getString(2),
                        vector = FloatBlob.fromBytes(vecBytes),
                        positive = c.getInt(4) != 0,
                        associations = assocList,
                        sourceUri = c.getString(6) ?: "",
                        model = c.getString(7) ?: "",
                        origin = c.getString(8) ?: "self",
                        pack = c.getString(9) ?: "",
                    )
                )
            }
        }
        list
    }

    override suspend fun importExemplars(items: List<Exemplar>, pack: String, asSelf: Boolean): Int = withContext(Dispatchers.IO) {
        if (items.isEmpty()) return@withContext 0
        writeMutex.withLock { writeExemplarsLocked(items, pack, asSelf, replace = false).second }
    }

    override suspend fun replaceExemplars(items: List<Exemplar>, pack: String): Pair<Int, Int> = withContext(Dispatchers.IO) {
        writeMutex.withLock { writeExemplarsLocked(items, pack, asSelf = false, replace = true) }
    }

    /** One transaction: removed first when [replace], then inserted. Returns (removed, added). */
    private suspend fun writeExemplarsLocked(items: List<Exemplar>, pack: String, asSelf: Boolean, replace: Boolean): Pair<Int, Int> {
        val existing = if (replace) emptyList() else exemplars()
        val db = getWritableDb()
        db.beginTransaction()
        val written = try {
            val removed = if (replace) db.delete("exemplars", null, null) else 0
            // Deduplication set built from existing exemplars
            val seen = HashSet<String>()
            for (e in existing) {
                val norm = TagMerge.normalizeTagLabel(e.label)
                val fp = FloatBlob.fingerprint(e.vector)
                seen.add("${norm}:${e.positive}:${e.model}:${fp}")
            }

            var count = 0
            val now = System.currentTimeMillis()
            for (item in items) {
                val normLabel = TagMerge.normalizeTagLabel(item.label)
                val fp = FloatBlob.fingerprint(item.vector)
                val sig = "${normLabel}:${item.positive}:${item.model}:${fp}"
                if (seen.contains(sig)) {
                    continue
                }
                seen.add(sig)

                val origin = if (asSelf) "self" else if (item.origin.isNotBlank()) item.origin else if (pack.isNotBlank()) "pack" else "self"
                val packName = if (asSelf) "" else if (item.pack.isNotBlank()) item.pack else pack

                val cv = ContentValues().apply {
                    put("label", normLabel)
                    put("category", item.category)
                    put("vector", FloatBlob.toBytes(item.vector))
                    put("associations", JSONArray(item.associations).toString())
                    put("source_uri", item.sourceUri)
                    put("is_positive", if (item.positive) 1 else 0)
                    put("origin", origin)
                    put("pack", packName)
                    put("model", item.model)
                    put("created_at", now)
                }
                db.insert("exemplars", null, cv)
                count++
            }
            db.setTransactionSuccessful()
            removed to count
        } finally {
            db.endTransaction()
        }
        bumpRevision()
        bumpLabels()
        bumpTeachings()
        return written
    }

    override suspend fun forgetLabel(label: String) = withContext(Dispatchers.IO) {
        val norm = TagMerge.normalizeTagLabel(label)
        writeMutex.withLock {
            val db = getWritableDb()
            db.beginTransaction()
            try {
                db.delete("exemplars", "label = ?", arrayOf(norm))
                db.setTransactionSuccessful()
            } finally {
                db.endTransaction()
            }
            bumpRevision()
            bumpLabels()
            bumpTeachings()
        }
    }

    override suspend fun forgetPack(pack: String) = withContext(Dispatchers.IO) {
        writeMutex.withLock {
            val db = getWritableDb()
            db.beginTransaction()
            try {
                db.delete("exemplars", "pack = ? AND origin = 'pack'", arrayOf(pack))
                db.setTransactionSuccessful()
            } finally {
                db.endTransaction()
            }
            bumpRevision()
            bumpLabels()
            bumpTeachings()
        }
    }

    override suspend fun updateTags(id: Long, tags: List<Tag>, extraTerms: String) = withContext(Dispatchers.IO) {
        writeMutex.withLock {
            val db = getWritableDb()
            db.beginTransaction()
            try {
                val m = meme(id) ?: return@withLock
                val rejected = m.rejectedLabels.map { TagMerge.normalizeTagLabel(it) }.toSet()
                // Human tags come from the current row only: a caller's copy may predate a "not this".
                // Callers supply the machine tags, which per-meme rejections veto. The one change a caller
                // may make to a human tag is to file it as the TV show or movie it names (LocalKnowledge.retag),
                // and only when the person hasn't chosen TV show or movie for it already.
                val titled = tags.filter { TagMerge.isHumanTag(it) && Titles.isTitleCategory(it.category) }
                    .associate { TagMerge.normalizeTagLabel(it.label) to it.category }
                val human = m.tags.filter(TagMerge::isHumanTag).map { h ->
                    val category = titled[TagMerge.normalizeTagLabel(h.label)]
                    if (category == null || Titles.isTitleCategory(h.category)) h else h.copy(category = category)
                }
                val merged = TagMerge.mergeDurableTags(
                    human + tags.filter { !TagMerge.isHumanTag(it) && !rejected.contains(TagMerge.normalizeTagLabel(it.label)) }
                )
                val filteredTerms = TagMerge.withoutRejectedTerms(extraTerms, rejected)

                val cv = ContentValues().apply {
                    put("tags", serializeTags(merged))
                    put("extra_terms", filteredTerms)
                }
                db.update("memes", cv, "id = ?", arrayOf(id.toString()))
                updateFtsRow(
                    db = db,
                    id = id,
                    name = m.name,
                    ocr = m.ocr,
                    caption = m.caption,
                    transcript = m.transcript,
                    tags = merged,
                    extraTerms = filteredTerms,
                    cloudCaption = m.cloudCaption,
                    cloudTerms = m.cloudTerms,
                    vlmOcr = m.vlmOcr,
                )
                db.setTransactionSuccessful()
            } finally {
                db.endTransaction()
            }
            bumpRevision()
        }
    }

    override suspend fun importMachineTags(machineTags: Map<Long, List<Tag>>) = withContext(Dispatchers.IO) {
        if (machineTags.isEmpty()) return@withContext
        writeMutex.withLock {
            val db = getWritableDb()
            db.beginTransaction()
            try {
                for ((id, incoming) in machineTags) {
                    val m = db.rawQuery("SELECT * FROM memes WHERE id = ?", arrayOf(id.toString())).use { c ->
                        if (c.moveToNext()) cursorToMeme(c) else null
                    } ?: continue
                    val rejected = m.rejectedLabels.map { TagMerge.normalizeTagLabel(it) }.toSet()
                    val human = m.tags.filter(TagMerge::isHumanTag)
                    val surviving = m.tags.filter {
                        !TagMerge.isHumanTag(it) && TagMerge.survivesReclassification(it) &&
                            !rejected.contains(TagMerge.normalizeTagLabel(it.label))
                    }
                    val merged = TagMerge.mergeDurableTags(
                        human + surviving + incoming.filter { !TagMerge.isHumanTag(it) && !rejected.contains(TagMerge.normalizeTagLabel(it.label)) },
                    )
                    var terms = m.extraTerms
                    for (t in merged) {
                        val norm = TagMerge.normalizeTagLabel(t.label)
                        terms = TagMerge.termsWithLabel(terms, norm)
                        for (alias in OpenVocabConcepts.parentAliasesFor(norm)) {
                            terms = TagMerge.termsWithLabel(terms, alias)
                        }
                    }
                    val filteredTerms = TagMerge.withoutRejectedTerms(terms, rejected)
                    val cv = ContentValues().apply {
                        put("tags", serializeTags(merged))
                        put("extra_terms", filteredTerms)
                    }
                    db.update("memes", cv, "id = ?", arrayOf(id.toString()))
                    updateFtsRow(
                        db = db,
                        id = id,
                        name = m.name,
                        ocr = m.ocr,
                        caption = m.caption,
                        transcript = m.transcript,
                        tags = merged,
                        extraTerms = filteredTerms,
                        cloudCaption = m.cloudCaption,
                        cloudTerms = m.cloudTerms,
                        vlmOcr = m.vlmOcr,
                    )
                }
                db.setTransactionSuccessful()
            } finally {
                db.endTransaction()
            }
            bumpRevision()
        }
    }

    override suspend fun applyImportedAnalysis(id: Long, analysis: ImportedAnalysis) = withContext(Dispatchers.IO) {
        writeMutex.withLock {
            val db = getWritableDb()
            db.beginTransaction()
            try {
                val m = meme(id) ?: return@withLock
                val rejected = m.rejectedLabels.map { TagMerge.normalizeTagLabel(it) }.toSet()
                val importedHuman = analysis.humanTags.filter { !rejected.contains(TagMerge.normalizeTagLabel(it.label)) }
                val importedTwoDom = analysis.twoDomainTags.filter { !rejected.contains(TagMerge.normalizeTagLabel(it.label)) }
                val tags = TagMerge.mergeDurableTags(m.tags + importedHuman + importedTwoDom)
                var terms = m.extraTerms
                for (t in importedHuman + importedTwoDom) terms = TagMerge.termsWithLabel(terms, t.label)
                if (analysis.twoDomainTerms.isNotBlank()) {
                    terms = listOf(terms, analysis.twoDomainTerms).filter { it.isNotBlank() }.joinToString(" ")
                }
                val ocr = m.ocr.ifBlank { analysis.ocr }
                val caption = m.caption.ifBlank { analysis.twoDomainCaption }
                val transcript = m.transcript.ifBlank { analysis.transcript }
                // Indexed rows keep their own analysis; a pending row reuses the export's vector once.
                val vector = analysis.image?.takeIf { m.pending && vectors(id) == null }
                val cv = ContentValues().apply {
                    put("tags", serializeTags(tags))
                    put("extra_terms", terms)
                    put("ocr_text", ocr)
                    put("caption", caption)
                    if (caption.isNotBlank()) put("vision_state", "done")
                    put("transcript", transcript)
                    if (transcript.isNotBlank() && m.kind == "video") put("audio_state", "done")
                    if (vector != null) put("analysis_imported", 1)
                }
                db.update("memes", cv, "id = ?", arrayOf(id.toString()))
                if (vector != null) {
                    val vecCv = ContentValues().apply {
                        put("id", id)
                        put("image", FloatBlob.toBytes(vector))
                        put("model", ModelRegistry.PRIMARY_MODEL_FINGERPRINT)
                    }
                    db.insertWithOnConflict("vectors", null, vecCv, SQLiteDatabase.CONFLICT_IGNORE)
                }
                updateFtsRow(db, id, m.name, ocr, caption, transcript, tags, terms, m.cloudCaption, m.cloudTerms, m.vlmOcr)
                db.setTransactionSuccessful()
            } finally {
                db.endTransaction()
            }
            bumpRevision()
            bumpLabels()
        }
    }

    override suspend fun relinkTeachings(): Int = withContext(Dispatchers.IO) {
        val teachings = comparableTeachings()
        if (teachings.isEmpty()) return@withContext 0
        val matches = LinkedHashMap<Long, Map<String, Exemplar>>()
        getReadableDb().rawQuery("SELECT id, image FROM vectors WHERE model = ?", arrayOf(ModelRegistry.PRIMARY_MODEL_FINGERPRINT)).use { c ->
            while (c.moveToNext()) {
                val showing = teachingsShowing(FloatBlob.fromBytes(c.getBlob(1)), teachings)
                if (showing.isNotEmpty()) matches[c.getLong(0)] = showing
            }
        }
        var changed = 0
        writeMutex.withLock {
            val db = getWritableDb()
            db.beginTransaction()
            try {
                for ((id, showing) in matches) {
                    val m = meme(id) ?: continue
                    val attached = attachTeachings(Labeled(m.tags, m.extraTerms, m.rejectedLabels, m.cloudCaption, m.cloudTerms), showing) ?: continue
                    val cv = ContentValues().apply {
                        put("tags", serializeTags(attached.tags))
                        put("extra_terms", attached.terms)
                        put("rejected_labels", serializeStrings(attached.rejected))
                        put("cloud_caption", attached.cloudCaption)
                        put("cloud_terms", attached.cloudTerms)
                    }
                    db.update("memes", cv, "id = ?", arrayOf(id.toString()))
                    updateFtsRow(db, id, m.name, m.ocr, m.caption, m.transcript, attached.tags, attached.terms, attached.cloudCaption, attached.cloudTerms, m.vlmOcr)
                }
                db.setTransactionSuccessful()
            } finally {
                db.endTransaction()
            }
            if (changed > 0) {
                bumpRevision()
                bumpLabels()
            }
        }
        changed
    }

    override suspend fun delete(ids: List<Long>) = withContext(Dispatchers.IO) {
        if (ids.isEmpty()) return@withContext
        writeMutex.withLock {
            val db = getWritableDb()
            db.beginTransaction()
            try {
                val idList = ids.joinToString(",")
                // ast-grep-ignore: kt-no-raw-sql-interpolation -- comma-joined Long IDs only
                db.execSQL("DELETE FROM copy_queries WHERE meme_id IN ($idList)")
                // ast-grep-ignore: kt-no-raw-sql-interpolation -- comma-joined Long IDs only
                db.execSQL("DELETE FROM vectors WHERE id IN ($idList)")
                // ast-grep-ignore: kt-no-raw-sql-interpolation -- comma-joined Long IDs only
                db.execSQL("DELETE FROM meme_search_fts WHERE rowid IN ($idList)")
                // ast-grep-ignore: kt-no-raw-sql-interpolation -- comma-joined Long IDs only
                db.execSQL("DELETE FROM memes WHERE id IN ($idList)")
                db.setTransactionSuccessful()
            } finally {
                db.endTransaction()
            }
            evictResidentIds(ids)
            copyQueryCache.clear()
            bumpRevision()
            bumpLabels()
        }
    }

    override suspend fun clearIndex() = withContext(Dispatchers.IO) {
        writeMutex.withLock {
            val db = getWritableDb()
            db.beginTransaction()
            try {
                db.execSQL("DELETE FROM copy_queries")
                db.execSQL("DELETE FROM vectors")
                db.execSQL("DELETE FROM meme_search_fts")
                db.execSQL("DELETE FROM content_hashes")
                db.execSQL("DELETE FROM memes")
                // The folder backups now hold more than the library does: an automatic backup must not replace them
                // with this emptied state until each folder is restored or backed up by hand.
                val held = LinkedHashSet<String>()
                db.rawQuery("SELECT value FROM settings WHERE key = ?", arrayOf(BACKUP_HOLD_SETTING)).use { c ->
                    if (c.moveToNext()) c.getString(0).orEmpty().lineSequence().filterTo(held) { it.isNotBlank() }
                }
                db.rawQuery("SELECT uri FROM folders", null).use { c -> while (c.moveToNext()) held += c.getString(0) }
                if (held.isNotEmpty()) {
                    val cv = ContentValues().apply {
                        put("key", BACKUP_HOLD_SETTING)
                        put("value", held.joinToString("\n"))
                    }
                    db.insertWithOnConflict("settings", null, cv, SQLiteDatabase.CONFLICT_REPLACE)
                }
                db.setTransactionSuccessful()
            } finally {
                db.endTransaction()
            }
            clearResidentIndex()
            bumpRevision()
            bumpLabels()
        }
    }

    override suspend fun setting(key: String): String? = withContext(Dispatchers.IO) {
        val db = getReadableDb()
        val cursor = db.rawQuery("SELECT value FROM settings WHERE key = ?", arrayOf(key))
        cursor.use { c ->
            if (c.moveToNext()) c.getString(0) else null
        }
    }

    override suspend fun setSetting(key: String, value: String) = withContext(Dispatchers.IO) {
        writeMutex.withLock {
            val db = getWritableDb()
            db.beginTransaction()
            try {
                val cv = ContentValues().apply {
                    put("key", key)
                    put("value", value)
                }
                db.insertWithOnConflict("settings", null, cv, SQLiteDatabase.CONFLICT_REPLACE)
                db.setTransactionSuccessful()
            } finally {
                db.endTransaction()
            }
            bumpRevision()
        }
    }

    override suspend fun addError(name: String, stage: String, reason: String) = withContext(Dispatchers.IO) {
        writeMutex.withLock {
            val db = getWritableDb()
            writeErrorLocked(db, name, stage, reason)
            bumpRevision()
        }
    }

    override suspend fun errors(): List<String> = withContext(Dispatchers.IO) {
        val db = getReadableDb()
        val list = ArrayList<String>()
        val cursor = db.rawQuery("SELECT stage, name, reason FROM index_errors ORDER BY created_at DESC LIMIT 300", null)
        cursor.use { c ->
            while (c.moveToNext()) {
                val stage = c.getString(0)
                val name = c.getString(1)
                val reason = c.getString(2)
                list.add("[$stage] $name - $reason")
            }
        }
        list
    }

    override suspend fun errorCounts(): Map<String, Int> = withContext(Dispatchers.IO) {
        val counts = LinkedHashMap<String, Int>()
        getReadableDb().rawQuery("SELECT stage, COUNT(*) FROM index_errors GROUP BY stage ORDER BY COUNT(*) DESC", null).use { c ->
            while (c.moveToNext()) counts[c.getString(0) ?: ""] = c.getInt(1)
        }
        counts
    }

    override suspend fun clearErrors() = withContext(Dispatchers.IO) {
        writeMutex.withLock {
            val db = getWritableDb()
            db.beginTransaction()
            try {
                db.delete("index_errors", null, null)
                db.setTransactionSuccessful()
            } finally {
                db.endTransaction()
            }
            bumpRevision()
        }
    }

    override suspend fun count(): Int = withContext(Dispatchers.IO) {
        val db = getReadableDb()
        val cursor = db.rawQuery("SELECT COUNT(*) FROM memes WHERE pending = 0", null)
        cursor.use { c ->
            if (c.moveToNext()) c.getInt(0) else 0
        }
    }

    override suspend fun countAll(): Int = withContext(Dispatchers.IO) {
        getReadableDb().rawQuery("SELECT COUNT(*) FROM memes", null).use { c ->
            if (c.moveToNext()) c.getInt(0) else 0
        }
    }

    override suspend fun tagLabels(): List<String> = withContext(Dispatchers.IO) {
        cachedResidentIndex?.let { return@withContext it.tagLabels }
        val db = getReadableDb()
        val set = LinkedHashSet<String>()
        val cursor = db.rawQuery("SELECT tags FROM memes WHERE tags != '[]'", null)
        cursor.use { c ->
            while (c.moveToNext()) {
                val tags = deserializeTags(c.getString(0))
                for (t in tags) {
                    if (t.label.isNotBlank()) set.add(t.label)
                }
            }
        }
        set.sorted()
    }

    override suspend fun tagCounts(): Map<String, Int> = withContext(Dispatchers.IO) {
        val counts = HashMap<String, Int>()
        getReadableDb().rawQuery("SELECT tags FROM memes WHERE tags != '[]'", null).use { c ->
            while (c.moveToNext()) {
                deserializeTags(c.getString(0))
                    .mapNotNullTo(HashSet()) { tag -> TagMerge.normalizeTagLabel(tag.label).takeIf { it.isNotBlank() } }
                    .forEach { label -> counts[label] = (counts[label] ?: 0) + 1 }
            }
        }
        counts
    }

    override suspend fun tagKeySets(): List<Set<String>> = withContext(Dispatchers.IO) {
        val sets = ArrayList<Set<String>>()
        getReadableDb().rawQuery("SELECT tags FROM memes WHERE tags != '[]'", null).use { c ->
            while (c.moveToNext()) {
                val keys = deserializeTags(c.getString(0))
                    .mapNotNullTo(HashSet()) { tag -> TagMerge.normalizeTagLabel(tag.label).takeIf { it.isNotBlank() } }
                if (keys.isNotEmpty()) sets += keys
            }
        }
        sets
    }

    override suspend fun restore(meme: Meme, vectors: VectorRecord?): Boolean = withContext(Dispatchers.IO) {
        writeMutex.withLock {
            val db = getWritableDb()
            db.beginTransaction()
            val restored = try {
                val existing = memeByUri(meme.uri)
                val now = System.currentTimeMillis()
                val isCompatible = vectors != null && vectors.image.isNotEmpty() && vectors.model == ModelRegistry.PRIMARY_MODEL_FINGERPRINT

                if (existing == null) {
                    val rejected = meme.rejectedLabels.map { TagMerge.normalizeTagLabel(it) }.toSet()
                    val validTags = meme.tags.filter { !rejected.contains(TagMerge.normalizeTagLabel(it.label)) }

                    val cv = ContentValues().apply {
                        put("uri", meme.uri)
                        put("name", meme.name)
                        put("kind", meme.kind)
                        put("ocr_text", meme.ocr)
                        put("vlm_ocr", meme.vlmOcr)
                        put("caption", meme.caption)
                        put("tags", serializeTags(validTags))
                        put("extra_terms", meme.extraTerms)
                        put("thumb_uri", meme.thumbUri)
                        put("indexed_at", now)
                        put("modified_at", if (meme.modifiedAt > 0) meme.modifiedAt else now)
                        put("pending", if (isCompatible) 0 else 1)
                        put("vision_state", if (isCompatible) meme.visionState else "pending")
                        put("audio_state", meme.audioState)
                        put("content_hash", meme.contentHash)
                        put("cloud_caption", meme.cloudCaption)
                        put("cloud_terms", meme.cloudTerms)
                        put("legacy_imported", if (meme.legacyImported) 1 else 0)
                        put("rejected_labels", serializeStrings(meme.rejectedLabels))
                        put("copy_count", meme.copyCount)
                        put("last_copied_at", meme.lastCopiedAt)
                        if (meme.ocrRegions != null) {
                            put("ocr_regions_json", OcrRegionCodec.serialize(meme.ocrRegions))
                        }
                        if (meme.cloudObservation != null) {
                            put("cloud_observation", serializeCloudResult(meme.cloudObservation))
                        }
                    }
                    val insertedId = db.insertWithOnConflict("memes", null, cv, SQLiteDatabase.CONFLICT_REPLACE)
                    if (insertedId > 0 && isCompatible && vectors != null) {
                        val vecCv = ContentValues().apply {
                            put("id", insertedId)
                            put("image", FloatBlob.toBytes(vectors.image))
                            if (meme.caption.isNotBlank() && vectors.caption != null) {
                                put("caption", FloatBlob.toBytes(vectors.caption))
                            }
                            if (vectors.visual != null) {
                                put("visual", FloatBlob.toBytes(vectors.visual))
                                put("visual_model", vectors.visualModel)
                            }
                            if (vectors.scenes != null && vectors.scenes.isNotEmpty()) {
                                put("scenes", FloatBlob.toBytes(vectors.scenes))
                            }
                            put("model", vectors.model)
                        }
                        db.insertWithOnConflict("vectors", null, vecCv, SQLiteDatabase.CONFLICT_REPLACE)
                    }
                    updateFtsRow(
                        db = db,
                        id = insertedId,
                        name = meme.name,
                        ocr = meme.ocr,
                        caption = meme.caption,
                        transcript = meme.transcript,
                        tags = validTags,
                        extraTerms = meme.extraTerms,
                        cloudCaption = meme.cloudCaption,
                        cloudTerms = meme.cloudTerms,
                        vlmOcr = meme.vlmOcr,
                    )
                    db.setTransactionSuccessful()
                    true
                } else {
                    val cv = ContentValues()
                    val mergedRejected = (existing.rejectedLabels + meme.rejectedLabels).distinct()
                    val rejectedSet = mergedRejected.map { TagMerge.normalizeTagLabel(it) }.toSet()

                    if (existing.ocr.isBlank() && meme.ocr.isNotBlank()) cv.put("ocr_text", meme.ocr)
                    if (existing.ocrRegions == null && meme.ocrRegions != null) {
                        cv.put("ocr_regions_json", OcrRegionCodec.serialize(meme.ocrRegions))
                    }
                    if (existing.vlmOcr.isBlank() && meme.vlmOcr.isNotBlank()) cv.put("vlm_ocr", meme.vlmOcr)
                    val captionToRestore = existing.caption.isBlank() && meme.caption.isNotBlank()
                    if (captionToRestore) cv.put("caption", meme.caption)
                    if (existing.transcript.isBlank() && meme.transcript.isNotBlank()) cv.put("transcript", meme.transcript)
                    if (existing.tags.isEmpty() && meme.tags.isNotEmpty()) {
                        val validTags = meme.tags.filter { !rejectedSet.contains(TagMerge.normalizeTagLabel(it.label)) }
                        cv.put("tags", serializeTags(validTags))
                    }
                    if (existing.extraTerms.isBlank() && meme.extraTerms.isNotBlank()) cv.put("extra_terms", meme.extraTerms)
                    if (existing.thumbUri.isBlank() && meme.thumbUri.isNotBlank()) cv.put("thumb_uri", meme.thumbUri)
                    if (existing.modifiedAt == 0L && meme.modifiedAt > 0L) cv.put("modified_at", meme.modifiedAt)
                    if (meme.copyCount > existing.copyCount) cv.put("copy_count", meme.copyCount)
                    if (meme.lastCopiedAt > existing.lastCopiedAt) cv.put("last_copied_at", meme.lastCopiedAt)
                    if (existing.audioState != "done" && meme.audioState == "done") cv.put("audio_state", "done")
                    if (existing.cloudCaption.isBlank() && meme.cloudCaption.isNotBlank()) cv.put("cloud_caption", meme.cloudCaption)
                    if (existing.cloudTerms.isBlank() && meme.cloudTerms.isNotBlank()) cv.put("cloud_terms", meme.cloudTerms)
                    if (existing.cloudObservation == null && meme.cloudObservation != null) {
                        cv.put("cloud_observation", serializeCloudResult(meme.cloudObservation))
                    }
                    if (mergedRejected.size != existing.rejectedLabels.size) {
                        cv.put("rejected_labels", serializeStrings(mergedRejected))
                    }
                    if (!existing.legacyImported && meme.legacyImported) {
                        cv.put("legacy_imported", 1)
                    }

                    val updatedTags = if (existing.tags.isEmpty() && meme.tags.isNotEmpty()) {
                        meme.tags.filter { !rejectedSet.contains(TagMerge.normalizeTagLabel(it.label)) }
                    } else existing.tags
                    val updatedCaption = if (captionToRestore) meme.caption else existing.caption
                    val updatedOcr = if (existing.ocr.isBlank() && meme.ocr.isNotBlank()) meme.ocr else existing.ocr
                    val updatedVlmOcr = if (existing.vlmOcr.isBlank() && meme.vlmOcr.isNotBlank()) meme.vlmOcr else existing.vlmOcr
                    val updatedTranscript = if (existing.transcript.isBlank() && meme.transcript.isNotBlank()) meme.transcript else existing.transcript
                    val updatedExtra = if (existing.extraTerms.isBlank() && meme.extraTerms.isNotBlank()) meme.extraTerms else existing.extraTerms
                    val updatedCloudCaption = if (existing.cloudCaption.isBlank() && meme.cloudCaption.isNotBlank()) meme.cloudCaption else existing.cloudCaption
                    val updatedCloudTerms = if (existing.cloudTerms.isBlank() && meme.cloudTerms.isNotBlank()) meme.cloudTerms else existing.cloudTerms
                    if (cv.size() > 0) {
                        db.update("memes", cv, "id = ?", arrayOf(existing.id.toString()))
                    }

                    if (vectors != null && vectors.image.isNotEmpty()) {
                        val existingVec = vectors(existing.id)
                        if (existingVec == null) {
                            if (isCompatible) {
                                val vecCv = ContentValues().apply {
                                    put("id", existing.id)
                                    put("image", FloatBlob.toBytes(vectors.image))
                                    if (captionToRestore && vectors.caption != null) {
                                        put("caption", FloatBlob.toBytes(vectors.caption))
                                    }
                                    if (vectors.visual != null) {
                                        put("visual", FloatBlob.toBytes(vectors.visual))
                                        put("visual_model", vectors.visualModel)
                                    }
                                    if (vectors.scenes != null && vectors.scenes.isNotEmpty()) {
                                        put("scenes", FloatBlob.toBytes(vectors.scenes))
                                    }
                                    put("model", vectors.model)
                                }
                                db.insertWithOnConflict("vectors", null, vecCv, SQLiteDatabase.CONFLICT_REPLACE)
                                db.execSQL("UPDATE memes SET pending = 0, index_error = '' WHERE id = ?", arrayOf(existing.id))
                            } else {
                                db.execSQL("UPDATE memes SET pending = 1, index_error = '' WHERE id = ?", arrayOf(existing.id))
                            }
                        } else if (isCompatible && existingVec.caption == null && captionToRestore && vectors.caption != null) {
                            val vecCv = ContentValues().apply {
                                put("caption", FloatBlob.toBytes(vectors.caption))
                            }
                            db.update("vectors", vecCv, "id = ?", arrayOf(existing.id.toString()))
                        }
                    }

                    updateFtsRow(
                        db = db,
                        id = existing.id,
                        name = existing.name,
                        ocr = updatedOcr,
                        caption = updatedCaption,
                        transcript = updatedTranscript,
                        tags = updatedTags,
                        extraTerms = updatedExtra,
                        cloudCaption = updatedCloudCaption,
                        cloudTerms = updatedCloudTerms,
                        vlmOcr = updatedVlmOcr,
                    )
                    db.setTransactionSuccessful()
                    true
                }
            } finally {
                db.endTransaction()
            }
            bumpRevision()
            bumpLabels()
            restored
        }
    }

    override suspend fun markNotAMeme(id: Long): Boolean = withContext(Dispatchers.IO) {
        writeMutex.withLock {
            val existing = meme(id) ?: return@withContext false
            val vecRec = vectors(id)
            val db = getWritableDb()
            val now = System.currentTimeMillis()
            db.beginTransaction()
            try {
                if (vecRec != null && vecRec.image.size == 512) {
                    val rcv = ContentValues().apply {
                        put("source_key", existing.uri)
                        put("vector", FloatBlob.toBytes(vecRec.image))
                        put("created_at", now)
                    }
                    db.insertWithOnConflict("rejected_photo_vectors", null, rcv, SQLiteDatabase.CONFLICT_REPLACE)
                }
                val gcv = ContentValues().apply {
                    put("source_key", existing.uri)
                    put("uri", existing.uri)
                    put("name", existing.name)
                    put("kind", existing.kind)
                    put("modified_at", existing.modifiedAt)
                    put("verdict", 0)
                    put("meme_prob", 0.01f)
                    put("meme_id", 0L)
                    put("updated_at", now)
                }
                db.insertWithOnConflict("camera_roll_gate", null, gcv, SQLiteDatabase.CONFLICT_REPLACE)
                val gcvUri = ContentValues().apply {
                    put("verdict", 0)
                    put("meme_prob", 0.01f)
                    put("meme_id", 0L)
                    put("updated_at", now)
                }
                db.update("camera_roll_gate", gcvUri, "uri = ?", arrayOf(existing.uri))

                db.delete("copy_queries", "meme_id = ?", arrayOf(id.toString()))
                db.delete("meme_search_fts", "rowid = ?", arrayOf(id.toString()))
                db.delete("vectors", "id = ?", arrayOf(id.toString()))
                db.delete("memes", "id = ?", arrayOf(id.toString()))
                if (existing.contentHash.isNotEmpty()) {
                    db.delete("content_hashes", "hash = ?", arrayOf(existing.contentHash))
                }
                db.setTransactionSuccessful()
            } finally {
                db.endTransaction()
            }
            evictResidentIds(listOf(id))
            copyQueryCache.clear()
            bumpRevision()
            bumpLabels()
            true
        }
    }

    override suspend fun cameraRollSeenModifiedAt(): Map<String, Long> = withContext(Dispatchers.IO) {
        val out = HashMap<String, Long>(2048)
        getReadableDb().rawQuery("SELECT source_key, modified_at FROM camera_roll_gate", null).use { c ->
            while (c.moveToNext()) out[c.getString(0)] = c.getLong(1)
        }
        out
    }

    override suspend fun upsertCameraRollGate(item: CameraRollGateItem) = withContext(Dispatchers.IO) {
        writeMutex.withLock {
            val cv = ContentValues().apply {
                put("source_key", item.sourceKey)
                put("uri", item.uri)
                put("name", item.name)
                put("kind", item.kind)
                put("modified_at", item.modifiedAt)
                put("width", item.width)
                put("height", item.height)
                put("duration_ms", item.durationMs)
                put("verdict", item.verdict)
                put("meme_prob", item.memeProbability)
                put("d1_prompt", item.d1Prompt)
                put("ocr_text", item.ocrText)
                put("candidate_hints", item.candidateHints)
                put("image_vec", item.imageVector?.let(FloatBlob::toBytes))
                if (item.sceneVectors.isNotEmpty()) {
                    val flat = FloatArray(item.sceneVectors.size * 512)
                    for ((idx, sv) in item.sceneVectors.withIndex()) {
                        if (sv.size == 512) System.arraycopy(sv, 0, flat, idx * 512, 512)
                    }
                    put("scene_vecs", FloatBlob.toBytes(flat))
                } else {
                    putNull("scene_vecs")
                }
                put("meme_id", item.memeId)
                put("updated_at", System.currentTimeMillis())
            }
            getWritableDb().insertWithOnConflict("camera_roll_gate", null, cv, SQLiteDatabase.CONFLICT_REPLACE)
            Unit
        }
    }

    override suspend fun pendingCameraRollGate(verdict: Int, limit: Int): List<CameraRollGateItem> = withContext(Dispatchers.IO) {
        val out = ArrayList<CameraRollGateItem>(limit)
        getReadableDb().rawQuery(
            """
            SELECT source_key, uri, name, kind, modified_at, width, height, duration_ms,
                   verdict, meme_prob, d1_prompt, ocr_text, candidate_hints, image_vec, scene_vecs, meme_id
            FROM camera_roll_gate
            WHERE verdict = ?
            ORDER BY modified_at DESC
            LIMIT ?
            """.trimIndent(),
            arrayOf(verdict.toString(), limit.toString()),
        ).use { c ->
            while (c.moveToNext()) {
                val imgBlob = if (!c.isNull(13)) c.getBlob(13) else null
                val scnBlob = if (!c.isNull(14)) c.getBlob(14) else null
                val scenes = ArrayList<FloatArray>()
                if (scnBlob != null) {
                    val flat = FloatBlob.fromBytes(scnBlob)
                    val cnt = flat.size / 512
                    for (s in 0 until cnt) scenes += flat.copyOfRange(s * 512, (s + 1) * 512)
                }
                out += CameraRollGateItem(
                    sourceKey = c.getString(0),
                    uri = c.getString(1),
                    name = c.getString(2),
                    kind = c.getString(3),
                    modifiedAt = c.getLong(4),
                    width = c.getInt(5),
                    height = c.getInt(6),
                    durationMs = c.getLong(7),
                    verdict = c.getInt(8),
                    memeProbability = c.getFloat(9),
                    d1Prompt = c.getString(10).orEmpty(),
                    ocrText = c.getString(11).orEmpty(),
                    candidateHints = c.getString(12).orEmpty(),
                    imageVector = imgBlob?.let(FloatBlob::fromBytes),
                    sceneVectors = scenes,
                    memeId = c.getLong(15),
                )
            }
        }
        out
    }

    override suspend fun rejectedPhotoVectors(limit: Int): List<FloatArray> = withContext(Dispatchers.IO) {
        val out = ArrayList<FloatArray>()
        getReadableDb().rawQuery(
            "SELECT vector FROM rejected_photo_vectors ORDER BY created_at DESC LIMIT ?",
            arrayOf(limit.toString()),
        ).use { c ->
            while (c.moveToNext()) {
                val v = FloatBlob.fromBytes(c.getBlob(0) ?: continue)
                if (v.size == 512) out += v
            }
        }
        out
    }
}
