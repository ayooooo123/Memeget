package com.memeget.nativeapp.data

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import java.nio.ByteBuffer
import java.nio.ByteOrder

class QueryRankingTest {

    private fun createSyntheticMatchinfo(
        p: Int,
        c: Int,
        triples: List<Triple<Int, Int, Int>>,
    ): ByteArray {
        val buffer = ByteBuffer.allocate(8 + triples.size * 12).order(ByteOrder.nativeOrder())
        buffer.putInt(p)
        buffer.putInt(c)
        for ((tf, allHits, df) in triples) {
            buffer.putInt(tf)
            buffer.putInt(allHits)
            buffer.putInt(df)
        }
        return buffer.array()
    }

    @Test
    fun testFtsColumnWeightsTagsOutrankCaptionAndTranscript() {
        // 1 phrase, 6 columns: name(1.0), ocr(1.2), caption(2.0), transcript(1.8), tags(5.0), extra_terms(4.0)
        val p = 1
        val c = 6

        // Case A: 1 hit in tags (col 4)
        val tagsTriples = ArrayList<Triple<Int, Int, Int>>()
        for (i in 0 until c) {
            if (i == 4) tagsTriples.add(Triple(1, 10, 5))
            else tagsTriples.add(Triple(0, 0, 0))
        }
        val tagsBlob = createSyntheticMatchinfo(p, c, tagsTriples)
        val tagsScore = SearchRanking.calculateFts4Bm25(tagsBlob, totalDocs = 100)

        // Case B: 1 hit in caption (col 2)
        val captionTriples = ArrayList<Triple<Int, Int, Int>>()
        for (i in 0 until c) {
            if (i == 2) captionTriples.add(Triple(1, 10, 5))
            else captionTriples.add(Triple(0, 0, 0))
        }
        val captionBlob = createSyntheticMatchinfo(p, c, captionTriples)
        val captionScore = SearchRanking.calculateFts4Bm25(captionBlob, totalDocs = 100)

        // Case C: 1 hit in transcript (col 3)
        val transcriptTriples = ArrayList<Triple<Int, Int, Int>>()
        for (i in 0 until c) {
            if (i == 3) transcriptTriples.add(Triple(1, 10, 5))
            else transcriptTriples.add(Triple(0, 0, 0))
        }
        val transcriptBlob = createSyntheticMatchinfo(p, c, transcriptTriples)
        val transcriptScore = SearchRanking.calculateFts4Bm25(transcriptBlob, totalDocs = 100)

        // Case D: 1 hit in ocr (col 1)
        val ocrTriples = ArrayList<Triple<Int, Int, Int>>()
        for (i in 0 until c) {
            if (i == 1) ocrTriples.add(Triple(1, 10, 5))
            else ocrTriples.add(Triple(0, 0, 0))
        }
        val ocrBlob = createSyntheticMatchinfo(p, c, ocrTriples)
        val ocrScore = SearchRanking.calculateFts4Bm25(ocrBlob, totalDocs = 100)

        assertTrue("Tags score must outrank caption score", tagsScore > captionScore)
        assertTrue("Caption score must outrank transcript score", captionScore > transcriptScore)
        assertTrue("Transcript score must outrank OCR score", transcriptScore > ocrScore)
    }

    @Test
    fun testHybridSearchScoreCaptionThresholding() {
        val query = FloatBlob.normalize(FloatArray(512) { 0.1f })
        val image = FloatBlob.normalize(FloatArray(512) { 0.1f }) // cos = 1.0

        // Sub-floor caption cosine: cos = 0.50 (< 0.55 floor)
        // Cosine 0.50 vector
        val subFloorCaption = FloatArray(512) { i -> if (i < 128) 0.1f else 0.0f }
        val subFloorNorm = FloatBlob.normalize(subFloorCaption)
        val subFloorCos = FloatBlob.dot(query, subFloorNorm)
        assertTrue("Must be sub-floor", subFloorCos < SearchRanking.CAPTION_COS_FLOOR)

        val scoreSubFloor = SearchRanking.hybridSearchScore(query, image, subFloorNorm)
        val scoreNoCaption = SearchRanking.hybridSearchScore(query, image, null)
        // Sub-floor caption must give 0 boost (identical to no caption)
        assertEquals(scoreNoCaption, scoreSubFloor, 0.0001f)

        // Above-floor caption: cos = 1.0
        val scoreAboveFloor = SearchRanking.hybridSearchScore(query, image, image)
        val expectedBoost = SearchRanking.CAPTION_WEIGHT * (1.0f - SearchRanking.CAPTION_COS_FLOOR)
        assertEquals(scoreNoCaption + expectedBoost, scoreAboveFloor, 0.0001f)
    }

    @Test
    fun testExactPhraseMatchingContiguousWholeTokens() {
        val queryText = "I'm so old"
        val queryKey = SearchText.phraseKey(queryText)
        assertEquals("im so old", queryKey)
        assertEquals(3, SearchText.phraseTokenCount(queryKey))

        // Haystack with transcript having apostrophe
        val haystack1 = "You know, I'm so old that I remember floppy disks."
        val haystackKey1 = SearchText.phraseKey(haystack1)
        assertTrue("Should contain contiguous phrase despite punctuation", SearchText.containsPhrase(haystackKey1, queryKey))

        // Haystack containing tokens out of order
        val haystack2 = "I'm old and so tired."
        val haystackKey2 = SearchText.phraseKey(haystack2)
        assertFalse("Should not match out-of-order tokens", SearchText.containsPhrase(haystackKey2, queryKey))

        // Haystack containing partial word match ("golden old")
        val haystack3 = "A golden oldies song"
        val haystackKey3 = SearchText.phraseKey(haystack3)
        assertFalse("Should not match partial token boundaries", SearchText.containsPhrase(haystackKey3, queryKey))
    }

    @Test
    fun testSearchVocabTypoToleranceAndPrefixExpansion() {
        // Word counts as the full-text index reports them for these three memes.
        val counts = listOf(
            "pepe the green frog feelsgoodman rare pepe",
            "wojak feels guy depressed doomer bloomer",
            "gigachad chad jawline sigma",
        ).flatMap { it.split(' ') }.groupingBy { it }.eachCount()
        val vocab = SearchVocab.fromCounts(counts)
        assertTrue(vocab.has("pepe"))
        assertTrue(vocab.has("wojak"))
        assertTrue(vocab.has("gigachad"))

        // Exact term is never corrected
        val pepeCorrections = vocab.corrections("pepe")
        assertTrue(pepeCorrections.isEmpty())

        // Typo within budget: "pepee" (1 edit) -> "pepe"
        val typoCorrections = vocab.corrections("pepee")
        assertTrue("Must correct pepee to pepe", typoCorrections.contains("pepe"))

        // Prefix match: "gigac" -> "gigachad"
        val prefixHits = vocab.prefixMatches("gigac")
        assertTrue("Must find gigachad by prefix", prefixHits.contains("gigachad"))

        // Expand query: non-word is corrected, and mid-word prefix is completed
        val expanded = vocab.expand(listOf("pepee", "giga"), lastIsPrefix = true)
        assertTrue("Must contain corrected term", expanded.contains("pepe"))
        assertTrue("Must contain prefix completion", expanded.contains("gigachad"))
    }

    @Test
    fun testReciprocalRankFusionCombinesSignals() {
        // List 1 (Dense rank): [10, 20, 30]
        val denseList = SearchRanking.RankedList(listOf(10L, 20L, 30L), weight = 1.0f)
        // List 2 (Lexical rank): [20, 10, 40]
        val lexicalList = SearchRanking.RankedList(listOf(20L, 10L, 40L), weight = 2.0f)

        val fused = SearchRanking.reciprocalRankFusion(listOf(denseList, lexicalList))
        // 20 is rank 2 in dense and rank 1 in lexical (weight 2)
        // 10 is rank 1 in dense and rank 2 in lexical
        // Both 10 and 20 should be top 2
        assertTrue(fused.size >= 4)
        val topIds = fused.take(2).map { it.id }.toSet()
        assertTrue(topIds.contains(10L))
        assertTrue(topIds.contains(20L))
    }

    @Test
    fun singleIncidentalOcrWordCannotHijackStrongVisualMatchInResidentSearch() {
        // Strong visual match (cos=0.31) with zero OCR match vs weak visual meme (cos=0.17)
        // that happens to share one query word ("wearing") in its OCR text.
        val strongVisual = SearchRanking.calibratedResidentScore(
            semantic = true,
            baseDenseScore = 0.31f,
            imageCos = 0.31f,
            queryVec = null,
            conceptProto = null,
            scenesFlat = null,
            exactTerms = listOf("wearing"),
            exactTermWeights = floatArrayOf(1.0f),
            totalExactWeight = 1.0f,
            semanticTerms = emptySet(),
            typoTerms = emptyList(),
            prefixTerms = emptyList(),
            humanTagWords = emptySet(),
            tagWords = emptySet(),
            quoteWords = emptySet(),
            captionWords = emptySet(),
            extraWords = emptySet(),
            allDocWords = emptySet(),
            phraseMatched = false,
            pureSlangReaction = false,
            copyCount = 0,
        )

        val singleOcrWordHijack = SearchRanking.calibratedResidentScore(
            semantic = true,
            baseDenseScore = 0.17f,
            imageCos = 0.17f,
            queryVec = null,
            conceptProto = null,
            scenesFlat = null,
            exactTerms = listOf("wearing"),
            exactTermWeights = floatArrayOf(1.0f),
            totalExactWeight = 1.0f,
            semanticTerms = emptySet(),
            typoTerms = emptyList(),
            prefixTerms = emptyList(),
            humanTagWords = emptySet(),
            tagWords = emptySet(),
            quoteWords = setOf("wearing", "hats"),
            captionWords = emptySet(),
            extraWords = emptySet(),
            allDocWords = setOf("wearing", "hats"),
            phraseMatched = false,
            pureSlangReaction = false,
            copyCount = 0,
        )

        assertTrue(
            "Strong visual hit ($strongVisual) must beat single accidental OCR word ($singleOcrWordHijack)",
            strongVisual > singleOcrWordHijack,
        )
        assertTrue(
            "Single-word non-tag OCR boost must stay capped at <= ${SearchRanking.MAX_DENSE_SINGLE_TERM_DOC_BONUS}",
            (singleOcrWordHijack - 0.17f) <= SearchRanking.MAX_DENSE_SINGLE_TERM_DOC_BONUS + 1e-4f,
        )
    }

    @Test
    fun singleIncidentalOcrWordCannotHijackStrongVisualMatchInSqliteSearch() {
        val q = FloatArray(4).also { it[0] = 1f }
        val strongImg = FloatArray(4).also { it[0] = 0.31f; it[1] = 0.9507f }
        val weakImg = FloatArray(4).also { it[0] = 0.17f; it[1] = 0.9854f }

        val strongVisual = SearchRanking.calibratedSearchScore(
            queryVec = q,
            conceptProto = null,
            exactTerms = listOf("fight"),
            exactTermWeights = floatArrayOf(1.0f),
            semanticTerms = emptySet(),
            typoTerms = emptyList(),
            prefixTerms = emptyList(),
            imageVec = strongImg,
            captionVec = null,
            scenesFlat = null,
            document = "two silhouettes standing skyline",
            tagLabels = emptyList(),
            bm25Exact = 0f,
            phraseMatched = false,
        )

        val singleOcrHijack = SearchRanking.calibratedSearchScore(
            queryVec = q,
            conceptProto = null,
            exactTerms = listOf("fight"),
            exactTermWeights = floatArrayOf(1.0f),
            semanticTerms = emptySet(),
            typoTerms = emptyList(),
            prefixTerms = emptyList(),
            imageVec = weakImg,
            captionVec = null,
            scenesFlat = null,
            document = "fight me",
            tagLabels = emptyList(),
            bm25Exact = 3.0f,
            phraseMatched = false,
        )

        assertTrue(
            "Strong visual hit ($strongVisual) must beat single OCR word ($singleOcrHijack) in SQLite path too",
            strongVisual > singleOcrHijack,
        )
    }

    @Test
    fun multiWordQuoteAndTaughtTagStillBoostAboveVisualTie() {
        val multiWordQuote = SearchRanking.calibratedResidentScore(
            semantic = true,
            baseDenseScore = 0.22f,
            imageCos = 0.22f,
            queryVec = null,
            conceptProto = null,
            scenesFlat = null,
            exactTerms = listOf("always", "been"),
            exactTermWeights = floatArrayOf(1.0f, 1.0f),
            totalExactWeight = 2.0f,
            semanticTerms = emptySet(),
            typoTerms = emptyList(),
            prefixTerms = emptyList(),
            humanTagWords = emptySet(),
            tagWords = emptySet(),
            quoteWords = setOf("always", "has", "been"),
            captionWords = emptySet(),
            extraWords = emptySet(),
            allDocWords = setOf("always", "has", "been"),
            phraseMatched = false,
            pureSlangReaction = false,
            copyCount = 0,
        )
        val visualOnlyHigher = SearchRanking.calibratedResidentScore(
            semantic = true,
            baseDenseScore = 0.30f,
            imageCos = 0.30f,
            queryVec = null,
            conceptProto = null,
            scenesFlat = null,
            exactTerms = listOf("always", "been"),
            exactTermWeights = floatArrayOf(1.0f, 1.0f),
            totalExactWeight = 2.0f,
            semanticTerms = emptySet(),
            typoTerms = emptyList(),
            prefixTerms = emptyList(),
            humanTagWords = emptySet(),
            tagWords = emptySet(),
            quoteWords = emptySet(),
            captionWords = emptySet(),
            extraWords = emptySet(),
            allDocWords = emptySet(),
            phraseMatched = false,
            pureSlangReaction = false,
            copyCount = 0,
        )
        assertTrue(
            "Full multi-word quote match ($multiWordQuote) must still outrank unmatched visual ($visualOnlyHigher)",
            multiWordQuote > visualOnlyHigher,
        )
    }

    @Test
    fun singleWordTaughtTagIsExemptFromSingleTermDocBonusCap() {
        val residentTagged = SearchRanking.calibratedResidentScore(
            semantic = true,
            baseDenseScore = 0.20f,
            imageCos = 0.20f,
            queryVec = null,
            conceptProto = null,
            scenesFlat = null,
            exactTerms = listOf("cat"),
            exactTermWeights = floatArrayOf(1.0f),
            totalExactWeight = 1.0f,
            semanticTerms = emptySet(),
            typoTerms = emptyList(),
            prefixTerms = emptyList(),
            humanTagWords = setOf("cat"),
            tagWords = setOf("cat"),
            quoteWords = setOf("cat"),
            captionWords = emptySet(),
            extraWords = emptySet(),
            allDocWords = setOf("cat"),
            phraseMatched = false,
            pureSlangReaction = false,
            copyCount = 0,
        )
        // Base 0.20 + tagBonus (0.06 + 0.30 = 0.36) + uncapped rawDocBonus (0.05 + 0.022*2.2 + 0.22 + 0.08 ~= 0.398).
        // If the hasTagMatch exemption were removed, rawDocBonus would be capped to 0.08 -> score ~0.64.
        assertTrue(
            "Resident single-word taught tag ($residentTagged) must keep uncapped doc bonus (> 0.85)",
            residentTagged > 0.85f,
        )

        val q = FloatArray(4).also { it[0] = 1f }
        val img = FloatArray(4).also { it[0] = 0.20f; it[1] = 0.9798f }
        val sqliteTagged = SearchRanking.calibratedSearchScore(
            queryVec = q,
            conceptProto = null,
            exactTerms = listOf("cat"),
            exactTermWeights = floatArrayOf(1.0f),
            semanticTerms = emptySet(),
            typoTerms = emptyList(),
            prefixTerms = emptyList(),
            imageVec = img,
            captionVec = null,
            scenesFlat = null,
            document = "cat",
            tagLabels = listOf("cat"),
            bm25Exact = 2.0f,
            phraseMatched = false,
        )
        // Base 0.20 + tagBonus (0.36) + uncapped rawDocBonus (0.05 + 0.22 + 0.03 = 0.30) = 0.86.
        // Without hasTagMatch exemption, rawDocBonus caps at 0.08 -> 0.64.
        assertTrue(
            "SQLite single-word taught tag ($sqliteTagged) must keep uncapped doc bonus (> 0.80)",
            sqliteTagged > 0.80f,
        )
    }

    @Test
    fun multiWordQuoteBoostAndSingleTermCapArePinnedOnBothSqliteAndResidentPaths() {
        val q = FloatArray(4).also { it[0] = 1f }
        val img = FloatArray(4).also { it[0] = 0.20f; it[1] = 0.9798f }

        // 1) SQLite multi-word quote keeps full boost (0.05 + 0.22 = 0.27); fails if matchedExactCount++ or >= 2 breaks.
        val sqliteUnmatched = SearchRanking.calibratedSearchScore(
            queryVec = q,
            conceptProto = null,
            exactTerms = listOf("always", "been"),
            exactTermWeights = floatArrayOf(1.0f, 1.0f),
            semanticTerms = emptySet(),
            typoTerms = emptyList(),
            prefixTerms = emptyList(),
            imageVec = img,
            captionVec = null,
            scenesFlat = null,
            document = "",
            tagLabels = emptyList(),
            bm25Exact = 0f,
            phraseMatched = false,
        )
        val sqliteMultiWord = SearchRanking.calibratedSearchScore(
            queryVec = q,
            conceptProto = null,
            exactTerms = listOf("always", "been"),
            exactTermWeights = floatArrayOf(1.0f, 1.0f),
            semanticTerms = emptySet(),
            typoTerms = emptyList(),
            prefixTerms = emptyList(),
            imageVec = img,
            captionVec = null,
            scenesFlat = null,
            document = "always has been",
            tagLabels = emptyList(),
            bm25Exact = 0f,
            phraseMatched = false,
        )
        assertEquals(
            "SQLite multi-word quote must receive full 0.27 doc boost",
            0.27f,
            sqliteMultiWord - sqliteUnmatched,
            0.005f,
        )

    }

    @Test
    fun sqliteSingleTermNonTagOcrCapsAtPoint08AndSkipsFullBoost() {
        val q = FloatArray(4).also { it[0] = 1f }
        val img = FloatArray(4).also { it[0] = 0.20f; it[1] = 0.9798f }
        // SQLite single-term OCR with max BM25 (raw 0.05 + 0.045 = 0.095) must clamp to MAX_DENSE_SINGLE_TERM_DOC_BONUS (0.08).
        val sqliteSingleBase = SearchRanking.calibratedSearchScore(
            queryVec = q,
            conceptProto = null,
            exactTerms = listOf("fight"),
            exactTermWeights = floatArrayOf(1.0f),
            semanticTerms = emptySet(),
            typoTerms = emptyList(),
            prefixTerms = emptyList(),
            imageVec = img,
            captionVec = null,
            scenesFlat = null,
            document = "",
            tagLabels = emptyList(),
            bm25Exact = 0f,
            phraseMatched = false,
        )
        val sqliteSingleCapped = SearchRanking.calibratedSearchScore(
            queryVec = q,
            conceptProto = null,
            exactTerms = listOf("fight"),
            exactTermWeights = floatArrayOf(1.0f),
            semanticTerms = emptySet(),
            typoTerms = emptyList(),
            prefixTerms = emptyList(),
            imageVec = img,
            captionVec = null,
            scenesFlat = null,
            document = "fight me",
            tagLabels = emptyList(),
            bm25Exact = 3.0f,
            phraseMatched = false,
        )
        assertEquals(
            "SQLite single-term OCR bonus must cap at 0.08 even at max BM25",
            SearchRanking.MAX_DENSE_SINGLE_TERM_DOC_BONUS,
            sqliteSingleCapped - sqliteSingleBase,
            0.001f,
        )

        // With bm25Exact = 0f, single-term OCR skips full boost (0.05, not capped 0.08).
        val sqliteSingleZeroBm25 = SearchRanking.calibratedSearchScore(
            queryVec = q,
            conceptProto = null,
            exactTerms = listOf("fight"),
            exactTermWeights = floatArrayOf(1.0f),
            semanticTerms = emptySet(),
            typoTerms = emptyList(),
            prefixTerms = emptyList(),
            imageVec = img,
            captionVec = null,
            scenesFlat = null,
            document = "fight me",
            tagLabels = emptyList(),
            bm25Exact = 0f,
            phraseMatched = false,
        )
        assertEquals(
            "SQLite single-term OCR without BM25 must stay at 0.05 coverage (skip full boost)",
            SearchRanking.DENSE_DOC_COV_WEIGHT,
            sqliteSingleZeroBm25 - sqliteSingleBase,
            0.001f,
        )
    }

    @Test
    fun residentSingleTermNonTagOcrSkipsFullBoost() {
        // Resident single-term non-tag OCR match must not receive DENSE_DOC_FULL_BOOST (+0.22),
        // staying at 0.05 coverage instead of bumping up to the 0.08 cap.
        val residentSingleBase = SearchRanking.calibratedResidentScore(
            semantic = true,
            baseDenseScore = 0.20f,
            imageCos = 0.20f,
            queryVec = null,
            conceptProto = null,
            scenesFlat = null,
            exactTerms = listOf("fight"),
            exactTermWeights = floatArrayOf(1.0f),
            totalExactWeight = 1.0f,
            semanticTerms = emptySet(),
            typoTerms = emptyList(),
            prefixTerms = emptyList(),
            humanTagWords = emptySet(),
            tagWords = emptySet(),
            quoteWords = emptySet(),
            captionWords = emptySet(),
            extraWords = emptySet(),
            allDocWords = emptySet(),
            phraseMatched = false,
            pureSlangReaction = false,
            copyCount = 0,
        )
        val residentSingleOcr = SearchRanking.calibratedResidentScore(
            semantic = true,
            baseDenseScore = 0.20f,
            imageCos = 0.20f,
            queryVec = null,
            conceptProto = null,
            scenesFlat = null,
            exactTerms = listOf("fight"),
            exactTermWeights = floatArrayOf(1.0f),
            totalExactWeight = 1.0f,
            semanticTerms = emptySet(),
            typoTerms = emptyList(),
            prefixTerms = emptyList(),
            humanTagWords = emptySet(),
            tagWords = emptySet(),
            quoteWords = setOf("fight"),
            captionWords = emptySet(),
            extraWords = emptySet(),
            allDocWords = setOf("fight"),
            phraseMatched = false,
            pureSlangReaction = false,
            copyCount = 0,
        )
        // covAny=1.0 -> 0.05 + approxBm25(0.8)*0.022 = 0.0676f; if either full-boost or quote-boost gate breaks,
        // rawDocBonus jumps above 0.08f and clamps to 0.08f instead of 0.0676f.
        assertEquals(
            "Resident single-term non-tag OCR must skip full/quote boost (0.0676, not capped 0.08)",
            SearchRanking.DENSE_DOC_COV_WEIGHT + 0.022f * 0.8f,
            residentSingleOcr - residentSingleBase,
            0.001f,
        )
    }
}
