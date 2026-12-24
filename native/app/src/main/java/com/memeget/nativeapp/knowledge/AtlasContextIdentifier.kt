package com.memeget.nativeapp.knowledge

import com.memeget.nativeapp.TextRegion
import java.text.Normalizer
import kotlin.math.max
import kotlin.math.min

internal data class OcrLayoutSplit(
    val captionRegions: List<TextRegion>,
    val watermarkRegions: List<TextRegion>,
    val inframeRegions: List<TextRegion>,
    val captionText: String,
    val watermarkText: String,
    val inframeText: String,
)

internal data class ContextIdentificationResult(
    val depictedHits: List<AtlasPackHit>,
    val mentionedCards: List<AtlasCard>,
    val watermarksMatched: List<String>,
    val abstainedPerson: Boolean,
    val abstainReason: String,
)

internal object AtlasContextIdentifier {
    /**
     * Step 7 context identification stays default-OFF so frozen Step 6 remains
     * the baseline unless callers explicitly opt in.
     */
    const val DEFAULT_CONTEXT_IDENTIFICATION_ENABLED: Boolean = false

    private const val SAME_LINE_OVERLAP = 0.50f
    private const val CORNER_MAX_WIDTH = 0.32f
    private const val CORNER_MAX_HEIGHT = 0.14f
    private const val CORNER_MAX_CHARS = 24
    private const val CORNER_X_LEFT = 0.28f
    private const val CORNER_X_RIGHT = 0.72f
    private const val CORNER_Y_TOP = 0.18f
    private const val CORNER_Y_BOTTOM = 0.82f
    private const val WIDE_LINE_MIN_SPAN = 0.38f
    private const val CENTER_BAND_LEFT = 0.35f
    private const val CENTER_BAND_RIGHT = 0.65f
    private const val TOP_STRIP_MAX_CY = 0.26f
    private const val TOP_CONT_MAX_CY = 0.42f
    private const val TOP_CONT_GAP_RATIO = 1.2f
    private const val BOTTOM_STRIP_MIN_CY = 0.76f
    private const val MAX_WATERMARK_WORDS = 3
    private const val MAX_NGRAM = 5
    private const val MIN_SINGLE_WORD_CHARS = 6
    private const val DEFAULT_CONTRAST_DROP_MIN = 0.03f

    private val NON_ALNUM = Regex("[^a-z0-9]+")
    private val CHYRON_ROLE_RE = Regex(
        "\\b(?:ceo|founder|host|senator|president|governor|actor|director|doctor|dr|prof|podcast|interview|live|exclusive|breaking)\\b",
        RegexOption.IGNORE_CASE,
    )
    private val PERSON_OR_CHARACTER_KINDS = setOf("person", "character")
    private val WATERMARK_AMBIGUOUS_TOKENS = setOf(
        "fox", "ted", "fx", "abc", "cbs", "nbc", "pbs", "amc", "tnt", "tbs", "mtv", "snl",
    )
    private val WATERMARK_LINE_MODIFIERS = setOf(
        "live", "hd", "uhd", "4k", "tv", "news", "sports", "now", "plus",
        "exclusive", "breaking", "replay", "originals", "channel", "network",
    )
    private val DEFAULT_WATERMARK_ALIASES: Map<String, List<String>> = mapOf(
        "hbo" to listOf("hbo", "home box office"),
        "cnn" to listOf("cnn", "cable news network"),
        "bbc" to listOf("bbc", "bbc news", "bbc one", "bbc world"),
        "nbc" to listOf("nbc", "nbc news"),
        "cbs" to listOf("cbs", "cbs news"),
        "abc" to listOf("abc", "abc news"),
        "fox" to listOf("fox"),
        "espn" to listOf("espn"),
        "mtv" to listOf("mtv"),
        "amc" to listOf("amc"),
        "tnt" to listOf("tnt"),
        "tbs" to listOf("tbs"),
        "snl" to listOf("snl", "saturday night live"),
        "wwe" to listOf("wwe"),
        "ufc" to listOf("ufc"),
        "nba" to listOf("nba"),
        "nfl" to listOf("nfl"),
        "nasa" to listOf("nasa"),
        "ted" to listOf("ted", "ted talks"),
        "netflix" to listOf("netflix"),
        "hulu" to listOf("hulu"),
        "espn+" to listOf("espn+", "espn plus"),
        "msnbc" to listOf("msnbc"),
        "cnbc" to listOf("cnbc"),
        "pbs" to listOf("pbs", "pbs newshour"),
        "fx" to listOf("fx", "fx networks"),
        "adult swim" to listOf("adult swim"),
        "comedy central" to listOf("comedy central"),
        "fox news" to listOf("fox news", "fox news channel"),
        "sky news" to listOf("sky news"),
    )
    private val GENERIC_STOPWORDS = setOf(
        "a", "an", "the", "and", "or", "for", "with", "from", "this", "that", "here", "there",
        "people", "person", "movie", "music", "video", "photo", "house", "home", "time", "life",
        "love", "work", "game", "play", "show", "news", "real", "good", "best", "free", "more",
        "most", "very", "just", "only", "back", "man", "men", "woman", "women", "girl", "boy",
        "king", "queen", "hero", "star", "podcast", "team",
    )
    private val CHYRON_ROLE_CUES = setOf(
        "ceo", "founder", "host", "senator", "president", "governor", "actor", "director",
        "doctor", "dr", "prof", "podcast", "interview", "live", "exclusive", "breaking",
    )

    fun splitRegions(
        regions: List<TextRegion>,
        imageWidth: Int,
        imageHeight: Int,
    ): OcrLayoutSplit {
        if (regions.isEmpty() || imageWidth <= 0 || imageHeight <= 0) {
            return OcrLayoutSplit(emptyList(), emptyList(), emptyList(), "", "", "")
        }
        val lines = groupReadingLines(regions)
        val w = imageWidth.toFloat()
        val h = imageHeight.toFloat()
        val captionLines = ArrayList<List<TextRegion>>()
        val watermarkLines = ArrayList<List<TextRegion>>()
        val inframeLines = ArrayList<List<TextRegion>>()
        var prevTopY1: Float? = null
        var prevTopH: Float? = null

        for (line in lines) {
            val (lineWm, remLine) = peelLineWatermarks(line, w, h)
            if (lineWm.isNotEmpty()) watermarkLines.add(lineWm)
            if (remLine.isEmpty()) continue

            val lineY0 = remLine.minOf { it.y }
            val lineY1 = remLine.maxOf { it.y + it.height }
            val lineCy = (lineY0 + lineY1) / 2f
            val lineH = max(1f, lineY1 - lineY0)
            val lineText = remLine.joinToString(" ") { it.text.trim() }

            val isTopStrip = lineCy <= TOP_STRIP_MAX_CY * h
            val isTopContinuation = prevTopY1 != null && prevTopH != null &&
                (lineY0 - prevTopY1) <= TOP_CONT_GAP_RATIO * prevTopH &&
                lineCy <= TOP_CONT_MAX_CY * h
            val isBottomStrip = lineCy >= BOTTOM_STRIP_MIN_CY * h && !isChyronLine(lineText)

            if (isTopStrip || isTopContinuation) {
                captionLines.add(remLine)
                prevTopY1 = lineY1
                prevTopH = lineH
            } else if (isBottomStrip) {
                captionLines.add(remLine)
                prevTopY1 = null
                prevTopH = null
            } else {
                inframeLines.add(remLine)
                prevTopY1 = null
                prevTopH = null
            }
        }
        return OcrLayoutSplit(
            captionRegions = captionLines.flatten(),
            watermarkRegions = watermarkLines.flatten(),
            inframeRegions = inframeLines.flatten(),
            captionText = joinLines(captionLines),
            watermarkText = joinLines(watermarkLines),
            inframeText = joinLines(inframeLines),
        )
    }

    fun identify(
        atlas: MemeAtlas,
        baseHits: List<AtlasPackHit>,
        maskedHits: List<AtlasPackHit>?,
        layout: OcrLayoutSplit,
        contrastDropMin: Float = DEFAULT_CONTRAST_DROP_MIN,
        enabled: Boolean = DEFAULT_CONTEXT_IDENTIFICATION_ENABLED,
    ): ContextIdentificationResult {
        if (!enabled) {
            return ContextIdentificationResult(
                depictedHits = baseHits,
                mentionedCards = emptyList(),
                watermarksMatched = emptyList(),
                abstainedPerson = false,
                abstainReason = "disabled_default_off",
            )
        }
        val captionMentions = extractMentionedCards(atlas, layout.captionText)
        val inframeMentions = extractMentionedCards(atlas, layout.inframeText)
        val mentionedCards = mergeDistinctCards(captionMentions, inframeMentions)
        val captionPersonIds = captionMentions
            .filter { it.kind in PERSON_OR_CHARACTER_KINDS }
            .map { it.id }
            .toSet()
        val inframePersonIds = inframeMentions
            .filter { it.kind in PERSON_OR_CHARACTER_KINDS }
            .map { it.id }
            .toSet()

        val watermarksMatched = matchWatermarks(layout.watermarkText, layout.inframeText)
        val maskedById = maskedHits?.associateBy { it.card.id }
        val suppressedIds = HashSet<String>()
        for (hit in baseHits) {
            val id = hit.card.id
            if (hit.card.kind !in PERSON_OR_CHARACTER_KINDS) continue
            if (id in captionPersonIds && id !in inframePersonIds) {
                suppressedIds.add(id)
                continue
            }
            val masked = maskedById?.get(id)
            if (id in captionPersonIds && masked != null && (hit.score - masked.score) >= contrastDropMin) {
                suppressedIds.add(id)
            }
        }

        val depictedHits = baseHits.filter { it.card.id !in suppressedIds }
        val (abstained, reason) = evaluatePersonAbstention(
            topDepicted = depictedHits.firstOrNull(),
            captionPersonIds = captionPersonIds,
            inframePersonIds = inframePersonIds,
            watermarksMatched = watermarksMatched,
            hasChyronCue = hasExplicitChyronCue(layout.inframeText),
        )
        return ContextIdentificationResult(
            depictedHits = depictedHits,
            mentionedCards = mentionedCards,
            watermarksMatched = watermarksMatched,
            abstainedPerson = abstained,
            abstainReason = reason,
        )
    }

    internal fun normalizeSurface(text: String): String {
        val decomposed = Normalizer.normalize(text, Normalizer.Form.NFKD)
        val ascii = buildString(decomposed.length) {
            for (ch in decomposed) {
                if (ch.code < 128) append(ch.lowercaseChar())
            }
        }
        return NON_ALNUM.replace(ascii, " ").trim().replace(Regex("\\s+"), " ")
    }

    private fun groupReadingLines(regions: List<TextRegion>): List<List<TextRegion>> {
        val kept = regions.filter { it.text.trim().isNotEmpty() && it.width > 0f && it.height > 0f }
            .sortedBy { it.y + (it.height / 2f) }
        val lines = ArrayList<ArrayList<TextRegion>>()
        val tops = ArrayList<Float>()
        val bottoms = ArrayList<Float>()
        for (r in kept) {
            val rTop = r.y
            val rBottom = r.y + r.height
            if (lines.isNotEmpty()) {
                val lastIdx = lines.lastIndex
                val overlap = min(bottoms[lastIdx], rBottom) - max(tops[lastIdx], rTop)
                val shorter = min(bottoms[lastIdx] - tops[lastIdx], rBottom - rTop)
                if (shorter > 0f && overlap >= SAME_LINE_OVERLAP * shorter) {
                    lines[lastIdx].add(r)
                    tops[lastIdx] = min(tops[lastIdx], rTop)
                    bottoms[lastIdx] = max(bottoms[lastIdx], rBottom)
                    continue
                }
            }
            lines.add(arrayListOf(r))
            tops.add(rTop)
            bottoms.add(rBottom)
        }
        for (line in lines) line.sortBy { it.x }
        return lines
    }

    private fun peelLineWatermarks(
        line: List<TextRegion>,
        w: Float,
        h: Float,
    ): Pair<List<TextRegion>, List<TextRegion>> {
        val wideCentered = isWideCenteredLine(line, w)
        val wm = ArrayList<TextRegion>()
        val rem = ArrayList<TextRegion>()
        val widestH = line.maxByOrNull { it.width }?.height ?: 0f
        val maxLineH = line.maxOf { it.height }

        for (idx in line.indices) {
            val box = line[idx]
            if (isCompactCornerBox(box, w, h) && shouldPeelCorner(box, idx, line, wideCentered, w, maxLineH, widestH)) {
                wm.add(box)
            } else {
                rem.add(box)
            }
        }
        return wm to rem
    }

    private fun shouldPeelCorner(
        box: TextRegion,
        idx: Int,
        line: List<TextRegion>,
        wideCentered: Boolean,
        w: Float,
        maxLineH: Float,
        widestH: Float = 0f,
    ): Boolean {
        if (!wideCentered) return true
        val x1 = box.x + box.width
        val outsideCenter = x1 <= CENTER_BAND_LEFT * w || box.x >= CENTER_BAND_RIGHT * w
        val strictCornerEdge = x1 <= CORNER_X_LEFT * w || box.x >= CORNER_X_RIGHT * w
        if (!outsideCenter || !strictCornerEdge || line.size <= 1) return false
        var nearestGap = Float.MAX_VALUE
        if (idx > 0) {
            val prev = line[idx - 1]
            nearestGap = min(nearestGap, max(0f, box.x - (prev.x + prev.width)))
        }
        if (idx + 1 < line.size) {
            nearestGap = min(nearestGap, max(0f, line[idx + 1].x - x1))
        }
        return nearestGap > maxLineH || box.height < 0.70f * widestH
    }

    private fun isCompactCornerBox(box: TextRegion, w: Float, h: Float): Boolean {
        if (box.width > CORNER_MAX_WIDTH * w || box.height > CORNER_MAX_HEIGHT * h) return false
        if (box.text.trim().length > CORNER_MAX_CHARS) return false
        val inX = box.x <= CORNER_X_LEFT * w || (box.x + box.width) >= CORNER_X_RIGHT * w
        val inY = box.y <= CORNER_Y_TOP * h || (box.y + box.height) >= CORNER_Y_BOTTOM * h
        return inX && inY
    }

    private fun isWideCenteredLine(line: List<TextRegion>, w: Float): Boolean {
        if (line.isEmpty()) return false
        val x0 = line.minOf { it.x }
        val x1 = line.maxOf { it.x + it.width }
        return (x1 - x0) > WIDE_LINE_MIN_SPAN * w || (x0 <= CENTER_BAND_LEFT * w && x1 >= CENTER_BAND_RIGHT * w)
    }

    private fun isChyronLine(lineText: String): Boolean {
        if ('|' in lineText) return true
        val hasSep = " - " in lineText || " — " in lineText || " – " in lineText
        return hasSep && CHYRON_ROLE_RE.containsMatchIn(lineText)
    }

    private fun joinLines(lines: List<List<TextRegion>>): String =
        lines.joinToString("\n") { line -> line.joinToString(" ") { it.text.trim() } }

    private fun extractMentionedCards(atlas: MemeAtlas, text: String): List<AtlasCard> {
        val norm = normalizeSurface(text)
        if (norm.isEmpty()) return emptyList()
        val tokens = norm.split(' ')
        val matched = LinkedHashMap<String, AtlasCard>()
        val maxSpan = minOf(MAX_NGRAM, tokens.size)
        for (span in maxSpan downTo 1) {
            for (start in 0..(tokens.size - span)) {
                val phrase = tokens.subList(start, start + span).joinToString(" ")
                if (span == 1 && (phrase.length < MIN_SINGLE_WORD_CHARS || phrase in GENERIC_STOPWORDS)) {
                    continue
                }
                val card = atlas.cardFor(phrase) ?: continue
                if (card.id !in matched) matched[card.id] = card
            }
        }
        return matched.values.toList()
    }

    private fun mergeDistinctCards(first: List<AtlasCard>, second: List<AtlasCard>): List<AtlasCard> {
        val map = LinkedHashMap<String, AtlasCard>()
        for (c in first) map[c.id] = c
        for (c in second) map.putIfAbsent(c.id, c)
        return map.values.toList()
    }

    private fun matchWatermarks(watermarkText: String, inframeText: String): List<String> {
        val lines = ArrayList<String>()
        for (raw in watermarkText.lineSequence()) {
            val norm = normalizeSurface(raw)
            if (norm.isNotEmpty()) lines.add(norm)
        }
        for (raw in inframeText.lineSequence()) {
            val norm = normalizeSurface(raw)
            if (norm.isNotEmpty() && norm.split(' ').size <= MAX_WATERMARK_WORDS) lines.add(norm)
        }
        val matched = LinkedHashSet<String>()
        for (line in lines) {
            val words = line.split(' ')
            for ((canonical, aliases) in DEFAULT_WATERMARK_ALIASES) {
                if (matchesWatermarkLine(line, words, canonical, aliases)) matched.add(canonical)
            }
        }
        return matched.toList()
    }

    private fun matchesWatermarkLine(
        line: String,
        words: List<String>,
        canonical: String,
        aliases: List<String>,
    ): Boolean {
        for (alias in aliases) {
            val normAlias = normalizeSurface(alias)
            if (line == normAlias) return true
            if (canonical in WATERMARK_AMBIGUOUS_TOKENS) {
                val nonModifier = words.filter { it !in WATERMARK_LINE_MODIFIERS }
                if (nonModifier.size == 1 && nonModifier[0] == normAlias) return true
            } else if (normAlias.contains(' ') && line.contains(normAlias)) {
                return true
            } else if (normAlias in words && words.size <= MAX_WATERMARK_WORDS) {
                return true
            }
        }
        return false
    }

    private fun hasExplicitChyronCue(inframeText: String): Boolean {
        val norm = normalizeSurface(inframeText)
        if (norm.isEmpty()) return false
        return norm.split(' ').any { it in CHYRON_ROLE_CUES }
    }

    private fun evaluatePersonAbstention(
        topDepicted: AtlasPackHit?,
        captionPersonIds: Set<String>,
        inframePersonIds: Set<String>,
        watermarksMatched: List<String>,
        hasChyronCue: Boolean,
    ): Pair<Boolean, String> {
        if (topDepicted == null) {
            return if (captionPersonIds.isNotEmpty()) true to "caption_only_person_mention" else false to ""
        }
        if (topDepicted.card.kind != "person") {
            return if (captionPersonIds.isNotEmpty() && inframePersonIds.isEmpty()) {
                true to "caption_only_person_mention"
            } else {
                false to ""
            }
        }
        if (hasChyronCue && topDepicted.card.id in inframePersonIds) {
            return false to ""
        }
        return when {
            captionPersonIds.isNotEmpty() -> true to "caption_only_person_mention"
            watermarksMatched.isNotEmpty() -> true to "watermark_without_chyron_corroboration"
            else -> true to "uncorroborated_person_without_chyron"
        }
    }
}
