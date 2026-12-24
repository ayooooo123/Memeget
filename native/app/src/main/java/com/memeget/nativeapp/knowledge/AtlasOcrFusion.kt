package com.memeget.nativeapp.knowledge

import com.memeget.nativeapp.TextRegion
import java.text.Normalizer
import kotlin.math.exp
import kotlin.math.ln
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt

internal data class OcrLayoutSplit(
    val captionRegions: List<TextRegion>,
    val watermarkRegions: List<TextRegion>,
    val inframeRegions: List<TextRegion>,
    val captionText: String,
    val watermarkText: String,
    val inframeText: String,
)

internal data class OcrEntityMatch(
    val cardIndex: Int,
    val card: AtlasCard,
    val matchedText: String,
    val matchType: String,
    val strength: Float,
)

internal data class OcrFusionResult(
    val depictedHits: List<AtlasPackHit>,
    val mentionedCards: List<AtlasCard>,
    val watermarksMatched: List<String>,
    val enabled: Boolean,
    val alpha: Float,
)

internal data class OcrFusionCalibrator(
    val weights: FloatArray,
    val bias: Float,
    val featMean: FloatArray,
    val featStd: FloatArray,
    val threshold: Float = Float.POSITIVE_INFINITY,
) {
    fun predictProba(features: FloatArray): Float {
        require(features.size == FEATURE_COUNT) { "Expected $FEATURE_COUNT features, got ${features.size}" }
        var logit = bias.toDouble()
        for (i in 0 until FEATURE_COUNT) {
            val std = if (featStd[i] > MIN_STD) featStd[i].toDouble() else 1.0
            val norm = (features[i].toDouble() - featMean[i].toDouble()) / std
            logit += norm * weights[i].toDouble()
        }
        val clipped = logit.coerceIn(-LOGIT_CLIP, LOGIT_CLIP)
        return (1.0 / (1.0 + exp(-clipped))).toFloat()
    }

    fun isAccepted(features: FloatArray): Boolean {
        if (!threshold.isFinite()) return false
        return predictProba(features) >= threshold
    }

    override fun equals(other: Any?): Boolean {
        if (this === other) return true
        if (other !is OcrFusionCalibrator) return false
        return weights.contentEquals(other.weights) &&
            bias == other.bias &&
            featMean.contentEquals(other.featMean) &&
            featStd.contentEquals(other.featStd) &&
            threshold == other.threshold
    }

    override fun hashCode(): Int {
        var result = weights.contentHashCode()
        result = 31 * result + bias.hashCode()
        result = 31 * result + featMean.contentHashCode()
        result = 31 * result + featStd.contentHashCode()
        result = 31 * result + threshold.hashCode()
        return result
    }

    companion object {
        const val FEATURE_COUNT: Int = 8
        private const val LOGIT_CLIP: Double = 30.0
        private const val MIN_STD: Float = 1e-6f
        private const val GAP_RANK_INDEX: Int = 4

        fun extractFeatures(
            fusedScores: FloatArray,
            visualScores: FloatArray,
            ocrTop1Strength: Float,
            ocrMatchCount: Int,
        ): FloatArray {
            val top1 = if (fusedScores.isNotEmpty()) fusedScores[0] else 0f
            val top2 = if (fusedScores.size > 1) fusedScores[1] else 0f
            val margin = top1 - top2
            val z = computeTop1ZScore(fusedScores, top1)
            val fifth = if (fusedScores.size > GAP_RANK_INDEX) fusedScores[GAP_RANK_INDEX] else top2
            val gap15 = top1 - fifth

            val visTop1 = if (visualScores.isNotEmpty()) visualScores[0] else 0f
            val visTop2 = if (visualScores.size > 1) visualScores[1] else 0f
            val visMargin = visTop1 - visTop2
            val log1pMatches = ln(1.0 + max(0, ocrMatchCount).toDouble()).toFloat()

            return floatArrayOf(
                top1,
                margin,
                z,
                gap15,
                visTop1,
                visMargin,
                ocrTop1Strength,
                log1pMatches,
            )
        }

        private fun computeTop1ZScore(scores: FloatArray, top1: Float): Float {
            if (scores.size < 2) return 0f
            var sum = 0.0
            for (s in scores) sum += s.toDouble()
            val mean = sum / scores.size
            var sq = 0.0
            for (s in scores) {
                val d = s.toDouble() - mean
                sq += d * d
            }
            val std = sqrt(sq / scores.size)
            return if (std > MIN_STD.toDouble()) ((top1.toDouble() - mean) / std).toFloat() else 0f
        }
    }
}

internal object AtlasOcrFusion {
    const val DEFAULT_OCR_FUSION_ENABLED: Boolean = false
    const val DEFAULT_OCR_FUSION_ALPHA: Float = 0.04f
    private const val DEFAULT_TOP_K: Int = 10

    private const val STRENGTH_CANONICAL_MULTI: Float = 1.0f
    private const val STRENGTH_ALIAS_MULTI: Float = 0.90f
    private const val STRENGTH_GLUED_MULTI: Float = 0.90f
    private const val STRENGTH_CANONICAL_SINGLE: Float = 0.90f
    private const val STRENGTH_WATERMARK: Float = 0.80f
    private const val STRENGTH_ALIAS_SINGLE: Float = 0.50f

    private const val MIN_SINGLE_CANONICAL_LEN: Int = 5
    private const val MIN_SINGLE_ALIAS_LEN: Int = 6
    private const val MIN_GLUED_NOSPACE_LEN: Int = 10
    private const val MIN_BRAND_WATERMARK_LEN: Int = 3

    private const val SAME_LINE_OVERLAP: Float = 0.50f
    private const val CORNER_MAX_WIDTH: Float = 0.32f
    private const val CORNER_MAX_HEIGHT: Float = 0.14f
    private const val CORNER_MAX_CHARS: Int = 24
    private const val CORNER_X_LEFT: Float = 0.28f
    private const val CORNER_X_RIGHT: Float = 0.72f
    private const val CORNER_Y_TOP: Float = 0.18f
    private const val CORNER_Y_BOTTOM: Float = 0.82f
    private const val WIDE_LINE_MIN_SPAN: Float = 0.38f
    private const val CENTER_BAND_LEFT: Float = 0.35f
    private const val CENTER_BAND_RIGHT: Float = 0.65f
    private const val TOP_STRIP_MAX_CY: Float = 0.26f
    private const val TOP_CONT_MAX_CY: Float = 0.42f
    private const val TOP_CONT_GAP_RATIO: Float = 1.2f
    private const val BOTTOM_STRIP_MIN_CY: Float = 0.76f
    private const val CORNER_HEIGHT_RATIO: Float = 0.70f

    private val NON_ALNUM = Regex("[^a-z0-9]+")
    private val MULTI_SPACE = Regex("\\s+")
    private val BOILERPLATE_RE = Regex(
        pattern = "\\b(?:" +
            "ifunny(?:\\.(?:co|ce|c0))?|" +
            "funny\\.co|" +
            "imgflip(?:\\.com)?|" +
            "made\\s+with\\s+mematic|" +
            "mematic|" +
            "9gag(?:\\.com)?|" +
            "shutterstock|" +
            "getty\\s+images|" +
            "istock(?:photo)?|" +
            "alamy|" +
            "dreamstime|" +
            "cheezburger|" +
            "know\\s+your\\s+meme|" +
            "quickmeme|" +
            "makeameme" +
            ")\\b",
        option = RegexOption.IGNORE_CASE,
    )
    private val CHYRON_ROLE_RE = Regex(
        "\\b(?:ceo|founder|host|senator|president|governor|actor|director|doctor|dr|prof|podcast|interview|live|exclusive|breaking)\\b",
        RegexOption.IGNORE_CASE,
    )

    private val DEFAULT_WATERMARK_ALIASES: Map<String, List<String>> = mapOf(
        "hbo" to listOf("hbo", "home box office"),
        "cnn" to listOf("cnn", "cable news network"),
        "bbc" to listOf("bbc", "bbc news", "bbc one", "bbc world"),
        "nbc" to listOf("nbc", "nbc news"),
        "cbs" to listOf("cbs", "cbs news"),
        "abc" to listOf("abc", "abc news"),
        "fox" to listOf("fox"),
        "fox news" to listOf("fox news"),
        "espn" to listOf("espn"),
        "netflix" to listOf("netflix"),
        "hulu" to listOf("hulu"),
        "wwe" to listOf("wwe"),
        "ufc" to listOf("ufc"),
        "nba" to listOf("nba"),
        "nfl" to listOf("nfl"),
        "nasa" to listOf("nasa"),
        "adult swim" to listOf("adult swim"),
        "comedy central" to listOf("comedy central"),
        "sky news" to listOf("sky news"),
    )

    private val KNOWN_WATERMARK_TOKENS: Set<String> =
        DEFAULT_WATERMARK_ALIASES.keys + DEFAULT_WATERMARK_ALIASES.values.flatten()

    private val GENERIC_STOPWORDS: Set<String> = setOf(
        "a", "an", "the", "and", "or", "for", "with", "from", "this", "that", "here", "there",
        "it", "you", "life", "after", "today", "water", "thing", "happy", "black", "brother",
        "nothing", "car", "order", "boy", "man", "men", "woman", "women", "girl", "time",
        "people", "person", "world", "movie", "music", "video", "photo", "house", "home",
        "family", "friends", "school", "story", "night", "funny", "smile", "love", "work",
        "game", "play", "show", "news", "real", "good", "best", "free", "more", "most",
        "very", "just", "only", "back", "king", "queen", "hero", "star", "podcast", "team",
    )

    fun stripMemeHostBoilerplate(text: String): String {
        if (text.isBlank()) return ""
        return MULTI_SPACE.replace(BOILERPLATE_RE.replace(text, " "), " ").trim()
    }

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

    fun matchCatalog(
        cards: List<AtlasCard>,
        ocrText: String,
        captionText: String = "",
        watermarkText: String = "",
    ): List<OcrEntityMatch> {
        val cleanedOcr = stripMemeHostBoilerplate(listOf(ocrText, captionText).filter { it.isNotBlank() }.joinToString(" "))
        val normText = normalizeSurface(cleanedOcr)
        val nospaceText = normText.replace(" ", "")
        val paddedText = if (normText.isNotEmpty()) " $normText " else ""

        val cleanedWm = stripMemeHostBoilerplate(watermarkText)
        val normWm = normalizeSurface(cleanedWm)
        val paddedWm = if (normWm.isNotEmpty()) " $normWm " else ""

        if (paddedText.isEmpty() && paddedWm.isEmpty()) return emptyList()

        val matches = ArrayList<OcrEntityMatch>()
        for (idx in cards.indices) {
            val match = matchCard(idx, cards[idx], paddedText, nospaceText, paddedWm)
            if (match != null) matches.add(match)
        }
        matches.sortWith(compareByDescending<OcrEntityMatch> { it.strength }.thenBy { it.cardIndex })
        return matches
    }

    fun fuse(
        baseHits: List<AtlasPackHit>,
        cards: List<AtlasCard>,
        layout: OcrLayoutSplit,
        enabled: Boolean = DEFAULT_OCR_FUSION_ENABLED,
        alpha: Float = DEFAULT_OCR_FUSION_ALPHA,
        topK: Int = DEFAULT_TOP_K,
    ): OcrFusionResult {
        if (!enabled) {
            return OcrFusionResult(
                depictedHits = baseHits.take(topK),
                mentionedCards = emptyList(),
                watermarksMatched = emptyList(),
                enabled = false,
                alpha = alpha,
            )
        }
        val combinedOcr = listOf(layout.captionText, layout.inframeText)
            .filter { it.isNotBlank() }
            .joinToString("\n")
        val matches = matchCatalog(
            cards = cards,
            ocrText = combinedOcr,
            captionText = "",
            watermarkText = layout.watermarkText,
        )
        val strengthById = HashMap<String, Float>(matches.size)
        for (m in matches) {
            val prev = strengthById[m.card.id]
            if (prev == null || m.strength > prev) {
                strengthById[m.card.id] = m.strength
            }
        }
        val reranked = baseHits.map { hit ->
            val boost = alpha * (strengthById[hit.card.id] ?: 0f)
            hit.copy(score = hit.score + boost)
        }.sortedWith(
            compareByDescending<AtlasPackHit> { it.score }
                .thenBy { it.index },
        ).take(topK)

        val mentioned = matches.map { it.card }.distinctBy { it.id }
        val watermarks = collectMatchedWatermarks(layout.watermarkText, matches)
        return OcrFusionResult(
            depictedHits = reranked,
            mentionedCards = mentioned,
            watermarksMatched = watermarks,
            enabled = true,
            alpha = alpha,
        )
    }

    private fun matchCard(
        cardIndex: Int,
        card: AtlasCard,
        paddedText: String,
        nospaceText: String,
        paddedWm: String,
    ): OcrEntityMatch? {
        var best: OcrEntityMatch? = null
        val normName = normalizeSurface(card.name)
        if (normName.isNotEmpty() && !isBlockedSurface(normName)) {
            best = pickStronger(best, matchSurface(cardIndex, card, normName, isCanonical = true, paddedText, nospaceText))
        }
        for (alias in card.aliases) {
            val normAlias = normalizeSurface(alias)
            if (normAlias.isEmpty() || isBlockedSurface(normAlias)) continue
            best = pickStronger(best, matchSurface(cardIndex, card, normAlias, isCanonical = false, paddedText, nospaceText))
        }
        val wmMatch = matchWatermarkCard(cardIndex, card, normName, paddedWm, paddedText)
        return pickStronger(best, wmMatch)
    }

    private fun matchSurface(
        cardIndex: Int,
        card: AtlasCard,
        normSurface: String,
        isCanonical: Boolean,
        paddedText: String,
        nospaceText: String,
    ): OcrEntityMatch? {
        if (paddedText.isEmpty()) return null
        val isMultiWord = ' ' in normSurface
        if (isMultiWord) {
            if (" $normSurface " in paddedText) {
                val strength = if (isCanonical) STRENGTH_CANONICAL_MULTI else STRENGTH_ALIAS_MULTI
                val type = if (isCanonical) "canonical_multi" else "alias_multi"
                return OcrEntityMatch(cardIndex, card, normSurface, type, strength)
            }
            if (isCanonical) {
                val nospaceSurface = normSurface.replace(" ", "")
                if (nospaceSurface.length >= MIN_GLUED_NOSPACE_LEN &&
                    nospaceSurface.any { it.isLetter() } &&
                    nospaceSurface in nospaceText
                ) {
                    return OcrEntityMatch(cardIndex, card, normSurface, "glued_multi", STRENGTH_GLUED_MULTI)
                }
            }
            return null
        }
        val minLen = if (isCanonical) MIN_SINGLE_CANONICAL_LEN else MIN_SINGLE_ALIAS_LEN
        if (normSurface.length >= minLen && " $normSurface " in paddedText) {
            val strength = if (isCanonical) STRENGTH_CANONICAL_SINGLE else STRENGTH_ALIAS_SINGLE
            val type = if (isCanonical) "canonical_single" else "alias_single"
            return OcrEntityMatch(cardIndex, card, normSurface, type, strength)
        }
        return null
    }

    private fun matchWatermarkCard(
        cardIndex: Int,
        card: AtlasCard,
        normName: String,
        paddedWm: String,
        paddedText: String,
    ): OcrEntityMatch? {
        if (!card.kind.equals("brand", ignoreCase = true)) return null
        if (normName.isEmpty() || normName in GENERIC_STOPWORDS) return null

        val knownAliases = DEFAULT_WATERMARK_ALIASES[normName]
        if (knownAliases != null) {
            val searchSpace = "$paddedWm$paddedText"
            for (alias in knownAliases) {
                if (" $alias " in searchSpace) {
                    return OcrEntityMatch(cardIndex, card, alias, "watermark", STRENGTH_WATERMARK)
                }
            }
        }
        if (paddedWm.isNotEmpty() && (normName.length >= MIN_BRAND_WATERMARK_LEN || normName in KNOWN_WATERMARK_TOKENS)) {
            if (" $normName " in paddedWm) {
                return OcrEntityMatch(cardIndex, card, normName, "watermark", STRENGTH_WATERMARK)
            }
        }
        return null
    }

    private fun collectMatchedWatermarks(watermarkText: String, matches: List<OcrEntityMatch>): List<String> {
        val found = LinkedHashSet<String>()
        for (m in matches) {
            if (m.matchType == "watermark") found.add(m.matchedText)
        }
        val normWm = normalizeSurface(stripMemeHostBoilerplate(watermarkText))
        if (normWm.isNotEmpty()) {
            val padded = " $normWm "
            for ((canonical, aliases) in DEFAULT_WATERMARK_ALIASES) {
                if (aliases.any { " $it " in padded }) found.add(canonical)
            }
        }
        return found.toList()
    }

    private fun isBlockedSurface(normSurface: String): Boolean {
        if (normSurface in GENERIC_STOPWORDS) return true
        val words = normSurface.split(' ')
        if (words.size == 2 && words[0] == "the" && words[1] in GENERIC_STOPWORDS) return true
        return false
    }

    private fun pickStronger(current: OcrEntityMatch?, candidate: OcrEntityMatch?): OcrEntityMatch? {
        if (candidate == null) return current
        if (current == null || candidate.strength > current.strength) return candidate
        return current
    }

    internal fun normalizeSurface(text: String): String {
        val decomposed = Normalizer.normalize(text, Normalizer.Form.NFKD)
        val ascii = buildString(decomposed.length) {
            for (ch in decomposed) {
                if (ch.code < 128) append(ch.lowercaseChar())
            }
        }
        return MULTI_SPACE.replace(NON_ALNUM.replace(ascii, " ").trim(), " ")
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
        return nearestGap > maxLineH || box.height < CORNER_HEIGHT_RATIO * widestH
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
}
