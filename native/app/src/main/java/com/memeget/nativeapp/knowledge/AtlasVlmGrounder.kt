package com.memeget.nativeapp.knowledge

import java.text.Normalizer
import kotlin.math.exp
import kotlin.math.ln
import kotlin.math.max
import kotlin.math.sqrt

internal data class VlmEntityProposal(
    val depicted: String,
    val franchise: String,
    val kind: String,
    val mentioned: String,
    val confidence: String,
    val depictedMeanLogprob: Float? = null,
    val depictedMinLogprob: Float? = null,
    val franchiseMeanLogprob: Float? = null,
    val rawText: String = "",
) {
    val isAbstained: Boolean
        get() = depicted.isEmpty() && franchise.isEmpty()
}

internal data class VlmVerifyChoice(
    val chosen: Int,
    val digitProbs: Map<Int, Float>,
    val pNone: Float,
) {
    fun probForSlot(slot: Int): Float = if (slot >= 1) (digitProbs[slot] ?: 0f) else 0f
}

internal data class VlmGroundedCandidate(
    val cardIndex: Int,
    val card: AtlasCard,
    val source: String,
    val matchTier: Float,
    val kindMatch: Float,
    val franchiseAgree: Float,
    val isCommonWord: Float,
    val sitelinks: Int,
    val rankScore: Float,
)

internal data class VlmGroundResult(
    val candidates: List<VlmGroundedCandidate>,
    val mentionedCandidates: List<VlmGroundedCandidate>,
    val proposal: VlmEntityProposal,
    val enabled: Boolean,
    val accepted: Boolean,
    val calibratedProb: Float,
)

internal data class VlmAtlasCalibrator(
    val weights: FloatArray,
    val bias: Float,
    val featMean: FloatArray,
    val featStd: FloatArray,
    val threshold: Float = Float.POSITIVE_INFINITY,
    val failClosed: Boolean = true,
    val requireDepictedSource: Boolean = false,
) {
    fun predictProba(features: FloatArray): Float {
        require(features.size == weights.size) { "Expected ${weights.size} features, got ${features.size}" }
        require(featMean.size == weights.size && featStd.size == weights.size) {
            "Calibrator mean/std dimensions must match weights (${weights.size})"
        }
        var logit = bias.toDouble()
        for (i in weights.indices) {
            val std = if (featStd[i] > MIN_STD) featStd[i].toDouble() else 1.0
            val norm = (features[i].toDouble() - featMean[i].toDouble()) / std
            logit += norm * weights[i].toDouble()
        }
        val clipped = logit.coerceIn(-LOGIT_CLIP, LOGIT_CLIP)
        return (1.0 / (1.0 + exp(-clipped))).toFloat()
    }

    fun isAccepted(features: FloatArray): Boolean {
        if (failClosed || !threshold.isFinite()) return false
        if (features.size != weights.size || features.size < FEATURE_COUNT || features[0] <= 0.5f) return false
        if (requireDepictedSource && features[IDX_IS_DEPICTED_SOURCE] <= 0.5f) return false
        return predictProba(features) >= threshold
    }

    override fun equals(other: Any?): Boolean {
        if (this === other) return true
        if (other !is VlmAtlasCalibrator) return false
        return weights.contentEquals(other.weights) &&
            bias == other.bias &&
            featMean.contentEquals(other.featMean) &&
            featStd.contentEquals(other.featStd) &&
            threshold == other.threshold &&
            failClosed == other.failClosed &&
            requireDepictedSource == other.requireDepictedSource
    }

    override fun hashCode(): Int {
        var result = weights.contentHashCode()
        result = 31 * result + bias.hashCode()
        result = 31 * result + featMean.contentHashCode()
        result = 31 * result + featStd.contentHashCode()
        result = 31 * result + threshold.hashCode()
        result = 31 * result + failClosed.hashCode()
        result = 31 * result + requireDepictedSource.hashCode()
        return result
    }

    private data class VisualMetrics(
        val z: Float,
        val rankScore: Float,
        val isTop1: Float,
        val margin: Float,
    )

    companion object {
        const val FEATURE_COUNT: Int = 17
        const val VERIFY_FEATURE_COUNT: Int = 21
        private const val IDX_IS_DEPICTED_SOURCE: Int = 8
        private const val LOGIT_CLIP: Double = 30.0
        private const val MIN_STD: Float = 1e-6f
        private const val VERIFY_LOG_RATIO_CLIP: Double = 6.0
        private const val VERIFY_EPS: Double = 1e-6

        fun failClosedDefault(): VlmAtlasCalibrator = VlmAtlasCalibrator(
            weights = FloatArray(FEATURE_COUNT),
            bias = -10f,
            featMean = FloatArray(FEATURE_COUNT),
            featStd = FloatArray(FEATURE_COUNT) { 1f },
            threshold = Float.POSITIVE_INFINITY,
            failClosed = true,
            requireDepictedSource = false,
        )

        fun extractFeatures(
            proposal: VlmEntityProposal,
            candidate: VlmGroundedCandidate?,
            visualScores: FloatArray? = null,
            ocrStrengths: Map<Int, Float>? = null,
        ): FloatArray {
            if (candidate == null) return FloatArray(FEATURE_COUNT)
            val confNum = AtlasVlmGrounder.confidenceScore(proposal.confidence)
            val depLp = if (candidate.source == "depicted") {
                proposal.depictedMeanLogprob
            } else {
                proposal.franchiseMeanLogprob ?: proposal.depictedMeanLogprob
            }
            val minLp = if (candidate.source == "depicted") proposal.depictedMinLogprob else depLp
            val depProb = safeExpProb(depLp, fallback = 0.5f)
            val minProb = safeExpProb(minLp, fallback = depProb)
            val depNorm = AtlasVlmGrounder.normalizeSurface(proposal.depicted)
            val franNorm = AtlasVlmGrounder.normalizeSurface(proposal.franchise)
            val noFranConflict = if (depNorm.isNotEmpty() && franNorm.isNotEmpty() && depNorm != franNorm) 0f else 1f
            val isDepSource = if (candidate.source == "depicted") 1f else 0f
            val depWordCount = if (depNorm.isEmpty()) 0 else depNorm.split(' ').count { it.isNotEmpty() }
            val multiwordOrFranchised = if (depWordCount >= 2 || franNorm.isNotEmpty()) 1f else 0f
            val notCommon = 1f - candidate.isCommonWord
            val vis = visualStats(visualScores, candidate.cardIndex)
            val ocrAgree = ocrStrengths?.get(candidate.cardIndex) ?: 0f
            val logSitelinks = ln(1.0 + max(0, candidate.sitelinks).toDouble()).toFloat() / 6f

            return floatArrayOf(
                1f,
                confNum,
                depProb,
                minProb,
                candidate.matchTier,
                candidate.kindMatch,
                noFranConflict,
                candidate.franchiseAgree,
                isDepSource,
                multiwordOrFranchised,
                notCommon,
                vis.z,
                vis.rankScore,
                vis.isTop1,
                vis.margin,
                ocrAgree,
                logSitelinks,
            )
        }

        fun extractVerifyGateFeatures(
            proposal: VlmEntityProposal,
            candidate: VlmGroundedCandidate?,
            visualScores: FloatArray? = null,
            ocrStrengths: Map<Int, Float>? = null,
            verifySlot: Int = 0,
            verifyChoice: VlmVerifyChoice? = null,
        ): FloatArray {
            val base = extractFeatures(proposal, candidate, visualScores, ocrStrengths)
            val out = FloatArray(VERIFY_FEATURE_COUNT)
            base.copyInto(out)
            if (candidate == null || verifyChoice == null) return out
            val pNone = verifyChoice.pNone.coerceIn(0f, 1f)
            val pTop1 = verifyChoice.probForSlot(verifySlot).coerceIn(0f, 1f)
            val choseTop1 = if (verifySlot >= 1 && verifyChoice.chosen == verifySlot) 1f else 0f
            val logRatio = (
                ln(max(pTop1.toDouble(), VERIFY_EPS) / max(pNone.toDouble(), VERIFY_EPS))
                    .coerceIn(-VERIFY_LOG_RATIO_CLIP, VERIFY_LOG_RATIO_CLIP) / VERIFY_LOG_RATIO_CLIP
                ).toFloat()
            out[FEATURE_COUNT] = pTop1
            out[FEATURE_COUNT + 1] = 1f - pNone
            out[FEATURE_COUNT + 2] = choseTop1
            out[FEATURE_COUNT + 3] = logRatio
            return out
        }

        private fun safeExpProb(lp: Float?, fallback: Float): Float {
            if (lp == null || !lp.isFinite()) return fallback
            return exp(lp.coerceIn(-10f, 0f).toDouble()).toFloat()
        }

        private fun visualStats(visualScores: FloatArray?, index: Int): VisualMetrics {
            if (visualScores == null || index !in visualScores.indices) return VisualMetrics(0f, 0f, 0f, 0f)
            val n = visualScores.size
            val raw = visualScores[index].toDouble()
            var sum = 0.0
            var better = 0
            var bestOther = Double.NEGATIVE_INFINITY
            for (i in visualScores.indices) {
                val d = visualScores[i].toDouble()
                sum += d
                if (d > raw) better++
                if (i != index && d > bestOther) bestOther = d
            }
            val mean = sum / n
            var sq = 0.0
            for (s in visualScores) {
                val d = s.toDouble() - mean
                sq += d * d
            }
            val std = sqrt(sq / n)
            val denom = if (std > MIN_STD.toDouble()) std else 1.0
            val z = ((raw - mean) / denom).toFloat().coerceIn(-3f, 6f)
            val logDenom = max(ln(1.0 + n.toDouble()), 1e-6)
            val rankScore = max(0.0, 1.0 - ln(1.0 + better.toDouble()) / logDenom).toFloat()
            val isTop1 = when {
                better == 0 -> 1f
                better < 5 -> 0.5f
                else -> 0f
            }
            val margin = if (n >= 2 && bestOther.isFinite()) {
                ((raw - bestOther).coerceIn(-0.2, 0.2) * 5.0).toFloat()
            } else {
                0f
            }
            return VisualMetrics(z = z, rankScore = rankScore, isTop1 = isTop1, margin = margin)
        }
    }
}

/**
 * Entity-agnostic on-device VLM entity parser and Atlas v2 graph grounder.
 *
 * Bridges compact Apache-2.0 VLMs (run via llama.cpp / libmtmd) with the offline Atlas v2 entity &
 * realm graph. Default-OFF (`DEFAULT_VLM_GROUNDING_ENABLED = false`) so existing Step 6/9 paths stay
 * untouched until explicitly enabled with a calibrated `VlmAtlasCalibrator`.
 */
internal class AtlasVlmGrounder(
    private val cards: List<AtlasCard>,
    sitelinksById: Map<String, Int> = emptyMap(),
) {
    private val sitelinks: IntArray = IntArray(cards.size)
    private val exactName: Map<String, List<Int>>
    private val exactAlias: Map<String, List<Int>>
    private val compactName: Map<String, List<Int>>
    private val compactAlias: Map<String, List<Int>>
    private val tokenInverted: Map<String, List<Int>>
    private val parentLinks: Array<Set<String>>

    init {
        val exactN = HashMap<String, MutableList<Int>>()
        val exactA = HashMap<String, MutableList<Int>>()
        val compN = HashMap<String, MutableList<Int>>()
        val compA = HashMap<String, MutableList<Int>>()
        val invTok = HashMap<String, MutableList<Int>>()
        val parents = Array<Set<String>>(cards.size) { emptySet() }

        for (idx in cards.indices) {
            val card = cards[idx]
            val qid = canonicalQid(card.id)
            sitelinks[idx] = sitelinksById[qid] ?: sitelinksById[card.id] ?: 0
            indexSurface(idx, card.name, exactN, compN, invTok)
            for (alias in card.aliases) {
                indexSurface(idx, alias, exactA, compA, null)
            }
            parents[idx] = extractParentSurfaces(card)
        }
        exactName = exactN
        exactAlias = exactA
        compactName = compN
        compactAlias = compA
        tokenInverted = invTok
        parentLinks = parents
    }

    fun resolve(
        proposal: VlmEntityProposal,
        visualScores: FloatArray? = null,
        ocrStrengths: Map<Int, Float>? = null,
        calibrator: VlmAtlasCalibrator? = null,
        enabled: Boolean = DEFAULT_VLM_GROUNDING_ENABLED,
        maxCandidates: Int = DEFAULT_MAX_CANDIDATES,
    ): VlmGroundResult {
        if (!enabled || proposal.isAbstained) {
            return VlmGroundResult(
                candidates = emptyList(),
                mentionedCandidates = emptyList(),
                proposal = proposal,
                enabled = enabled,
                accepted = false,
                calibratedProb = 0f,
            )
        }

        val normFranchise = normalizeSurface(proposal.franchise)
        val depCands = lookupSurface(proposal.depicted, "depicted", proposal.kind, normFranchise, visualScores, ocrStrengths)
        val franCands = lookupSurface(proposal.franchise, "franchise", "work", "", visualScores, ocrStrengths)
        val mentCands = lookupSurface(proposal.mentioned, "mentioned", "none", "", visualScores, ocrStrengths)

        val merged = mergeCandidates(depCands, franCands, maxCandidates)
        val top = merged.firstOrNull()
        val prob = if (calibrator != null && top != null) {
            val feats = VlmAtlasCalibrator.extractFeatures(proposal, top, visualScores, ocrStrengths)
            calibrator.predictProba(feats)
        } else {
            0f
        }
        val acc = if (calibrator != null && top != null) {
            val feats = VlmAtlasCalibrator.extractFeatures(proposal, top, visualScores, ocrStrengths)
            calibrator.isAccepted(feats)
        } else {
            false
        }

        return VlmGroundResult(
            candidates = merged,
            mentionedCandidates = mentCands.take(3),
            proposal = proposal,
            enabled = true,
            accepted = acc,
            calibratedProb = prob,
        )
    }

    private fun indexSurface(
        idx: Int,
        surface: String,
        exactMap: MutableMap<String, MutableList<Int>>,
        compMap: MutableMap<String, MutableList<Int>>,
        tokMap: MutableMap<String, MutableList<Int>>?,
    ) {
        val norm = normalizeSurface(surface)
        if (norm.isEmpty()) return
        exactMap.getOrPut(norm) { ArrayList(2) }.add(idx)
        val comp = compactSurface(norm)
        if (comp.length >= MIN_COMPACT_LEN) {
            compMap.getOrPut(comp) { ArrayList(2) }.add(idx)
        }
        if (tokMap != null) {
            val toks = norm.split(' ').filter { it.length >= MIN_INDEX_TOKEN_LEN && it !in COMMON_STOPWORDS }
            for (tok in toks.toSet()) {
                val list = tokMap.getOrPut(tok) { ArrayList(4) }
                if (list.size < MAX_POSTING_LIST) list.add(idx)
            }
        }
    }

    private fun extractParentSurfaces(card: AtlasCard): Set<String> {
        val out = HashSet<String>()
        for (rel in card.relations) {
            val tn = normalizeSurface(rel.targetName)
            if (tn.isNotEmpty()) out.add(tn)
            val tid = canonicalQid(rel.target)
            if (tid.isNotEmpty()) out.add(tid)
        }
        for (b in card.basedOn) {
            val bn = normalizeSurface(b)
            if (bn.isNotEmpty()) out.add(bn)
        }
        return out
    }

    private fun lookupSurface(
        rawSurface: String,
        source: String,
        vlmKind: String,
        normFranchise: String,
        visualScores: FloatArray?,
        ocrStrengths: Map<Int, Float>?,
    ): List<VlmGroundedCandidate> {
        val norm = normalizeSurface(rawSurface)
        if (norm.isEmpty()) return emptyList()
        val hits = collectSurfaceMatches(norm)
        if (hits.isEmpty()) return emptyList()

        val commonFlag = if (isCommonWordSurface(norm)) 1f else 0f
        val scored = ArrayList<VlmGroundedCandidate>(hits.size)
        for ((idx, tier) in hits) {
            val card = cards[idx]
            val km = kindCompatibility(vlmKind, card.kind)
            val fa = computeFranchiseAgreement(idx, card, normFranchise)
            val sl = sitelinks[idx]
            val slBoost = (ln(1.0 + max(0, sl).toDouble()) / 14.0).toFloat()
            val visBoost = visualBoost(visualScores, idx)
            val ocrBoost = if (ocrStrengths != null) 0.25f * (ocrStrengths[idx] ?: 0f) else 0f
            val rankScore = tier * 2.0f + 0.45f * km + 0.55f * fa + slBoost + visBoost + ocrBoost
            scored.add(
                VlmGroundedCandidate(
                    cardIndex = idx,
                    card = card,
                    source = source,
                    matchTier = tier,
                    kindMatch = km,
                    franchiseAgree = fa,
                    isCommonWord = commonFlag,
                    sitelinks = sl,
                    rankScore = rankScore,
                ),
            )
        }
        scored.sortWith(compareByDescending<VlmGroundedCandidate> { it.rankScore }.thenByDescending { it.sitelinks }.thenBy { it.cardIndex })
        return scored.take(MAX_PER_SURFACE)
    }

    private fun collectSurfaceMatches(norm: String): Map<Int, Float> {
        val hits = LinkedHashMap<Int, Float>()
        addHits(hits, exactName[norm], TIER_EXACT_NAME)
        addHits(hits, exactAlias[norm], TIER_EXACT_ALIAS)

        val stripped = stripLeadingArticle(norm)
        if (stripped != norm && stripped.length >= 2) {
            addHits(hits, exactName[stripped], TIER_ARTICLE_STRIPPED)
            addHits(hits, exactAlias[stripped], TIER_COMPACT_ALIAS)
        }

        val comp = compactSurface(norm)
        if (comp.length >= MIN_COMPACT_LEN) {
            addHits(hits, compactName[comp], TIER_COMPACT_NAME)
            addHits(hits, compactAlias[comp], TIER_COMPACT_ALIAS)
        }

        if (hits.isEmpty()) {
            collectTokenOverlapHits(norm, hits)
        }
        return hits
    }

    private fun collectTokenOverlapHits(norm: String, hits: MutableMap<Int, Float>) {
        val qTokens = norm.split(' ').filter { it.length >= MIN_INDEX_TOKEN_LEN && it !in COMMON_STOPWORDS }.toSet()
        if (qTokens.isEmpty()) return
        val counts = HashMap<Int, Int>()
        for (tok in qTokens) {
            val posting = tokenInverted[tok] ?: continue
            for (idx in posting) {
                counts[idx] = (counts[idx] ?: 0) + 1
            }
        }
        for ((idx, shared) in counts) {
            val cTokens = normalizeSurface(cards[idx].name)
                .split(' ')
                .filter { it.length >= MIN_INDEX_TOKEN_LEN && it !in COMMON_STOPWORDS }
                .toSet()
            if (cTokens.isEmpty()) continue
            val union = (qTokens + cTokens).size
            val jacc = shared.toFloat() / union.toFloat()
            val minCover = shared.toFloat() / minOf(qTokens.size, cTokens.size).toFloat()
            if (jacc >= MIN_TOKEN_JACCARD || (minCover >= 1f && shared >= 2)) {
                val tier = (TIER_TOKEN_BASE + 0.15f * jacc).coerceAtMost(TIER_TOKEN_CAP)
                val prev = hits[idx]
                if (prev == null || tier > prev) hits[idx] = tier
            }
        }
    }

    private fun computeFranchiseAgreement(idx: Int, card: AtlasCard, normFranchise: String): Float {
        if (normFranchise.isEmpty()) return 0f
        if (normalizeSurface(card.name) == normFranchise) return 1f
        val parents = parentLinks[idx]
        if (normFranchise in parents) return 1f
        if (card.summary.isNotEmpty() && normFranchise in normalizeSurface(card.summary)) return 0.7f
        return 0f
    }

    private fun mergeCandidates(
        depCands: List<VlmGroundedCandidate>,
        franCands: List<VlmGroundedCandidate>,
        maxCandidates: Int,
    ): List<VlmGroundedCandidate> {
        val ordered = ArrayList<VlmGroundedCandidate>(depCands.size + franCands.size)
        if (depCands.isNotEmpty()) ordered.add(depCands[0])
        if (franCands.isNotEmpty()) ordered.add(franCands[0])
        for (i in 1 until depCands.size) ordered.add(depCands[i])
        for (i in 1 until franCands.size) ordered.add(franCands[i])

        val out = ArrayList<VlmGroundedCandidate>(maxCandidates)
        val seen = HashSet<Int>()
        for (cand in ordered) {
            if (seen.add(cand.cardIndex)) {
                out.add(cand)
                if (out.size >= maxCandidates) break
            }
        }
        return out
    }

    private fun visualBoost(visualScores: FloatArray?, idx: Int): Float {
        if (visualScores == null || idx !in visualScores.indices) return 0f
        val clamped = visualScores[idx].coerceIn(-0.5f, 1.5f)
        return 0.60f * clamped
    }

    private fun addHits(target: MutableMap<Int, Float>, indices: List<Int>?, tier: Float) {
        if (indices == null) return
        for (idx in indices) {
            val prev = target[idx]
            if (prev == null || tier > prev) target[idx] = tier
        }
    }

    companion object {
        const val DEFAULT_VLM_GROUNDING_ENABLED: Boolean = false
        private const val DEFAULT_MAX_CANDIDATES: Int = 10
        private const val MAX_PER_SURFACE: Int = 15
        private const val MAX_POSTING_LIST: Int = 250
        private const val MIN_COMPACT_LEN: Int = 5
        private const val MIN_INDEX_TOKEN_LEN: Int = 3
        private const val MIN_TOKEN_JACCARD: Float = 0.60f

        private const val TIER_EXACT_NAME: Float = 1.00f
        private const val TIER_EXACT_ALIAS: Float = 0.92f
        private const val TIER_ARTICLE_STRIPPED: Float = 0.90f
        private const val TIER_COMPACT_NAME: Float = 0.88f
        private const val TIER_COMPACT_ALIAS: Float = 0.82f
        private const val TIER_TOKEN_BASE: Float = 0.55f
        private const val TIER_TOKEN_CAP: Float = 0.72f

        private val NON_ALNUM_REGEX = Regex("[^a-z0-9]+")
        private val DIACRITICS_REGEX = Regex("\\p{InCombiningDiacriticalMarks}+")
        private val FIELD_HEADER_REGEX = Regex(
            "(?i)(DEPICTED|DEPICT|FRANCHISE|KIND|MENTIONED|CONFIDENCE|SUBJECTS|SOURCE_TITLE|SOURCE_TYPE)\\s*[:\\-]\\s*",
        )
        private val GENERIC_DESCRIPTOR_REGEX = Regex(
            "(?i)^(?:a|an|the|two|three|some|several|young|old|angry|happy|sad|smiling|crying|black|white|red|blue|brown|orange|gray|grey|little|big|small|cute|funny|random|unknown|unidentified|generic|ordinary|person|man|woman|boy|girl|kid|child|baby|guy|lady|dude|couple|people|crowd|cat|kitten|dog|puppy|bird|animal|pet|car|truck|house|room|street|food|drink|meme|screenshot|photo|picture|image|text|tweet|post|chat|cartoon|anime)\\b.*$",
        )

        private val NULL_MARKERS = setOf(
            "", "none", "n/a", "na", "null", "nil", "unknown", "unidentified", "not applicable",
            "none visible", "no", "not sure", "unsure", "other", "generic", "unnamed", "various",
            "nothing", "nobody",
        )

        private val VALID_KINDS = setOf(
            "person", "character", "work", "brand", "meme_format", "format", "none",
        )

        private val NON_ENTITY_KINDS = setOf(
            "animal", "pet", "food", "drink", "object", "plant", "nature", "place", "scene",
            "building", "sport", "activity", "concept", "clothing", "weapon", "tool",
            "celestial_object", "vehicle", "emotion", "genre", "art", "meme_text",
        )

        private val GENERIC_DESCRIPTOR_NOUNS = setOf(
            "alien", "alligator", "animal", "baby", "bear", "bird", "boat", "boy", "building",
            "burger", "cake", "car", "cat", "character", "chicken", "child", "clown", "coffee",
            "couple", "cow", "crocodile", "crowd", "deer", "dinosaur", "doctor", "dog", "doll",
            "dragon", "duck", "elephant", "face", "family", "fish", "food", "fox", "frog",
            "ghost", "girl", "goat", "group", "guy", "horse", "house", "human", "kid", "king",
            "kitten", "knight", "landscape", "lion", "logo", "man", "meme", "monkey", "monster",
            "moon", "mouse", "movie", "nature", "ninja", "nurse", "object", "owl", "panda",
            "parrot", "penguin", "people", "person", "pet", "photo", "picture", "pig", "pirate",
            "pizza", "plane", "plant", "politician", "puppy", "queen", "rabbit", "rat", "robot",
            "scene", "screenshot", "seal", "shark", "sheep", "ship", "show", "sign", "skeleton",
            "skull", "snake", "soldier", "spider", "squirrel", "star", "statue", "student", "sun",
            "swan", "teacher", "template", "text", "tiger", "toddler", "toy", "train", "tree",
            "truck", "turtle", "tweet", "whale", "wizard", "wolf", "woman", "worker", "zombie",
        )

        private val COMMON_STOPWORDS = setOf(
            "the", "and", "for", "with", "from", "that", "this", "have", "your", "you", "are",
            "was", "were", "not", "but", "all", "one", "two", "out", "about", "into", "over",
            "after", "under", "what", "when", "where", "who", "why", "how", "can", "will", "just",
            "more", "some", "very", "like", "time", "life", "man", "men", "woman", "women", "boy",
            "girl", "dog", "cat", "car", "day", "night", "love", "hate", "home", "world", "meme",
            "new", "old", "big", "bad", "good", "best", "real", "true", "fake", "free", "fast",
            "high", "last", "long", "lost", "here", "back", "down", "yes", "only", "much", "most",
        )

        fun normalizeSurface(text: String?): String {
            if (text.isNullOrBlank()) return ""
            val nfkd = Normalizer.normalize(text, Normalizer.Form.NFKD)
            val ascii = DIACRITICS_REGEX.replace(nfkd, "").lowercase()
            return NON_ALNUM_REGEX.replace(ascii, " ").trim()
        }

        fun compactSurface(norm: String): String = norm.replace(" ", "")

        fun stripLeadingArticle(norm: String): String = when {
            norm.startsWith("the ") -> norm.removePrefix("the ").trim()
            norm.startsWith("a ") -> norm.removePrefix("a ").trim()
            norm.startsWith("an ") -> norm.removePrefix("an ").trim()
            else -> norm
        }

        fun isCommonWordSurface(norm: String): Boolean {
            if (norm.isEmpty()) return true
            val toks = norm.split(' ').filter { it.isNotEmpty() }
            if (toks.size == 1 && (toks[0].length <= 3 || toks[0] in COMMON_STOPWORDS)) return true
            if (toks.size == 2 && toks[0] in setOf("the", "a", "an") && toks[1] in COMMON_STOPWORDS) return true
            return false
        }

        fun confidenceScore(confidence: String): Float = when (confidence.lowercase().trim()) {
            "high" -> 1.0f
            "medium" -> 0.55f
            "low" -> 0.20f
            else -> 0.0f
        }

        fun kindCompatibility(vlmKind: String, cardKind: String): Float {
            val vk = vlmKind.lowercase().trim()
            val ck = cardKind.lowercase().trim()
            if (vk.isEmpty() || vk == "none" || ck.isEmpty()) return 0.5f
            val normVk = if (vk == "meme_format") "format" else vk
            if (normVk == ck) return 1.0f
            val compatible = (normVk == "person" && ck == "character") ||
                (normVk == "character" && ck == "person") ||
                (normVk == "work" && ck == "brand") ||
                (normVk == "brand" && ck == "work") ||
                (normVk == "format" && ck == "work")
            return if (compatible) 0.5f else 0.0f
        }

        fun parseResponse(
            raw: String,
            depictedMeanLogprob: Float? = null,
            depictedMinLogprob: Float? = null,
            franchiseMeanLogprob: Float? = null,
        ): VlmEntityProposal {
            val fields = extractRawFields(raw)
            val rawKind = normalizeSurface(fields["KIND"] ?: fields["SOURCE_TYPE"]).replace(' ', '_')
            val franchise = cleanEntityValue(fields["FRANCHISE"] ?: fields["SOURCE_TITLE"])
            val depicted = if (franchise.isEmpty() && rawKind in NON_ENTITY_KINDS) {
                ""
            } else {
                cleanEntityValue(fields["DEPICTED"] ?: fields["DEPICT"] ?: fields["SUBJECTS"])
            }
            val mentioned = cleanEntityValue(fields["MENTIONED"])
            val kind = if (depicted.isEmpty() && franchise.isEmpty()) "none" else cleanKind(rawKind)
            val conf = cleanConfidence(fields["CONFIDENCE"], depicted, franchise)
            return VlmEntityProposal(
                depicted = depicted,
                franchise = franchise,
                kind = kind,
                mentioned = mentioned,
                confidence = conf,
                depictedMeanLogprob = depictedMeanLogprob,
                depictedMinLogprob = depictedMinLogprob,
                franchiseMeanLogprob = franchiseMeanLogprob,
                rawText = raw,
            )
        }

        private fun extractRawFields(raw: String): Map<String, String> {
            val out = HashMap<String, String>()
            val matches = FIELD_HEADER_REGEX.findAll(raw).toList()
            for (i in matches.indices) {
                val m = matches[i]
                val key = m.groupValues[1].uppercase()
                val start = m.range.last + 1
                val end = if (i + 1 < matches.size) matches[i + 1].range.first else raw.length
                val value = raw.substring(start, end).lineSequence().firstOrNull()?.trim().orEmpty()
                if (key !in out && value.isNotEmpty()) out[key] = value
            }
            return out
        }

        private fun cleanEntityValue(raw: String?): String {
            if (raw.isNullOrBlank()) return ""
            var v = raw.trim().trim('"', '\'', '`', '*', '[', ']', '(', ')').trim()
            if (',' in v) v = v.substringBefore(',').trim()
            if (';' in v) v = v.substringBefore(';').trim()
            val norm = normalizeSurface(v)
            if (norm.isEmpty() || norm in NULL_MARKERS || norm.length > 80) return ""
            if (isGenericDescriptor(v, norm)) return ""
            return v
        }

        private fun isGenericDescriptor(raw: String, norm: String): Boolean {
            val toks = norm.split(' ').filter { it.isNotEmpty() }
            if (toks.isEmpty() || toks.size > 8) return true
            if (norm in GENERIC_DESCRIPTOR_NOUNS) return true
            if (toks.size == 1 && toks[0] in COMMON_STOPWORDS) return true
            if (toks.size >= 2 && toks[0] in setOf("a", "an", "some", "several", "two", "three", "four", "five", "many")) {
                return GENERIC_DESCRIPTOR_REGEX.matches(raw.trim()) || toks.size >= 4
            }
            val trimmed = raw.trim()
            val startsLower = trimmed.isNotEmpty() && trimmed[0].isLowerCase()
            if (startsLower && toks.size in 2..3 && toks.last() in GENERIC_DESCRIPTOR_NOUNS) {
                return GENERIC_DESCRIPTOR_REGEX.matches(trimmed)
            }
            return false
        }

        private fun cleanKind(raw: String?): String {
            val k = normalizeSurface(raw).replace(' ', '_')
            return when {
                k in VALID_KINDS -> if (k == "format") "meme_format" else k
                k == "movie" || k == "tv" || k == "show" || k == "game" || k == "anime" -> "work"
                else -> "none"
            }
        }

        private fun cleanConfidence(raw: String?, depicted: String, franchise: String): String {
            if (depicted.isEmpty() && franchise.isEmpty()) return "none"
            val c = normalizeSurface(raw)
            return when {
                c.startsWith("high") -> "high"
                c.startsWith("med") -> "medium"
                c.startsWith("low") -> "low"
                else -> "low"
            }
        }

        private fun canonicalQid(raw: String): String {
            val s = raw.trim()
            return if (s.startsWith("wikidata:")) s.substringAfter("wikidata:") else s
        }
    }
}
