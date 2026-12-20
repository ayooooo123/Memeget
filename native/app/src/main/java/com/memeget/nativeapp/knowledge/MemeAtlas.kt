package com.memeget.nativeapp.knowledge

import android.content.Context
import com.memeget.nativeapp.LocalKnowledge
import com.memeget.nativeapp.Tag
import com.memeget.nativeapp.data.TagMerge
import org.json.JSONArray
import org.json.JSONObject

/** One offline encyclopedia entry (Wikidata, CC0) for a meme format, person, character, work, brand or event. */
internal data class AtlasCard(
    val id: String,
    val name: String,
    val aliases: List<String>,
    val kind: String,
    val year: Int?,
    val summary: String,
    val basedOn: List<String>,
)

/**
 * The Meme Atlas: world meme knowledge cards shipped in `knowledge/meme_atlas_cards.json`, looked up by a meme's
 * trusted tag labels to ground the on-device describer and to add search terms.
 */
internal class MemeAtlas private constructor(val cards: List<AtlasCard>) {

    /** Normalized name or alias -> card. A card's own name beats another card's alias; shared or short aliases are skipped. */
    private val bySurface: Map<String, AtlasCard> = buildMap {
        for (card in cards) getOrPut(TagMerge.normalizeTagLabel(card.name)) { card }
        val aliasOwners = HashMap<String, LinkedHashSet<AtlasCard>>()
        for (card in cards) for (alias in card.aliases) {
            val surface = TagMerge.normalizeTagLabel(alias)
            if (surface.length >= MIN_ALIAS_LENGTH) aliasOwners.getOrPut(surface) { LinkedHashSet() } += card
        }
        for ((surface, owners) in aliasOwners) if (owners.size == 1) getOrPut(surface) { owners.first() }
    }

    fun cardFor(label: String): AtlasCard? = bySurface[TagMerge.normalizeTagLabel(label)]

    /** Cards for the tags trusted to name an identity, strongest tag first, each card once. */
    fun cardsFor(tags: List<Tag>, limit: Int = 3): List<AtlasCard> {
        if (limit <= 0) return emptyList()
        val out = LinkedHashSet<AtlasCard>()
        for (tag in tags.filter { trustedForIdentity(it) }.sortedByDescending { it.score }) {
            cardFor(tag.label)?.let(out::add)
            if (out.size >= limit) break
        }
        return out.toList()
    }

    companion object {
        const val ASSET = "knowledge/meme_atlas_cards.json"
        private const val FORMAT = "memeget-atlas-cards"
        private const val VERSION = 1
        private const val MIN_ALIAS_LENGTH = 4
        /** The score IndexCoordinator already requires of open-vocabulary hints before showing them to the describer. */
        const val TRUSTED_SCORE = 0.74f
        private val TRUSTED_SOURCES = setOf("manual", "ocr", "entity_pack")
        private val UNTRUSTED_SOURCES = setOf("cloud", "propagated")
        private const val SUMMARY_CHARS = 160
        private const val MAX_ALIASES = 3
        private const val BLOCK_CHARS = 600
        const val GROUNDING_HEADER =
            "Reference facts (from an offline encyclopedia; use them only if the image matches, otherwise ignore them):"

        @Volatile private var cached: MemeAtlas? = null

        fun load(context: Context?): MemeAtlas? {
            cached?.let { return it }
            val app = context ?: return null
            return synchronized(this) {
                cached?.let { return@synchronized it }
                runCatching { app.assets.open(ASSET).use { loadFromStream(it).also { atlas -> cached = atlas } } }.getOrNull()
            }
        }

        fun loadFromStream(raw: java.io.InputStream): MemeAtlas {
            val root = JSONObject(raw.bufferedReader(Charsets.UTF_8).use { it.readText() })
            require(root.optString("format") == FORMAT) { "Invalid meme atlas format" }
            require(root.optInt("version", -1) == VERSION) { "Unsupported meme atlas version" }
            val array = root.getJSONArray("cards")
            val cards = (0 until array.length()).mapNotNull { i ->
                val json = array.optJSONObject(i) ?: return@mapNotNull null
                val name = json.optString("name").trim()
                if (name.isEmpty()) return@mapNotNull null
                AtlasCard(
                    id = json.optString("id"),
                    name = name,
                    aliases = strings(json.optJSONArray("aliases")),
                    kind = json.optString("kind", "other"),
                    year = (json.opt("year") as? Number)?.toInt(),
                    summary = json.optString("summary").trim(),
                    basedOn = strings(json.optJSONArray("basedOn")),
                )
            }
            return MemeAtlas(cards)
        }

        private fun strings(array: JSONArray?): List<String> =
            if (array == null) emptyList()
            else (0 until array.length()).mapNotNull { (array.opt(it) as? String)?.trim()?.takeIf(String::isNotEmpty) }

        /** Mirrors VisionText.grounding's filters, plus the identity bar: a reliable source or a confident score. */
        fun trustedForIdentity(tag: Tag): Boolean {
            if (tag.confirmation == "rejected" || tag.source.lowercase() in UNTRUSTED_SOURCES) return false
            // Reaction facets ("crying", "office") describe the picture, not who or what it is.
            if (tag.category.trim().lowercase() in LocalKnowledge.REACTION_FACET_CATEGORIES) return false
            return tag.source.lowercase() in TRUSTED_SOURCES || tag.score >= TRUSTED_SCORE
        }

        /** The reference-facts lines for [cards], capped near [BLOCK_CHARS]; empty when there are no cards. */
        fun groundingBlock(cards: List<AtlasCard>): String {
            if (cards.isEmpty()) return ""
            val out = StringBuilder(GROUNDING_HEADER)
            var lines = 0
            for (card in cards) {
                val line = buildString {
                    append("\n- ").append(card.name).append(" (").append(card.kind)
                    card.year?.let { append(", ").append(it) }
                    append(')')
                    val summary = card.summary.take(SUMMARY_CHARS).trim()
                    if (summary.isNotEmpty()) append(": ").append(summary)
                    val aliases = card.aliases.filterNot { it.equals(card.name, ignoreCase = true) }.take(MAX_ALIASES)
                    if (aliases.isNotEmpty()) append("; also known as: ").append(aliases.joinToString(", "))
                }
                val room = BLOCK_CHARS - out.length
                if (line.length <= room) {
                    out.append(line)
                    lines++
                } else {
                    if (lines == 0 && room > 0) {
                        out.append(line.take(room))
                        lines++
                    }
                    break
                }
            }
            return if (lines == 0) "" else out.toString()
        }
    }
}
