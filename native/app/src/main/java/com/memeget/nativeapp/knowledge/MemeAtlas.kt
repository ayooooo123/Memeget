package com.memeget.nativeapp.knowledge

import android.content.Context
import com.memeget.nativeapp.LocalKnowledge
import com.memeget.nativeapp.Tag
import com.memeget.nativeapp.data.TagMerge
import org.json.JSONArray
import org.json.JSONObject

/** One offline encyclopedia entry (Wikidata, CC0) for a meme format, person, character, work, brand or event. */
internal data class AtlasRelation(
    val type: String,
    val target: String,
    val targetName: String,
)

internal data class AtlasRealm(
    val id: String,
    val name: String,
    val aliases: List<String>,
    val parents: List<String>,
    val terms: List<String>,
)

internal data class AtlasCard(
    val id: String,
    val name: String,
    val aliases: List<String>,
    val kind: String,
    val year: Int?,
    val summary: String,
    val basedOn: List<String>,
    val realms: List<String> = emptyList(),
    val relations: List<AtlasRelation> = emptyList(),
    val realmLabels: List<String> = emptyList(),
)

/**
 * The Meme Atlas: world meme knowledge cards shipped in `knowledge/meme_atlas_cards.json`, looked up by a meme's
 * trusted tag labels to ground the on-device describer and to add search terms.
 */
internal class MemeAtlas private constructor(
    val cards: List<AtlasCard>,
    private val realms: Map<String, AtlasRealm> = emptyMap(),
) {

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

    /** Direct realms for [card] plus parent realms, breadth-first and capped at [MAX_REALM_DEPTH] parent hops. */
    fun realmsFor(card: AtlasCard, maxDepth: Int = MAX_REALM_DEPTH): List<AtlasRealm> =
        expandRealms(realms, card.realms, maxDepth)

    /** Search terms derived from a card's realms, parent realms and typed relation targets. */
    fun contextTerms(card: AtlasCard): List<String> {
        val out = LinkedHashSet<String>()
        fun addWords(text: String) {
            for (word in text.lowercase().split(WHITESPACE)) {
                if (word.isNotBlank()) out.add(word)
            }
        }
        for (realm in realmsFor(card)) {
            addWords(realm.name)
            for (alias in realm.aliases.take(3)) addWords(alias)
            for (term in realm.terms.take(6)) addWords(term)
        }
        for (relation in card.relations.take(MAX_RELATION_LINKS)) addWords(relation.targetName)
        return out.toList()
    }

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
        private const val VERSION = 2
        private const val MIN_ALIAS_LENGTH = 4
        /** The score IndexCoordinator already requires of open-vocabulary hints before showing them to the describer. */
        const val TRUSTED_SCORE = 0.74f
        private val TRUSTED_SOURCES = setOf("manual", "ocr", "entity_pack")
        private val UNTRUSTED_SOURCES = setOf("cloud", "propagated")
        private const val SUMMARY_CHARS = 160
        private const val MAX_ALIASES = 3
        private const val MAX_REALM_DEPTH = 2
        private const val MAX_REALM_LINKS = 6
        private const val MAX_REALM_NAMES = 4
        private const val MAX_RELATION_LINKS = 8
        private const val BLOCK_CHARS = 600
        private val WHITESPACE = Regex("\\s+")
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
            val version = root.optInt("version", -1)
            require(version == 1 || version == VERSION) { "Unsupported meme atlas version" }
            val array = when (version) {
                1 -> root.optJSONArray("cards")
                else -> root.optJSONArray("entities") ?: root.optJSONArray("cards")
            } ?: JSONArray()
            val realms = parseRealms(root.optJSONObject("realms"))
            val cards = (0 until array.length()).mapNotNull { i ->
                val json = array.optJSONObject(i) ?: return@mapNotNull null
                val name = json.optString("name").trim()
                if (name.isEmpty()) return@mapNotNull null
                val directRealms = strings(json.optJSONArray("realms"))
                AtlasCard(
                    id = json.optString("id"),
                    name = name,
                    aliases = strings(json.optJSONArray("aliases")),
                    kind = json.optString("kind", "other"),
                    year = (json.opt("year") as? Number)?.toInt(),
                    summary = json.optString("summary").trim(),
                    basedOn = strings(json.optJSONArray("basedOn")),
                    realms = directRealms,
                    relations = relations(json.optJSONArray("relations")),
                    realmLabels = expandRealms(realms, directRealms, MAX_REALM_DEPTH).map { it.name },
                )
            }
            return MemeAtlas(cards, realms)
        }

        private fun relations(array: JSONArray?): List<AtlasRelation> {
            if (array == null) return emptyList()
            return (0 until array.length()).mapNotNull { i ->
                val json = array.optJSONObject(i) ?: return@mapNotNull null
                val type = json.optString("type").trim()
                val target = json.optString("target").trim()
                if (type.isEmpty() || target.isEmpty()) return@mapNotNull null
                AtlasRelation(type, target, json.optString("target_name").trim())
            }
        }

        private fun expandRealms(
            realms: Map<String, AtlasRealm>,
            direct: List<String>,
            maxDepth: Int,
        ): List<AtlasRealm> {
            val out = LinkedHashMap<String, AtlasRealm>()
            fun visit(id: String, depth: Int) {
                if (out.size >= MAX_REALM_LINKS || out.containsKey(id)) return
                val realm = realms[id] ?: return
                out[id] = realm
                if (depth >= maxDepth) return
                for (parent in realm.parents) visit(parent, depth + 1)
            }
            for (id in direct) visit(id, 0)
            return out.values.toList()
        }

        private fun parseRealms(obj: JSONObject?): Map<String, AtlasRealm> {
            if (obj == null) return emptyMap()
            val out = LinkedHashMap<String, AtlasRealm>()
            val keys = obj.keys()
            while (keys.hasNext()) {
                val id = keys.next()
                val json = obj.optJSONObject(id) ?: continue
                val name = json.optString("name").trim().ifEmpty { id }
                out[id] = AtlasRealm(
                    id = id,
                    name = name,
                    aliases = strings(json.optJSONArray("aliases")),
                    parents = strings(json.optJSONArray("parents")),
                    terms = strings(json.optJSONArray("terms")),
                )
            }
            return out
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
                    val realmNames = card.realmLabels.take(MAX_REALM_NAMES)
                    if (realmNames.isNotEmpty()) append("; realms: ").append(realmNames.joinToString(", "))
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
