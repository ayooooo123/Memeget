package com.memeget.nativeapp.data

import com.memeget.nativeapp.TextRegion
import org.json.JSONArray
import org.json.JSONObject

/**
 * Compact JSON codec for cached on-image [TextRegion] boxes persisted in `memes.ocr_regions_json`.
 *
 * Three-state contract:
 * - SQL `NULL` (or malformed JSON) -> `null`: OCR has not finished with proof (pending, legacy,
 *   imported without boxes, or OCR failed). Callers MUST NOT skip on-open OCR.
 * - SQL `"[]"` -> `emptyList()`: OCR finished cleanly and proved there are zero text regions.
 * - SQL `"[...]"` -> non-empty list: OCR finished cleanly and persisted exact upright `[0..1]` boxes.
 */
internal object OcrRegionCodec {
    private val REQUIRED_KEYS = listOf("t", "x", "y", "w", "h")

    fun serialize(regions: List<TextRegion>): String {
        val arr = JSONArray()
        for (region in regions) {
            if (!isValidRegion(region)) continue
            arr.put(
                JSONObject().apply {
                    put("t", region.text)
                    put("c", region.confidence.toDouble())
                    put("x", region.x.toDouble())
                    put("y", region.y.toDouble())
                    put("w", region.width.toDouble())
                    put("h", region.height.toDouble())
                }
            )
        }
        return arr.toString()
    }

    fun deserialize(raw: String?): List<TextRegion>? {
        val trimmed = raw?.trim().orEmpty()
        if (!trimmed.startsWith("[")) return null
        return runCatching {
            val arr = JSONArray(trimmed)
            val result = ArrayList<TextRegion>(arr.length())
            for (i in 0 until arr.length()) {
                val obj = arr.optJSONObject(i) ?: return@runCatching null
                if (REQUIRED_KEYS.any { !obj.has(it) || obj.isNull(it) }) {
                    return@runCatching null
                }
                if (obj.has("c") && obj.isNull("c")) {
                    return@runCatching null
                }
                val confidence = if (obj.has("c")) obj.getDouble("c").toFloat() else 1.0f
                val region = TextRegion(
                    text = obj.getString("t"),
                    confidence = confidence,
                    x = obj.getDouble("x").toFloat(),
                    y = obj.getDouble("y").toFloat(),
                    width = obj.getDouble("w").toFloat(),
                    height = obj.getDouble("h").toFloat(),
                )
                if (!isValidRegion(region)) return@runCatching null
                result += region
            }
            result
        }.getOrNull()
    }

    private fun isValidRegion(region: TextRegion): Boolean =
        region.text.isNotBlank() &&
            region.confidence.isFinite() &&
            region.x.isFinite() &&
            region.y.isFinite() &&
            region.width.isFinite() &&
            region.height.isFinite() &&
            region.x in 0f..1f &&
            region.y in 0f..1f &&
            region.width > 0f &&
            region.width <= 1f &&
            region.height > 0f &&
            region.height <= 1f
}
