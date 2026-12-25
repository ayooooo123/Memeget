package com.memeget.nativeapp.editor

import com.memeget.nativeapp.TextRegion
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min

/**
 * Pure-Kotlin helpers for turning raw OCR line boxes into clean, editable meme caption slots
 * and classifying sampled pixel neighborhoods (solid caption bar vs overlaid photo caption).
 */
internal object CaptionSlotGrouper {

    data class CaptionSlot(
        val label: String,
        val text: String,
        val rect: NormalizedRect,
        val lineCount: Int,
    )

    private val SITE_WATERMARK_REGEX = Regex(
        """\b(?:imgflip|mematic|ifunny|watermark)\b|\.(?:com|net)\b""",
        RegexOption.IGNORE_CASE,
    )
    private val CORNER_BRAND_WATERMARK_REGEX = Regex(
        """\b(?:podcasts|netflix|hbo)\b""",
        RegexOption.IGNORE_CASE,
    )

    /**
     * Filters tiny OCR noise and corner site watermarks, then merges adjacent stacked caption lines
     * into top-to-bottom editable caption slots.
     */
    fun group(regions: List<TextRegion>): List<CaptionSlot> {
        val valid = regions
            .filter { it.text.trim().isNotEmpty() && it.width > 0f && it.height > 0f }
        if (valid.isEmpty()) return emptyList()

        val maxHeight = valid.maxOf { it.height }
        val kept = valid.filterNot { isNoiseOrCornerWatermark(it, maxHeight) }
        if (kept.isEmpty()) return emptyList()

        val sorted = kept.sortedWith(compareBy<TextRegion>({ it.y }, { it.x }))
        val groups = mutableListOf<MutableList<TextRegion>>()
        for (region in sorted) {
            val target = groups.lastOrNull { shouldMergeIntoGroup(it, region) }
            if (target != null) {
                target.add(region)
            } else {
                groups.add(mutableListOf(region))
            }
        }

        return groups.mapIndexed { idx, lines ->
            val rect = unionRect(lines)
            val text = lines.joinToString("\n") { it.text.trim() }
            val label = slotLabel(rect, idx, groups.size)
            CaptionSlot(
                label = label,
                text = text,
                rect = rect,
                lineCount = lines.size,
            )
        }
    }

    /**
     * Normalizes `#AARRGGBB` or `#RRGGBB` strings to `#RRGGBB` so [ProjectCore.inferOriginalTextStyle]
     * always reads RGB channels rather than alpha bytes.
     */
    fun normalizeSampledHexColors(rawColors: List<String>): List<String> =
        rawColors.mapNotNull { raw ->
            val clean = raw.trim().removePrefix("#")
            when {
                clean.length == 8 -> "#${clean.substring(2, 8).uppercase()}"
                clean.length == 6 -> "#${clean.uppercase()}"
                else -> null
            }
        }

    /**
     * Returns true when sampled colors around a caption box come from a flat solid bar
     * (such as a white top caption strip or black demotivational border) rather than a photo.
     */
    fun isUniformSolidBackground(hexColors: List<String>): Boolean {
        val rgb = normalizeSampledHexColors(hexColors).mapNotNull(::parseRgb)
        if (rgb.size < 4) return false
        val reds = rgb.map { it.first }.sorted()
        val greens = rgb.map { it.second }.sorted()
        val blues = rgb.map { it.third }.sorted()
        val lo = rgb.size / 10
        val hi = (rgb.size - 1 - lo).coerceAtLeast(lo)
        val spread = max(reds[hi] - reds[lo], max(greens[hi] - greens[lo], blues[hi] - blues[lo]))
        val medR = reds[rgb.size / 2]
        val medG = greens[rgb.size / 2]
        val medB = blues[rgb.size / 2]
        val maxSat = max(medR, max(medG, medB)) - min(medR, min(medG, medB))
        val lum = (medR + medG + medB) / 3
        return spread <= 28 && maxSat <= 28 && (lum >= 210 || lum <= 35)
    }

    /** Default top or bottom Impact caption box for blank templates that have no OCR text. */
    fun defaultBlankCaptionRect(top: Boolean): NormalizedRect =
        if (top) {
            NormalizedRect(x = 0.06f, y = 0.04f, width = 0.88f, height = 0.14f)
        } else {
            NormalizedRect(x = 0.06f, y = 0.80f, width = 0.88f, height = 0.15f)
        }

    private fun isNoiseOrCornerWatermark(region: TextRegion, maxHeight: Float): Boolean {
        val trimmed = region.text.trim()
        if (trimmed.length <= 1) return true
        val right = region.x + region.width
        val bottom = region.y + region.height
        val inCorner = (region.x > 0.65f || right < 0.35f) && (region.y > 0.78f || bottom < 0.16f)
        val hasSiteWatermark = trimmed.startsWith("@") || SITE_WATERMARK_REGEX.containsMatchIn(trimmed)
        if (hasSiteWatermark && region.height < 0.09f) return true
        if (inCorner && region.height < 0.09f && CORNER_BRAND_WATERMARK_REGEX.containsMatchIn(trimmed)) {
            return true
        }
        return inCorner && region.height < 0.65f * maxHeight && region.height < 0.075f
    }

    private fun shouldMergeIntoGroup(group: List<TextRegion>, candidate: TextRegion): Boolean {
        val last = group.last()
        val avgH = group.map { it.height }.average().toFloat().coerceAtLeast(0.01f)
        val verticalGap = candidate.y - (last.y + last.height)
        val sameBand = verticalGap >= -0.35f * avgH && verticalGap <= 0.90f * avgH
        val similarHeight = candidate.height in (0.45f * avgH)..(2.1f * avgH)
        val gLeft = group.minOf { it.x }
        val gRight = group.maxOf { it.x + it.width }
        val cRight = candidate.x + candidate.width
        val horizOverlap = min(gRight, cRight) - max(gLeft, candidate.x)
        val nearHorizontally = horizOverlap > -0.12f || abs((gLeft + gRight) - (candidate.x + cRight)) < 0.35f
        return sameBand && similarHeight && nearHorizontally
    }

    private fun unionRect(lines: List<TextRegion>): NormalizedRect {
        val x0 = lines.minOf { it.x }.coerceIn(0f, 1f)
        val y0 = lines.minOf { it.y }.coerceIn(0f, 1f)
        val x1 = lines.maxOf { it.x + it.width }.coerceIn(x0, 1f)
        val y1 = lines.maxOf { it.y + it.height }.coerceIn(y0, 1f)
        return NormalizedRect(
            x = x0,
            y = y0,
            width = (x1 - x0).coerceAtLeast(0.02f),
            height = (y1 - y0).coerceAtLeast(0.02f),
        )
    }

    private fun slotLabel(rect: NormalizedRect, index: Int, total: Int): String {
        val cy = rect.y + rect.height / 2f
        return when {
            cy < 0.38f -> "Top caption"
            cy > 0.62f -> "Bottom caption"
            total == 1 -> "Caption"
            else -> "Caption ${index + 1}"
        }
    }

    private fun parseRgb(hex: String): Triple<Int, Int, Int>? {
        val clean = hex.trim().removePrefix("#")
        if (clean.length != 6) return null
        val r = clean.substring(0, 2).toIntOrNull(16) ?: return null
        val g = clean.substring(2, 4).toIntOrNull(16) ?: return null
        val b = clean.substring(4, 6).toIntOrNull(16) ?: return null
        return Triple(r, g, b)
    }
}
