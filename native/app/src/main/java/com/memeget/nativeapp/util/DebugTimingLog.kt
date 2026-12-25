package com.memeget.nativeapp.util

import android.util.Log
import com.memeget.nativeapp.BuildConfig
import com.memeget.nativeapp.editor.CaptionCacheOutcome

internal enum class SearchPassKind(val wireName: String) {
    LEXICAL("lexical"),
    HYBRID("hybrid"),
}

internal enum class ShareMediaKind(val wireName: String) {
    IMAGE("image"),
    VIDEO("video"),
}

/**
 * Debug-only timing telemetry for reply-flow profiling (search, caption open, share export).
 *
 * Privacy contract enforced by type signature:
 * - Emits only when [BuildConfig.DEBUG] is true.
 * - Accepts only numeric durations/counts and closed enum tokens — never query text,
 *   meme text, OCR content, URIs, or filenames.
 */
internal object DebugTimingLog {
    const val TAG = "MemegetTiming"

    fun formatSearch(
        pass: SearchPassKind,
        totalMs: Long,
        debounceMs: Long = 0L,
        embedMs: Long = 0L,
        queryMs: Long = 0L,
        cachedVec: Boolean = false,
        hits: Int = 0,
    ): String = "event=search_${pass.wireName} total_ms=${totalMs.coerceAtLeast(0L)} " +
        "debounce_ms=${debounceMs.coerceAtLeast(0L)} embed_ms=${embedMs.coerceAtLeast(0L)} " +
        "query_ms=${queryMs.coerceAtLeast(0L)} cached_vec=${if (cachedVec) 1 else 0} " +
        "hits=${hits.coerceAtLeast(0)}"

    fun formatCaptionOpen(
        totalMs: Long,
        cacheLookupMs: Long,
        ocrMs: Long,
        groupMs: Long,
        cache: CaptionCacheOutcome,
        slots: Int,
    ): String = "event=caption_open total_ms=${totalMs.coerceAtLeast(0L)} " +
        "cache_lookup_ms=${cacheLookupMs.coerceAtLeast(0L)} ocr_ms=${ocrMs.coerceAtLeast(0L)} " +
        "group_ms=${groupMs.coerceAtLeast(0L)} cache=${cache.wireName} " +
        "slots=${slots.coerceAtLeast(0)}"

    fun formatShareExport(
        totalMs: Long,
        renderMs: Long,
        launchMs: Long,
        kind: ShareMediaKind,
        ok: Boolean,
    ): String = "event=share_export total_ms=${totalMs.coerceAtLeast(0L)} " +
        "render_ms=${renderMs.coerceAtLeast(0L)} launch_ms=${launchMs.coerceAtLeast(0L)} " +
        "kind=${kind.wireName} ok=${if (ok) 1 else 0}"

    fun emit(
        line: String,
        enabled: Boolean = BuildConfig.DEBUG,
        sink: (String, String) -> Unit = { tag, msg -> Log.i(tag, msg) },
    ) {
        if (!enabled) return
        sink(TAG, line)
    }

    fun logSearch(
        pass: SearchPassKind,
        totalMs: Long,
        debounceMs: Long = 0L,
        embedMs: Long = 0L,
        queryMs: Long = 0L,
        cachedVec: Boolean = false,
        hits: Int = 0,
    ) {
        if (!BuildConfig.DEBUG) return
        emit(formatSearch(pass, totalMs, debounceMs, embedMs, queryMs, cachedVec, hits))
    }

    fun logCaptionOpen(
        totalMs: Long,
        cacheLookupMs: Long,
        ocrMs: Long,
        groupMs: Long,
        cache: CaptionCacheOutcome,
        slots: Int,
    ) {
        if (!BuildConfig.DEBUG) return
        emit(formatCaptionOpen(totalMs, cacheLookupMs, ocrMs, groupMs, cache, slots))
    }

    fun logShareExport(
        totalMs: Long,
        renderMs: Long,
        launchMs: Long,
        kind: ShareMediaKind,
        ok: Boolean,
    ) {
        if (!BuildConfig.DEBUG) return
        emit(formatShareExport(totalMs, renderMs, launchMs, kind, ok))
    }
}
