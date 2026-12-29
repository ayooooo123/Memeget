package com.memeget.nativeapp

import com.memeget.nativeapp.ui.MemegetIcons
import androidx.compose.animation.core.Animatable
import androidx.compose.animation.core.spring
import androidx.compose.animation.core.tween
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.gestures.detectHorizontalDragGestures
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.BoxWithConstraints
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.key
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateListOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.saveable.listSaver
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.snapshots.SnapshotStateList
import androidx.compose.runtime.toMutableStateList
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.graphicsLayer
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.semantics.LiveRegionMode
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.semantics.clearAndSetSemantics
import androidx.compose.ui.semantics.liveRegion
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.compose.ui.window.Dialog
import androidx.compose.ui.window.DialogProperties
import coil.compose.AsyncImage
import coil.request.ImageRequest
import kotlinx.coroutines.launch
import kotlin.math.abs

internal data class ReviewCopy(val number: Int, val total: Int, val previousId: Long?)

/** Only report matching file hashes already available in this check. Never merge library entries. */
internal fun reviewCopies(memes: List<Meme>): Map<Long, ReviewCopy> {
    val totals = memes.groupingBy { it.contentHash }.eachCount()
    val previous = mutableMapOf<String, Long>()
    val copies = mutableMapOf<Long, ReviewCopy>()
    for (meme in memes) {
        val hash = meme.contentHash
        val total = totals.getValue(hash)
        if (hash.isBlank() || total < 2) continue
        val last = previous.put(hash, meme.id)
        val number = if (last == null) 1 else copies.getValue(last).number + 1
        copies[meme.id] = ReviewCopy(number, total, last)
    }
    return copies
}

internal data class ReviewTally(val yes: Int, val no: Int, val skipped: Int, val unavailable: Int) {
    val answered get() = yes + no
    val checked get() = answered + skipped
}

internal suspend fun restoreReviewQueue(
    ids: LongArray,
    load: suspend (LongArray) -> List<Meme>,
    currentIds: () -> LongArray?,
    publish: (List<Meme>) -> Unit,
) {
    val restored = load(ids)
    if (currentIds() === ids) publish(restored)
}

internal fun undoReview(memes: List<Meme>, history: MutableList<Pair<Long, Boolean?>>, index: Int): Boolean {
    val previous = memes.getOrNull(index - 1) ?: return false
    val answer = history.indexOfLast { it.first == previous.id }
    if (answer < 0) return false
    history.removeAt(answer)
    return true
}

/** A deleted card can still have an answer in the restored history, but can't be saved. */
internal fun reviewTally(ids: Set<Long>, history: List<Pair<Long, Boolean?>>): ReviewTally {
    var yes = 0
    var no = 0
    var skipped = 0
    var unavailable = 0
    for ((id, verdict) in history) {
        when {
            id !in ids -> unavailable++
            verdict == null -> skipped++
            verdict == true -> yes++
            else -> no++
        }
    }
    return ReviewTally(yes, no, skipped, unavailable)
}

/**
 * Check the tag on each entry independently. Only Save hands the answers to [onClose], in the
 * order given. A skip stays in the undo history but is never submitted as a negative answer.
 */
@Composable
internal fun FolderReview(
    label: String,
    memes: List<Meme>,
    /** The answers to save, oldest first: true if [label] fits the meme, false if it doesn't. */
    onClose: (answers: List<Pair<Meme, Boolean>>) -> Unit,
) {
    val scope = rememberCoroutineScope()
    // Answers given, newest last, by meme id: true = right, false = wrong, null = skipped. Saved, so turning the
    // phone mid-check keeps them.
    val history = rememberSaveable(saver = HistorySaver) { mutableStateListOf() }
    val byId = remember(memes) { memes.associateBy { it.id } }
    val copies = remember(memes) { reviewCopies(memes) }
    val tally = remember(memes, history.size) { reviewTally(byId.keys, history) }
    // The caller restores the queue in its original order, minus any missing files.
    var index by remember { mutableIntStateOf(tally.checked) }
    val current = memes.getOrNull(index)
    val offset = remember { Animatable(0f) }
    var busy by remember { mutableStateOf(false) }
    var showSummary by rememberSaveable { mutableStateOf(false) }
    var discard by rememberSaveable { mutableStateOf(false) }

    fun back() {
        when {
            current == null && tally.answered > 0 -> discard = true
            current == null || history.isEmpty() -> onClose(emptyList())
            else -> showSummary = !showSummary
        }
    }

    fun undo() {
        if (busy || !undoReview(memes, history, index)) return
        index--
        showSummary = false
    }

    Dialog(
        onDismissRequest = ::back,
        properties = DialogProperties(usePlatformDefaultWidth = false, dismissOnBackPress = true),
    ) {
        BoxWithConstraints(Modifier.fillMaxSize().background(MemegetColors.Background)) {
            if (showSummary || current == null) {
                ReviewSummary(
                    label = label,
                    tally = tally,
                    remaining = memes.size - tally.checked,
                    onSave = {
                        onClose(history.mapNotNull { (id, verdict) ->
                            if (verdict == null) null else byId[id]?.let { it to verdict }
                        })
                    },
                    onContinue = { showSummary = false },
                    onUndo = if (busy) null else ::undo,
                    onDiscard = { discard = true },
                )
                if (discard && tally.answered > 0) {
                    ConfirmationDialog(
                        title = "Discard answers?",
                        message = "None of your answers for “$label” will be saved.",
                        confirmText = "Discard",
                        isDanger = true,
                        onDismiss = { discard = false },
                        onConfirm = { onClose(emptyList()) },
                    )
                }
                return@BoxWithConstraints
            }

            val width = constraints.maxWidth.toFloat()
            var loaded by remember(current.id) { mutableStateOf<Boolean?>(null) }
            var attempt by remember(current.id) { mutableIntStateOf(0) }

            fun decide(verdict: Boolean?) {
                val cardUnavailable = busy || memes.getOrNull(index)?.id != current.id
                if (cardUnavailable || (verdict != null && loaded != true)) return
                busy = true
                // Count the decision before the animation so it survives a rotation or early finish.
                history += current.id to verdict
                scope.launch {
                    // The card leaves the way it was judged; a skip drops it straight away.
                    val target = when (verdict) { true -> width * 1.3f; false -> -width * 1.3f; null -> 0f }
                    try {
                        if (verdict != null) offset.animateTo(target, tween(180))
                    } finally {
                        index++
                        offset.snapTo(0f)
                        busy = false
                    }
                }
            }

            Column(Modifier.fillMaxSize().padding(horizontal = 16.dp, vertical = 12.dp)) {
                Row(verticalAlignment = Alignment.CenterVertically, modifier = Modifier.fillMaxWidth()) {
                    IconButton(onClick = ::back, modifier = Modifier.size(48.dp)) {
                        Icon(MemegetIcons.Close, contentDescription = "Finish tag check", tint = MemegetColors.TextPrimary)
                    }
                    Column(Modifier.weight(1f).padding(horizontal = 12.dp)) {
                        Text(
                            text = "${index + 1} of ${memes.size} · ${tally.answered} answered · ${tally.skipped} skipped",
                            color = MemegetColors.TextSecondary,
                            fontSize = 12.sp,
                        )
                        Text(
                            text = "Is this “$label”?",
                            color = MemegetColors.TextPrimary,
                            fontWeight = FontWeight.Bold,
                            fontSize = 18.sp,
                            maxLines = 2,
                            overflow = TextOverflow.Ellipsis,
                        )
                    }
                    IconButton(onClick = ::undo, enabled = !busy && index > 0, modifier = Modifier.size(48.dp)) {
                        Icon(MemegetIcons.Undo, contentDescription = "Undo last answer or skip")
                    }
                }
                copies[current.id]?.let { copy ->
                    val previous = copy.previousId?.let { id -> history.lastOrNull { it.first == id } }?.let { (_, verdict) ->
                        when (verdict) {
                            true -> "Yes"
                            false -> "No"
                            null -> "Skipped"
                        }
                    }
                    Text(
                        text = "Exact copy ${copy.number} of ${copy.total} in this check" +
                            if (previous == null) " · Check each separately" else " · Previous: $previous",
                        color = MemegetColors.Volt,
                        fontSize = 13.sp,
                        modifier = Modifier.semantics { liveRegion = LiveRegionMode.Polite },
                    )
                    Text(current.name, color = MemegetColors.TextSecondary, fontSize = 12.sp, maxLines = 1, overflow = TextOverflow.Ellipsis)
                }
                Spacer(Modifier.height(12.dp))

                Box(Modifier.weight(1f).fillMaxWidth(), contentAlignment = Alignment.Center) {
                    // Preload without exposing a second, non-interactive card to TalkBack.
                    memes.getOrNull(index + 1)?.let { next ->
                        key(next.id) {
                            ReviewCard(next, Modifier.clearAndSetSemantics { }.graphicsLayer { scaleX = 0.94f; scaleY = 0.94f; alpha = 0.6f })
                        }
                    }
                    key(current.id, attempt) {
                        ReviewCard(
                            current,
                            Modifier
                                .graphicsLayer {
                                    translationX = offset.value
                                    rotationZ = offset.value / width * 12f
                                }
                                .pointerInput(current.id, loaded) {
                                    if (loaded != true) return@pointerInput
                                    detectHorizontalDragGestures(
                                        onDragEnd = {
                                            when {
                                                offset.value > width * 0.28f -> decide(true)
                                                offset.value < -width * 0.28f -> decide(false)
                                                else -> scope.launch { offset.animateTo(0f, spring()) }
                                            }
                                        },
                                        onDragCancel = { scope.launch { offset.animateTo(0f, spring()) } },
                                    ) { change, dx ->
                                        change.consume()
                                        scope.launch { offset.snapTo(offset.value + dx) }
                                    }
                                },
                            onLoaded = { loaded = it },
                        )
                        if (loaded != true) {
                            Column(
                                modifier = Modifier.verticalScroll(rememberScrollState()).padding(8.dp),
                                horizontalAlignment = Alignment.CenterHorizontally,
                            ) {
                                Text(
                                    if (loaded == null) "Loading preview…" else "Can’t show ${current.name}. Retry or skip without changing its tag.",
                                    color = MemegetColors.TextPrimary,
                                    textAlign = TextAlign.Center,
                                    modifier = Modifier.semantics { liveRegion = LiveRegionMode.Polite },
                                )
                                if (loaded == false) {
                                    TextButton(
                                        onClick = { loaded = null; attempt++ },
                                        modifier = Modifier.heightIn(min = 48.dp),
                                    ) { Text("Retry preview") }
                                }
                            }
                        } else {
                            // Which way it's heading, stronger the further it goes.
                            val lean = (offset.value / (width * 0.28f)).coerceIn(-1f, 1f)
                            if (abs(lean) > 0.05f) {
                                Text(
                                    text = if (lean > 0) "✓ YES" else "✗ NOT “$label”",
                                    color = Color.White,
                                    fontWeight = FontWeight.Black,
                                    fontSize = 20.sp,
                                    modifier = Modifier
                                        .align(Alignment.TopCenter)
                                        .padding(top = 24.dp)
                                        .graphicsLayer { alpha = abs(lean) }
                                        .clip(RoundedCornerShape(12.dp))
                                        .background(if (lean > 0) MemegetColors.Success else MemegetColors.Danger)
                                        .padding(horizontal = 14.dp, vertical = 8.dp),
                                )
                            }
                        }
                    }
                }

                Spacer(Modifier.height(12.dp))
                Row(horizontalArrangement = Arrangement.spacedBy(10.dp), modifier = Modifier.fillMaxWidth()) {
                    val ready = !busy && loaded == true
                    BigButton("No", MemegetColors.Danger, MemegetColors.Background, Modifier.weight(1f), ready, "Reject this tag") { decide(false) }
                    BigButton("Skip", MemegetColors.SurfaceBright, MemegetColors.TextPrimary, Modifier.weight(1f), !busy, "Leave this tag unchanged") { decide(null) }
                    BigButton("Yes", MemegetColors.Success, MemegetColors.Background, Modifier.weight(1f), ready, "Confirm this tag") { decide(true) }
                }
            }
        }
    }
}

@Composable
private fun ReviewSummary(
    label: String,
    tally: ReviewTally,
    remaining: Int,
    onSave: () -> Unit,
    onContinue: () -> Unit,
    onUndo: (() -> Unit)?,
    onDiscard: () -> Unit,
) {
    Column(
        modifier = Modifier.fillMaxSize().verticalScroll(rememberScrollState()).padding(24.dp),
        horizontalAlignment = Alignment.CenterHorizontally,
        verticalArrangement = Arrangement.spacedBy(12.dp, Alignment.CenterVertically),
    ) {
        Text(
            text = "Tag check · $label",
            color = MemegetColors.TextPrimary,
            fontWeight = FontWeight.Bold,
            textAlign = TextAlign.Center,
            fontSize = 20.sp,
        )
        Text(
            text = "Yes: ${tally.yes} · No: ${tally.no}\nSkipped: ${tally.skipped} · Not checked: $remaining",
            color = MemegetColors.TextPrimary,
            textAlign = TextAlign.Center,
        )
        if (tally.unavailable > 0) {
            Text(
                text = "No longer available: ${tally.unavailable}. These entries won’t be saved.",
                color = MemegetColors.Warning,
                textAlign = TextAlign.Center,
            )
        }
        Text(
            text = when {
                tally.checked == 0 && remaining == 0 -> "No memes left to check."
                tally.answered == 0 -> "No answers to save. Skipping leaves tags unchanged."
                else -> "Yes confirms the tag. No rejects it without deleting the file. Skips leave tags unchanged. Your answers can affect look-alikes on the next re-tag."
            },
            color = MemegetColors.TextSecondary,
            textAlign = TextAlign.Center,
        )
        BigButton(
            text = when (tally.answered) {
                0 -> "Close"
                1 -> "Save 1 answer"
                else -> "Save ${tally.answered} answers"
            },
            fill = MemegetColors.Volt,
            ink = MemegetColors.Background,
            modifier = Modifier.fillMaxWidth(),
            onClick = onSave,
        )
        if (remaining > 0) {
            BigButton("Keep checking", MemegetColors.SurfaceBright, MemegetColors.TextPrimary, Modifier.fillMaxWidth(), onClick = onContinue)
        }
        if (tally.checked > 0 && onUndo != null) {
            TextButton(onClick = onUndo, modifier = Modifier.heightIn(min = 48.dp)) { Text("Undo last answer or skip") }
        }
        if (tally.answered > 0) {
            TextButton(onClick = onDiscard, modifier = Modifier.heightIn(min = 48.dp)) {
                Text("Discard answers", color = MemegetColors.Danger)
            }
        }
    }
}

/** Answers as a flat list of longs: id, then 0 skipped / 1 right / 2 wrong. */
private val HistorySaver = listSaver<SnapshotStateList<Pair<Long, Boolean?>>, Long>(
    save = { list -> list.flatMap { (id, verdict) -> listOf(id, when (verdict) { null -> 0L; true -> 1L; false -> 2L }) } },
    restore = { flat ->
        flat.chunked(2).map { (id, code) -> id to when (code) { 1L -> true; 2L -> false; else -> null } }.toMutableStateList()
    },
)

@Composable
private fun ReviewCard(meme: Meme, modifier: Modifier, onLoaded: ((Boolean) -> Unit)? = null) {
    val context = LocalContext.current
    // A video shows its poster: deciding needs a look, not playback.
    val source = if (meme.thumbUri.isNotEmpty()) meme.thumbUri else meme.uri
    val request = remember(source) { ImageRequest.Builder(context).data(source).crossfade(false).build() }
    Box(
        modifier
            .fillMaxSize()
            .clip(RoundedCornerShape(24.dp))
            .background(MemegetColors.Surface)
            .border(1.dp, MemegetColors.Border, RoundedCornerShape(24.dp)),
    ) {
        AsyncImage(
            model = request,
            contentDescription = meme.name,
            onSuccess = { onLoaded?.invoke(true) },
            onError = { onLoaded?.invoke(false) },
            contentScale = ContentScale.Fit,
            modifier = Modifier.fillMaxSize().padding(8.dp),
        )
        if (meme.kind == "video") {
            Text(
                text = "▶ video",
                color = Color.White,
                fontSize = 12.sp,
                modifier = Modifier
                    .align(Alignment.BottomStart)
                    .padding(12.dp)
                    .clip(RoundedCornerShape(8.dp))
                    .background(Color.Black.copy(alpha = 0.6f))
                    .padding(horizontal = 8.dp, vertical = 4.dp),
            )
        }
    }
}

@Composable
private fun BigButton(
    text: String,
    fill: Color,
    ink: Color,
    modifier: Modifier,
    enabled: Boolean = true,
    action: String? = null,
    onClick: () -> Unit,
) {
    Box(
        contentAlignment = Alignment.Center,
        modifier = modifier
            .heightIn(min = 56.dp)
            .clip(RoundedCornerShape(18.dp))
            .background(if (enabled) fill else MemegetColors.SurfaceVariant)
            .clickable(enabled = enabled, role = Role.Button, onClickLabel = action, onClick = onClick)
            .padding(8.dp),
    ) {
        Text(text, color = if (enabled) ink else MemegetColors.TextSecondary, fontWeight = FontWeight.Bold, fontSize = 16.sp, textAlign = TextAlign.Center)
    }
}
