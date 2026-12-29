package com.memeget.nativeapp

import android.content.Context
import android.content.Intent
import android.net.Uri
import android.widget.Toast
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.IconButton
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.semantics.LiveRegionMode
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.semantics.clearAndSetSemantics
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.liveRegion
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.semantics.stateDescription
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.memeget.nativeapp.data.TagMerge
import com.memeget.nativeapp.inference.ModelArtifact
import com.memeget.nativeapp.inference.ModelRegistry
import com.memeget.nativeapp.storage.MediaIoUtils
import kotlinx.coroutines.CoroutineStart
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.flow.filter
import kotlinx.coroutines.flow.toList
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.text.DateFormat
import java.util.Calendar
import java.util.Date

/** Image analysis and OCR report a moving batch boundary, not the size of the library. */
internal fun WorkProgress.settingsFraction(library: EnrichmentCounts?): Float? {
    if (!running) return null
    if (stage == "embedding" || stage == "reading text") {
        if (library == null || library.total == 0) return null
        return library.indexed.toFloat() / library.total
    }
    return if (total > 0) (done.toFloat() / total).coerceIn(0f, 1f) else null
}

private fun indexStageTitle(stage: String): String = when (stage) {
    "idle" -> "Not running"
    "indexing" -> "Preparing to index"
    "embedding" -> "Analyzing images"
    "reading text" -> "Reading text in images"
    "preparing media" -> "Opening media"
    "camera roll gate" -> "Checking the camera roll"
    "meme layout check" -> "Checking image layouts"
    "d1 meme check" -> "Checking text for memes"
    "visual meme check" -> "Checking images for memes"
    "local description" -> "Writing captions"
    "local transcription" -> "Transcribing videos"
    "visual embedding" -> "Preparing visual matches"
    "caption embedding" -> "Making captions searchable"
    "reviewing candidates" -> "Reviewing matches"
    "retag" -> "Re-tagging the library"
    else -> indexOutcomeTitle(stage)
}

private fun indexOutcomeTitle(stage: String): String = when (stage) {
    "paused" -> "Work paused"
    "cancelled" -> "Work stopped"
    "failed" -> "Run failed"
    "complete" -> "Last run finished"
    else -> stage
}

@Composable
internal fun IndexSession(
    progress: WorkProgress,
    coordinator: IndexCoordinator,
    library: EnrichmentCounts?,
    model: ModelProgress? = null,
) {
    val scope = rememberCoroutineScope()
    val stage = progress.stage
    val title = indexStageTitle(stage)
    Text(
        text = title,
        style = MaterialTheme.typography.bodyMedium,
        fontWeight = FontWeight.SemiBold,
        color = if (progress.running) MemegetColors.Volt else MemegetColors.TextPrimary,
        // Only the main card announces changes, not its copy beside the enrichment controls.
        modifier = if (model != null) Modifier.semantics { liveRegion = LiveRegionMode.Polite } else Modifier,
    )
    if (model != null) ModelActivity(model)
    if (progress.running) {
        RunningIndexSession(progress, coordinator, library, title)
    } else {
        val reason = progress.error?.takeIf { it.isNotBlank() } ?: progress.detail
        if (reason.isNotBlank()) {
            val modelError = model?.error
            Text(
                text = if (!modelError.isNullOrBlank() && reason.startsWith(modelError)) {
                    "Work that needs this model is still queued."
                } else reason,
                style = MaterialTheme.typography.bodySmall,
                color = if (stage == "complete") MemegetColors.TextSecondary else MemegetColors.Warning,
            )
        }
        // Stop clears the coordinator's re-tag request. Keep the pending queue independently accessible.
        if (reason.startsWith("Re-tagging")) {
            OutlinedButton(
                onClick = { scope.launch { coordinator.retag() } },
                modifier = Modifier.fillMaxWidth(),
            ) {
                Text("Resume re-tagging")
            }
        }
        Button(
            onClick = { coordinator.start(emptyList(), untilDone = true) },
            modifier = Modifier.fillMaxWidth(),
            colors = ButtonDefaults.buttonColors(
                containerColor = MemegetColors.Volt,
                contentColor = MemegetColors.Background,
            ),
        ) {
            Text(
                when {
                    reason.startsWith("Re-tagging") -> "Run pending work"
                    stage == "failed" -> "Retry pending work"
                    stage == "paused" || stage == "cancelled" -> "Resume indexing"
                    else -> "Run pending work"
                },
            )
        }
    }
}

@Composable
private fun RunningIndexSession(
    progress: WorkProgress,
    coordinator: IndexCoordinator,
    library: EnrichmentCounts?,
    title: String,
) {
    val stage = progress.stage
    val fraction = progress.settingsFraction(library)
    if (fraction != null) {
        val libraryProgress = stage == "embedding" || stage == "reading text"
        val unit = when (stage) {
            "retag" -> "memes"
            "local description" -> "captions"
            "local transcription" -> "transcripts"
            else -> "in this batch"
        }
        if (!libraryProgress) {
            Text(
                text = "${progress.done} of ${progress.total} $unit",
                style = MaterialTheme.typography.bodySmall,
                color = MemegetColors.TextSecondary,
            )
        }
        LinearProgressIndicator(
            progress = { fraction },
            modifier = Modifier.fillMaxWidth().semantics {
                contentDescription = if (libraryProgress) "Library indexed" else title
            },
            color = MemegetColors.Volt,
            trackColor = MemegetColors.SurfaceVariant,
        )
    } else {
        LinearProgressIndicator(
            modifier = Modifier.fillMaxWidth().semantics { contentDescription = title },
            color = MemegetColors.Volt,
            trackColor = MemegetColors.SurfaceVariant,
        )
    }
    if (progress.detail.isNotBlank() && stage != "retag") {
        Text(progress.detail, style = MaterialTheme.typography.bodySmall, color = MemegetColors.TextSecondary)
    }
    OutlinedButton(onClick = { coordinator.cancel() }, modifier = Modifier.fillMaxWidth()) {
        Text(if (stage == "retag") "Stop re-tagging" else "Stop indexing", color = MemegetColors.Danger)
    }
}

@Composable
internal fun EnrichmentSection(
    store: LibraryStore,
    files: LibraryFiles,
    coordinator: IndexCoordinator,
    progress: WorkProgress,
    enrichmentCounts: EnrichmentCounts,
    visionEnabled: Boolean,
    audioEnabled: Boolean,
) {
    val context = LocalContext.current
    val scope = rememberCoroutineScope()
    val revision by store.revision.collectAsState()

    var errorCounts by remember { mutableStateOf<Map<String, Int>>(emptyMap()) }
    var showRedoTranscriptsDialog by rememberSaveable { mutableStateOf(false) }
    var generatingPosters by remember { mutableStateOf(false) }

    LaunchedEffect(revision) {
        withContext(Dispatchers.IO) {
            errorCounts = store.errorCounts()
        }
    }

    SettingsCard {
        Text(
            text = "Captions & Transcripts",
            style = MaterialTheme.typography.titleSmall,
            fontWeight = FontWeight.Bold,
            color = MemegetColors.TextPrimary,
        )

        val runningOrPaused = progress.running || progress.stage == "paused"
        if (runningOrPaused || progress.stage == "failed" || progress.stage == "cancelled") {
            IndexSession(progress, coordinator, enrichmentCounts)
        }

        // The coordinator temporarily marks the in-flight caption or transcript failed for crash recovery.
        if (visionEnabled) {
            Text(
                text = if (progress.running && progress.stage == "local description") {
                    "Captions: ${enrichmentCounts.captionsDone} ready"
                } else {
                    "Captions: ${enrichmentCounts.captionsDone} ready · ${enrichmentCounts.captionsWaiting} waiting · ${enrichmentCounts.captionsFailed} failed"
                },
                style = MaterialTheme.typography.bodySmall,
                color = MemegetColors.TextSecondary,
            )
            if (enrichmentCounts.captionsWaiting > 0 && !progress.running) {
                Button(
                    onClick = { coordinator.start(emptyList(), untilDone = true) },
                    modifier = Modifier.fillMaxWidth(),
                    colors = ButtonDefaults.buttonColors(
                        containerColor = MemegetColors.Volt,
                        contentColor = MemegetColors.Background,
                    ),
                ) {
                    Text("Caption ${enrichmentCounts.captionsWaiting} memes now")
                }
            }
            if (enrichmentCounts.captionsFailed > 0 && !progress.running) {
                OutlinedButton(
                    onClick = {
                        scope.launch {
                            store.requeueFailedEnrichment("vision")
                            coordinator.start(emptyList(), untilDone = true)
                        }
                    },
                    modifier = Modifier.fillMaxWidth(),
                ) {
                    Text("Retry ${enrichmentCounts.captionsFailed} failed captions")
                }
            }
        } else {
            Text(
                text = "Turn on Local AI Captions above to caption memes.",
                style = MaterialTheme.typography.bodySmall,
                color = MemegetColors.TextMuted,
            )
        }

        if (audioEnabled) {
            Text(
                text = if (progress.running && progress.stage == "local transcription") {
                    "Transcripts: ${enrichmentCounts.transcriptsDone} ready"
                } else {
                    "Transcripts: ${enrichmentCounts.transcriptsDone} ready · ${enrichmentCounts.transcriptsWaiting} waiting · ${enrichmentCounts.transcriptsFailed} failed"
                },
                style = MaterialTheme.typography.bodySmall,
                color = MemegetColors.TextSecondary,
            )
            if (enrichmentCounts.transcriptsWaiting > 0 && !progress.running) {
                Button(
                    onClick = { coordinator.start(emptyList(), untilDone = true) },
                    modifier = Modifier.fillMaxWidth(),
                    colors = ButtonDefaults.buttonColors(
                        containerColor = MemegetColors.Volt,
                        contentColor = MemegetColors.Background,
                    ),
                ) {
                    Text("Transcribe ${enrichmentCounts.transcriptsWaiting} videos now")
                }
            }
            if (enrichmentCounts.transcriptsFailed > 0 && !progress.running) {
                OutlinedButton(
                    onClick = {
                        scope.launch {
                            store.requeueFailedEnrichment("audio")
                            coordinator.start(emptyList(), untilDone = true)
                        }
                    },
                    modifier = Modifier.fillMaxWidth(),
                ) {
                    Text("Retry ${enrichmentCounts.transcriptsFailed} failed transcripts")
                }
            }

            OutlinedButton(
                onClick = { showRedoTranscriptsDialog = true },
                enabled = !progress.running,
                modifier = Modifier.fillMaxWidth(),
            ) {
                Text("Redo all transcripts")
            }
        } else {
            Text(
                text = "Turn on Audio Transcription above to transcribe videos.",
                style = MaterialTheme.typography.bodySmall,
                color = MemegetColors.TextMuted,
            )
        }

        if (enrichmentCounts.postersMissing > 0) {
            Button(
                onClick = {
                    generatingPosters = true
                    scope.launch {
                        try {
                            val made = withContext(Dispatchers.IO) {
                                // Listed first: each poster is a library write, which must not land mid-read.
                                val waiting = store.allMemes()
                                    .filter { it.kind == "video" && !it.pending && it.thumbUri.isBlank() }
                                    .toList()
                                var count = 0
                                for (meme in waiting) {
                                    try {
                                        // An empty result means no frame could be read.
                                        if (files.thumbnail(meme).isNotBlank()) count++
                                    } catch (_: Exception) {}
                                }
                                count
                            }
                            Toast.makeText(
                                context,
                                "Made $made video poster${if (made == 1) "" else "s"}",
                                Toast.LENGTH_SHORT,
                            ).show()
                        } finally {
                            generatingPosters = false
                        }
                    }
                },
                enabled = !generatingPosters,
                colors = ButtonDefaults.buttonColors(
                    containerColor = MemegetColors.SurfaceBright,
                    contentColor = MemegetColors.TextPrimary,
                ),
            ) {
                Text(
                    text = if (generatingPosters) {
                        "Making posters…"
                    } else {
                        "Make ${enrichmentCounts.postersMissing} missing video posters"
                    },
                )
            }
        }

        if (errorCounts.isNotEmpty()) {
            val errString = errorCounts.entries.joinToString(" · ") { "${it.key} ${it.value}" }
            Text(
                text = "Error history (includes past attempts): $errString",
                style = MaterialTheme.typography.bodySmall,
                color = MemegetColors.Danger,
            )
        }
    }

    if (showRedoTranscriptsDialog) {
        ConfirmationDialog(
            title = "Redo all transcripts?",
            message = "Transcribes every video again on this phone. Each transcript stays searchable until its new one is ready.",
            confirmText = "Redo transcripts",
            isDanger = true,
            onDismiss = { showRedoTranscriptsDialog = false },
            onConfirm = {
                showRedoTranscriptsDialog = false
                scope.launch {
                    store.requeueAllTranscripts()
                    coordinator.start(emptyList(), untilDone = true)
                }
            },
        )
    }
}

@Composable
internal fun TaughtConceptsSection(
    store: LibraryStore,
    coordinator: IndexCoordinator,
    onSearchTag: (String) -> Unit,
) {
    val labelRevision by store.labelRevision.collectAsState()
    var exemplars by remember { mutableStateOf<List<Exemplar>>(emptyList()) }
    var tagCounts by remember { mutableStateOf<Map<String, Int>>(emptyMap()) }
    var expanded by rememberSaveable { mutableStateOf(false) }
    var forgetLabelTarget by rememberSaveable { mutableStateOf<String?>(null) }
    val scope = rememberCoroutineScope()

    LaunchedEffect(labelRevision) {
        withContext(Dispatchers.IO) {
            exemplars = store.exemplars()
            tagCounts = store.tagCounts()
        }
    }

    val grouped = remember(exemplars) {
        exemplars.groupBy { TagMerge.normalizeTagLabel(it.label) }
    }

    SettingsCard {
        Row(
            modifier = Modifier
                .fillMaxWidth()
                .clickable(role = Role.Button) { expanded = !expanded }
                .heightIn(min = 48.dp)
                .semantics { stateDescription = if (expanded) "Expanded" else "Collapsed" },
            horizontalArrangement = Arrangement.SpaceBetween,
            verticalAlignment = Alignment.CenterVertically,
        ) {
            Text(
                text = "${grouped.size} taught tag${if (grouped.size == 1) "" else "s"}",
                style = MaterialTheme.typography.titleSmall,
                fontWeight = FontWeight.Bold,
                color = MemegetColors.TextPrimary,
            )
            Text(
                text = if (expanded) "▴" else "▾",
                modifier = Modifier.clearAndSetSemantics {},
                color = MemegetColors.TextSecondary,
                fontSize = 16.sp,
            )
        }

        if (expanded) {
            if (grouped.isEmpty()) {
                Text(
                    text = "No concepts taught yet.",
                    style = MaterialTheme.typography.bodySmall,
                    color = MemegetColors.TextMuted,
                )
            } else {
                Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
                    grouped.forEach { (normLabel, items) ->
                        val displayLabel = items.firstOrNull()?.label ?: normLabel
                        val posCount = items.count { it.positive }
                        val negCount = items.count { !it.positive }
                        val memeCount = tagCounts[normLabel] ?: 0

                        val hasSelf = items.any { it.origin != "pack" }
                        val hasPack = items.any { it.origin == "pack" }
                        val originText = if (hasSelf && hasPack) "you+pack" else if (hasPack) "pack" else "you"

                        Row(
                            modifier = Modifier
                                .fillMaxWidth()
                                .clip(RoundedCornerShape(8.dp))
                                .background(MemegetColors.SurfaceVariant)
                                .padding(horizontal = 10.dp, vertical = 6.dp),
                            horizontalArrangement = Arrangement.SpaceBetween,
                            verticalAlignment = Alignment.CenterVertically,
                        ) {
                            Column(modifier = Modifier.weight(1f)) {
                                Row(
                                    verticalAlignment = Alignment.CenterVertically,
                                    horizontalArrangement = Arrangement.spacedBy(6.dp),
                                ) {
                                    Text(
                                        text = displayLabel,
                                        style = MaterialTheme.typography.bodyMedium,
                                        fontWeight = FontWeight.SemiBold,
                                        color = MemegetColors.TextPrimary,
                                    )
                                    Box(
                                        modifier = Modifier
                                            .clip(RoundedCornerShape(4.dp))
                                            .background(
                                                if (hasPack) MemegetColors.Blue.copy(alpha = 0.2f)
                                                else MemegetColors.SurfaceBright
                                            )
                                            .padding(horizontal = 6.dp, vertical = 2.dp),
                                    ) {
                                        Text(
                                            text = originText,
                                            style = MaterialTheme.typography.labelSmall,
                                            color = if (hasPack) MemegetColors.Blue else MemegetColors.TextSecondary,
                                        )
                                    }
                                }
                                Text(
                                    text = "$posCount yes · $negCount not · $memeCount memes",
                                    style = MaterialTheme.typography.labelSmall,
                                    color = MemegetColors.TextMuted,
                                )
                            }

                            Row(horizontalArrangement = Arrangement.spacedBy(4.dp)) {
                                TextButton(onClick = { onSearchTag(displayLabel) }) {
                                    Text(
                                        "View", style = MaterialTheme.typography.labelSmall,
                                        modifier = Modifier.clearAndSetSemantics { contentDescription = "View memes tagged $displayLabel" },
                                    )
                                }
                                TextButton(onClick = { forgetLabelTarget = displayLabel }) {
                                    Text(
                                        text = "Forget",
                                        modifier = Modifier.clearAndSetSemantics { contentDescription = "Forget tag $displayLabel" },
                                        style = MaterialTheme.typography.labelSmall,
                                        color = MemegetColors.Danger,
                                    )
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    forgetLabelTarget?.let { label ->
        ConfirmationDialog(
            title = "Forget “$label”?",
            message = "Removes all taught positive and negative exemplars for this concept.",
            confirmText = "Forget",
            isDanger = true,
            onDismiss = { forgetLabelTarget = null },
            onConfirm = {
                forgetLabelTarget = null
                scope.launch {
                    store.forgetLabel(label)
                    coordinator.retag()
                }
            },
        )
    }
}

@Composable
internal fun TeachingPacksSection(
    store: LibraryStore,
    coordinator: IndexCoordinator,
) {
    val labelRevision by store.labelRevision.collectAsState()
    var exemplars by remember { mutableStateOf<List<Exemplar>>(emptyList()) }
    var forgetPackTarget by rememberSaveable { mutableStateOf<String?>(null) }
    val scope = rememberCoroutineScope()

    LaunchedEffect(labelRevision) {
        withContext(Dispatchers.IO) {
            exemplars = store.exemplars()
        }
    }

    val packGroups = remember(exemplars) {
        exemplars.filter { it.origin == "pack" && it.pack.isNotBlank() }
            .groupBy { it.pack }
    }

    if (packGroups.isEmpty()) return

    SettingsCard {
        Text(
            text = "Imported Packs",
            style = MaterialTheme.typography.titleSmall,
            fontWeight = FontWeight.Bold,
            color = MemegetColors.TextPrimary,
        )

        Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
            packGroups.forEach { (pack, items) ->
                val distinctLabels = items.map { TagMerge.normalizeTagLabel(it.label) }.distinct().size
                val exampleCount = items.size
                Row(
                    modifier = Modifier
                        .fillMaxWidth()
                        .clip(RoundedCornerShape(8.dp))
                        .background(MemegetColors.SurfaceVariant)
                        .padding(horizontal = 10.dp, vertical = 6.dp),
                    horizontalArrangement = Arrangement.SpaceBetween,
                    verticalAlignment = Alignment.CenterVertically,
                ) {
                    Text(
                        text = "$pack: $distinctLabels label${if (distinctLabels == 1) "" else "s"} · $exampleCount example${if (exampleCount == 1) "" else "s"}",
                        style = MaterialTheme.typography.bodyMedium,
                        color = MemegetColors.TextPrimary,
                        modifier = Modifier.weight(1f),
                    )
                    IconButton(onClick = { forgetPackTarget = pack }) {
                        Text(
                            text = "✕",
                            modifier = Modifier.clearAndSetSemantics { contentDescription = "Remove pack $pack" },
                            color = MemegetColors.Danger,
                            fontSize = 16.sp,
                            fontWeight = FontWeight.Bold,
                        )
                    }
                }
            }
        }
    }

    forgetPackTarget?.let { pack ->
        val items = packGroups[pack] ?: emptyList()
        val examples = items.size
        ConfirmationDialog(
            title = "Remove “$pack”?",
            message = "Deletes the $examples imported example${if (examples == 1) "" else "s"} from this pack. Your own teaching is untouched.",
            confirmText = "Remove",
            isDanger = true,
            onDismiss = { forgetPackTarget = null },
            onConfirm = {
                forgetPackTarget = null
                scope.launch {
                    store.forgetPack(pack)
                    coordinator.retag()
                }
            },
        )
    }
}

private sealed class TeachingImportStep {
    data object Peeking : TeachingImportStep()
    data class ChooseMode(val fileName: String, val count: Int) : TeachingImportStep()
    data object Importing : TeachingImportStep()
    data class AskRetag(val summary: String) : TeachingImportStep()
}

@Composable
internal fun TeachingImportDialog(
    uri: Uri,
    files: LibraryFiles,
    coordinator: IndexCoordinator,
    onDone: () -> Unit,
) {
    val context = LocalContext.current
    val scope = rememberCoroutineScope()
    var step by remember { mutableStateOf<TeachingImportStep>(TeachingImportStep.Peeking) }

    LaunchedEffect(uri) {
        withContext(Dispatchers.IO) {
            try {
                val count = files.peekTeaching(uri)
                val fileName = MediaIoUtils.getDisplayName(context, uri).substringBeforeLast(".").ifBlank { "Teaching pack" }
                step = TeachingImportStep.ChooseMode(fileName, count)
            } catch (e: Exception) {
                withContext(Dispatchers.Main) {
                    Toast.makeText(context, "Import failed: ${e.message ?: e.toString()}", Toast.LENGTH_SHORT).show()
                    onDone()
                }
            }
        }
    }

    when (val currentStep = step) {
        TeachingImportStep.Peeking, TeachingImportStep.Importing -> {
            AlertDialog(
                onDismissRequest = {},
                confirmButton = {},
                title = {
                    Text(
                        text = if (currentStep is TeachingImportStep.Peeking) "Reading pack…" else "Importing…",
                        style = MaterialTheme.typography.titleMedium,
                        fontWeight = FontWeight.Bold,
                        color = MemegetColors.TextPrimary,
                    )
                },
                text = {
                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        horizontalArrangement = Arrangement.Center,
                    ) {
                        CircularProgressIndicator(
                            color = MemegetColors.Volt,
                            modifier = Modifier.semantics {
                                contentDescription = if (currentStep is TeachingImportStep.Peeking) "Reading teaching pack" else "Importing teaching pack"
                            },
                        )
                    }
                },
                containerColor = MemegetColors.Surface,
            )
        }

        is TeachingImportStep.ChooseMode -> {
            AlertDialog(
                onDismissRequest = onDone,
                title = {
                    Text(
                        text = currentStep.fileName,
                        style = MaterialTheme.typography.titleMedium,
                        fontWeight = FontWeight.Bold,
                        color = MemegetColors.TextPrimary,
                    )
                },
                text = {
                    Text(
                        text = "${currentStep.count} example${if (currentStep.count == 1) "" else "s"} ready. Merge into your taught tags, or replace everything with this pack?",
                        style = MaterialTheme.typography.bodyMedium,
                        color = MemegetColors.TextSecondary,
                    )
                },
                confirmButton = {
                    Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                        Button(
                            onClick = {
                                step = TeachingImportStep.Importing
                                scope.launch {
                                    try {
                                        val res = files.importTeaching(uri, replace = true)
                                        val replacedNote = if (res.removed > 0) "Replaced ${res.removed} · " else ""
                                        val summary = if (res.added > 0) {
                                            "${replacedNote}Imported ${res.added} example${if (res.added == 1) "" else "s"}"
                                        } else {
                                            "Pack already fully imported — nothing new"
                                        }
                                        Toast.makeText(context, summary, Toast.LENGTH_SHORT).show()
                                        if (res.added > 0) {
                                            step = TeachingImportStep.AskRetag(summary)
                                        } else {
                                            onDone()
                                        }
                                    } catch (e: Exception) {
                                        Toast.makeText(context, "Import failed: ${e.message ?: e.toString()}", Toast.LENGTH_SHORT).show()
                                        onDone()
                                    }
                                }
                            },
                            colors = ButtonDefaults.buttonColors(
                                containerColor = MemegetColors.Danger,
                                contentColor = MemegetColors.TextPrimary,
                            ),
                        ) {
                            Text("Replace all")
                        }
                        Button(
                            onClick = {
                                step = TeachingImportStep.Importing
                                scope.launch {
                                    try {
                                        val res = files.importTeaching(uri, replace = false)
                                        val summary = if (res.added > 0) {
                                            "Imported ${res.added} example${if (res.added == 1) "" else "s"}"
                                        } else {
                                            "Pack already fully imported — nothing new"
                                        }
                                        Toast.makeText(context, summary, Toast.LENGTH_SHORT).show()
                                        if (res.added > 0) {
                                            step = TeachingImportStep.AskRetag(summary)
                                        } else {
                                            onDone()
                                        }
                                    } catch (e: Exception) {
                                        Toast.makeText(context, "Import failed: ${e.message ?: e.toString()}", Toast.LENGTH_SHORT).show()
                                        onDone()
                                    }
                                }
                            },
                            colors = ButtonDefaults.buttonColors(
                                containerColor = MemegetColors.Volt,
                                contentColor = MemegetColors.Background,
                            ),
                        ) {
                            Text("Merge")
                        }
                    }
                },
                dismissButton = {
                    TextButton(onClick = onDone) {
                        Text("Cancel", color = MemegetColors.TextSecondary)
                    }
                },
                containerColor = MemegetColors.Surface,
            )
        }

        is TeachingImportStep.AskRetag -> {
            AlertDialog(
                onDismissRequest = onDone,
                title = {
                    Text(
                        text = "Teaching imported",
                        style = MaterialTheme.typography.titleMedium,
                        fontWeight = FontWeight.Bold,
                        color = MemegetColors.TextPrimary,
                    )
                },
                text = {
                    Text(
                        text = "${currentStep.summary}. Re-tag your library now to apply it?",
                        style = MaterialTheme.typography.bodyMedium,
                        color = MemegetColors.TextSecondary,
                    )
                },
                confirmButton = {
                    Button(
                        onClick = {
                            // Started at once: closing the dialog cancels this scope, and the request must already
                            // be in by then. The pass itself runs in the coordinator's scope.
                            scope.launch(start = CoroutineStart.UNDISPATCHED) {
                                coordinator.retag()
                            }
                            onDone()
                        },
                        colors = ButtonDefaults.buttonColors(
                            containerColor = MemegetColors.Volt,
                            contentColor = MemegetColors.Background,
                        ),
                    ) {
                        Text("Re-tag now")
                    }
                },
                dismissButton = {
                    TextButton(onClick = onDone) {
                        Text("Later", color = MemegetColors.TextSecondary)
                    }
                },
                containerColor = MemegetColors.Surface,
            )
        }
    }
}

private data class RegisteredModelInfo(
    val feature: String,
    /** Artifact id the engine reports while this file downloads. */
    val id: String,
    val filename: String,
    /** The download a converted file is made from; it counts as downloaded until the conversion has run. */
    val sourceFilename: String? = null,
    val expectedBytes: Long,
)

private fun registered(feature: String, artifact: ModelArtifact) =
    RegisteredModelInfo(feature, artifact.id, artifact.filename, null, artifact.expectedSizeBytes ?: 0L)

private val REGISTERED_MODELS = listOf(
    registered("Search: Image Embedding", ModelRegistry.S2_IMAGE),
    registered("Search: Text Embedding", ModelRegistry.S2_TEXT),
    registered("Search: Text Tokenizer", ModelRegistry.S2_TOKENIZER),
    registered("Visual Similarity", ModelRegistry.DINO_MODEL),
    registered("Camera Roll Meme Check", ModelRegistry.D1_OMNI_DECISION_MODEL),
    registered("OCR: Text Detection", ModelRegistry.OCR_CRAFT),
    registered("OCR: Text Recognition", ModelRegistry.OCR_CRNN),
    registered("Audio Transcription", ModelRegistry.WHISPER_MODEL),
    registered("Audio Tokenizer", ModelRegistry.WHISPER_TOKENIZER),
    registered("Subject Cutout", ModelRegistry.FAST_SAM),
    registered("AI Captions", ModelRegistry.MINICPM_V47_MODEL),
    registered("Logo Removal Fill", ModelRegistry.MIGAN_INPAINT),
    RegisteredModelInfo(
        "AI Captions Visual Projector",
        ModelRegistry.MINICPM_V47_PROJECTOR.id,
        ModelRegistry.MINICPM_V47_PROJECTOR_F16.filename,
        ModelRegistry.MINICPM_V47_PROJECTOR.filename,
        ModelRegistry.MINICPM_V47_PROJECTOR_F16.expectedSizeBytes,
    ),
)

/** What one model has on disk: the finished file, or how far an unfinished download got. */
private sealed interface ModelFileState {
    data class Present(val bytes: Long) : ModelFileState
    data class Partial(val fraction: Float) : ModelFileState
    object Absent : ModelFileState
}

private fun megabytes(bytes: Long): Long = (bytes + 524_288L) / (1024L * 1024L)

@Composable
private fun ModelActivity(progress: ModelProgress) {
    if (!progress.loading && progress.error == null) return
    val converting = progress.name == ModelRegistry.MINICPM_V47_PROJECTOR_F16.id
    val feature = if (converting) "AI Captions Visual Projector" else {
        REGISTERED_MODELS.firstOrNull { it.id == progress.name }?.feature ?: progress.name
    }
    if (progress.loading) {
        val fraction = progress.fraction.coerceIn(0f, 1f)
        val label = if (fraction == 0f || converting) "Preparing $feature" else "Downloading $feature"
        Text(
            text = if (fraction == 0f || converting) label else "$label · ${(fraction * 100).toInt()}%",
            style = MaterialTheme.typography.bodySmall,
            color = MemegetColors.Volt,
        )
        val bar = Modifier.fillMaxWidth().semantics { contentDescription = label }
        if (fraction == 0f || converting) {
            LinearProgressIndicator(modifier = bar, color = MemegetColors.Volt)
        } else {
            LinearProgressIndicator(progress = { fraction }, modifier = bar, color = MemegetColors.Volt)
        }
    } else {
        Text(
            text = "$feature isn’t ready. ${progress.error}",
            style = MaterialTheme.typography.bodySmall,
            color = MemegetColors.Warning,
        )
        Text(
            text = "Check your connection and free space. Run pending work to retry indexing models, or use the affected feature again.",
            style = MaterialTheme.typography.bodySmall,
            color = MemegetColors.TextSecondary,
        )
    }
}

private fun readModelFileState(modelsDir: File, info: RegisteredModelInfo): ModelFileState {
    val finished = listOfNotNull(info.filename, info.sourceFilename)
        .map { File(modelsDir, it) }
        .firstOrNull { it.isFile && it.length() > 0 }
    val part = File(modelsDir, "${info.sourceFilename ?: info.filename}.part")
    return when {
        finished != null -> ModelFileState.Present(finished.length())
        part.isFile && part.length() > 0 && info.expectedBytes > 0 ->
            ModelFileState.Partial(part.length().toFloat() / info.expectedBytes)
        else -> ModelFileState.Absent
    }
}

@Composable
internal fun ModelsSection(progress: ModelProgress, primaryModel: String) {
    val context = LocalContext.current
    var states by remember { mutableStateOf<List<ModelFileState>>(emptyList()) }

    // Read again whenever a download starts, stops, finishes or fails; a running download's percentage comes from progress.
    LaunchedEffect(progress.name, progress.loading, progress.error) {
        states = withContext(Dispatchers.IO) {
            val modelsDir = File(context.filesDir, "memeget_models")
            REGISTERED_MODELS.map { info -> readModelFileState(modelsDir, info) }
        }
    }

    SettingsCard {
        Text(
            text = "On-Device Models",
            style = MaterialTheme.typography.titleSmall,
            fontWeight = FontWeight.Bold,
            color = MemegetColors.TextPrimary,
        )
        Text(
            text = "Models download when needed. To resume a partial download, use that feature again or run pending work under Search index.",
            style = MaterialTheme.typography.bodySmall,
            color = MemegetColors.TextSecondary,
        )
        Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
            states.forEachIndexed { index, state ->
                val info = REGISTERED_MODELS[index]
                val converting = info.sourceFilename != null && progress.name == ModelRegistry.MINICPM_V47_PROJECTOR_F16.id
                val live = progress.name == info.id || converting
                val (status, color) = when {
                    live && progress.error != null -> "Could not prepare model" to MemegetColors.Danger
                    live && progress.loading && (converting || progress.fraction == 0f) -> "Preparing…" to MemegetColors.Volt
                    live && progress.loading -> "Downloading ${(progress.fraction * 100).toInt()}%" to MemegetColors.Volt
                    state is ModelFileState.Present -> "Downloaded (${megabytes(state.bytes)} MB)" to MemegetColors.Success
                    state is ModelFileState.Partial -> "Paused at ${(state.fraction.coerceIn(0f, 1f) * 100).toInt()}%" to MemegetColors.TextSecondary
                    else -> "Not downloaded yet (${megabytes(info.expectedBytes)} MB)" to MemegetColors.TextMuted
                }
                Row(
                    modifier = Modifier.fillMaxWidth().semantics(mergeDescendants = true) {},
                    horizontalArrangement = Arrangement.spacedBy(8.dp),
                    verticalAlignment = Alignment.CenterVertically,
                ) {
                    Text(
                        text = info.feature,
                        modifier = Modifier.weight(1f),
                        style = MaterialTheme.typography.bodyMedium,
                        color = MemegetColors.TextPrimary,
                    )
                    Text(
                        text = status,
                        modifier = Modifier.weight(1f),
                        style = MaterialTheme.typography.labelSmall,
                        color = color,
                    )
                }
            }
        }
        Text(
            text = "Primary model: $primaryModel",
            style = MaterialTheme.typography.bodySmall,
            color = MemegetColors.TextSecondary,
        )
    }
}

@Composable
internal fun BackupStatusLine(lastBackupAt: Long, heldFolders: Int) {
    val text = if (lastBackupAt <= 0L) {
        "Backs up to each linked folder by itself after changes"
    } else {
        val now = Calendar.getInstance()
        val backupCal = Calendar.getInstance().apply { timeInMillis = lastBackupAt }
        val isToday = now.get(Calendar.ERA) == backupCal.get(Calendar.ERA) &&
                now.get(Calendar.YEAR) == backupCal.get(Calendar.YEAR) &&
                now.get(Calendar.DAY_OF_YEAR) == backupCal.get(Calendar.DAY_OF_YEAR)

        val timeFormat = DateFormat.getTimeInstance(DateFormat.SHORT)
        val timeStr = timeFormat.format(Date(lastBackupAt))

        val stamp = if (isToday) {
            timeStr
        } else {
            val dateFormat = DateFormat.getDateInstance(DateFormat.SHORT)
            "${dateFormat.format(Date(lastBackupAt))} $timeStr"
        }
        "Backs up to each linked folder by itself · last at $stamp"
    }

    Text(
        text = text,
        style = MaterialTheme.typography.bodySmall,
        color = MemegetColors.TextMuted,
    )
    if (heldFolders > 0) {
        Text(
            text = if (heldFolders == 1) {
                "Paused for 1 folder, so its backup isn't replaced by a library that holds less (after Clear Index, " +
                    "or a restore that didn't finish). Tap Restore or Backup on it to go on."
            } else {
                "Paused for $heldFolders folders, so their backups aren't replaced by a library that holds less (after " +
                    "Clear Index, or a restore that didn't finish). Tap Restore or Backup on each to go on."
            },
            style = MaterialTheme.typography.bodySmall,
            color = MemegetColors.Warning,
        )
    }
}

@Composable
internal fun AboutSection() {
    val context = LocalContext.current

    SettingsCard {
        Text(
            text = "Privacy & About",
            style = MaterialTheme.typography.titleSmall,
            fontWeight = FontWeight.Bold,
            color = MemegetColors.TextPrimary,
        )
        Text(
            text = "Your memes stay on this phone. Search runs here, and you share folders with the app one at a time. Cloud features stay off unless you turn them on.",
            style = MaterialTheme.typography.bodySmall,
            color = MemegetColors.TextSecondary,
        )
        Text(
            text = "Open app settings →",
            style = MaterialTheme.typography.bodyMedium,
            fontWeight = FontWeight.SemiBold,
            color = MemegetColors.Volt,
            modifier = Modifier
                .fillMaxWidth()
                .clickable(role = Role.Button) {
                    val intent = Intent(
                        android.provider.Settings.ACTION_APPLICATION_DETAILS_SETTINGS,
                        Uri.fromParts("package", context.packageName, null),
                    ).apply {
                        addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
                    }
                    context.startActivity(intent)
                }
                .heightIn(min = 48.dp)
                .padding(vertical = 12.dp),
        )
        Text(
            text = "Memeget Native ${BuildConfig.VERSION_NAME} (${BuildConfig.VERSION_CODE})",
            style = MaterialTheme.typography.labelSmall,
            color = MemegetColors.TextMuted,
        )
    }
}

@Composable
internal fun ExportDescribedTagsButton(store: LibraryStore) {
    val context = LocalContext.current
    val scope = rememberCoroutineScope()
    var exporting by remember { mutableStateOf(false) }

    val launcher = rememberLauncherForActivityResult(
        contract = ActivityResultContracts.CreateDocument("application/json"),
    ) { uri ->
        if (uri == null) return@rememberLauncherForActivityResult
        exporting = true
        scope.launch {
            try {
                val count = withContext(Dispatchers.IO) {
                    val describedMemes = ArrayList<JSONObject>()
                    store.allMemes().collect { meme ->
                        if (meme.visionState == "done" || meme.caption.isNotBlank()) {
                            val visionTags = meme.tags.filter { it.source == "vision" }.map { it.label }
                            val obj = JSONObject().apply {
                                put("id", meme.id.toString())
                                put("tags", JSONArray(visionTags))
                            }
                            describedMemes.add(obj)
                        }
                    }
                    if (describedMemes.isEmpty()) {
                        0
                    } else {
                        val jsonText = JSONArray().apply { describedMemes.forEach { put(it) } }.toString(2)
                        context.contentResolver.openOutputStream(uri)?.use { out ->
                            out.write(jsonText.toByteArray(Charsets.UTF_8))
                        } ?: throw IllegalStateException("Could not write to destination")
                        describedMemes.size
                    }
                }
                if (count == 0) {
                    Toast.makeText(
                        context,
                        "Nothing described yet — describe some memes first",
                        Toast.LENGTH_SHORT,
                    ).show()
                } else {
                    Toast.makeText(
                        context,
                        "Exported $count described meme${if (count == 1) "" else "s"}",
                        Toast.LENGTH_SHORT,
                    ).show()
                }
            } catch (e: Exception) {
                Toast.makeText(
                    context,
                    "Export failed: ${e.message ?: e.toString()}",
                    Toast.LENGTH_SHORT,
                ).show()
            } finally {
                exporting = false
            }
        }
    }

    OutlinedButton(
        onClick = { launcher.launch("memeget-described-tags-${java.time.LocalDate.now()}.json") },
        modifier = Modifier.fillMaxWidth(),
        enabled = !exporting,
    ) {
        Text(if (exporting) "Exporting…" else "Export described tags")
    }
}
