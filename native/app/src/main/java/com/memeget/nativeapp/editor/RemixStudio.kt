package com.memeget.nativeapp.editor

import android.content.Context
import android.graphics.Bitmap
import android.net.Uri
import android.os.SystemClock
import android.util.Log
import android.widget.Toast
import androidx.activity.compose.BackHandler
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.annotation.OptIn
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.BoxWithConstraints
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ColumnScope
import androidx.compose.foundation.layout.ExperimentalLayoutApi
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.WindowInsets
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.isImeVisible
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.safeDrawingPadding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.selection.selectable
import androidx.compose.foundation.selection.toggleable
import androidx.compose.foundation.shape.RoundedCornerShape
import com.memeget.nativeapp.ui.MemegetIcons
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableFloatStateOf
import androidx.compose.runtime.mutableLongStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.runtime.snapshotFlow
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.LocalFocusManager
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.semantics.clearAndSetSemantics
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.semantics.stateDescription
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.Dp
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.memeget.nativeapp.InferenceEngine
import com.memeget.nativeapp.Meme
import com.memeget.nativeapp.LibraryFiles
import com.memeget.nativeapp.placedOnlyWhen
import expo.modules.memegetbg.MemeImageRenderer
import expo.modules.memegetbg.MemeMediaProbe
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.NonCancellable
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.collectLatest
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.File
import java.io.FileOutputStream
import java.io.IOException
import java.util.UUID
import kotlin.math.max
import kotlin.math.roundToInt

private enum class StudioExportDestination { LIBRARY, CLIPBOARD, DOWNLOADS }

internal sealed interface StudioLoadingState {
    object Probing : StudioLoadingState
    data class PromptRestore(val restored: MemeEditProject, val fresh: MemeEditProject) : StudioLoadingState
    object Ready : StudioLoadingState
    data class Error(val message: String) : StudioLoadingState
}

@OptIn(androidx.media3.common.util.UnstableApi::class)
@Composable
internal fun RemixStudio(
    meme: Meme,
    engine: InferenceEngine,
    files: LibraryFiles,
    onClose: () -> Unit,
    onSaved: (Long) -> Unit
) {
    val context = LocalContext.current
    val scope = rememberCoroutineScope()

    val sessionId = remember(meme.id, meme.uri) {
        "session_${meme.id}_${UUID.nameUUIDFromBytes(meme.uri.toByteArray(Charsets.UTF_8))}"
    }

    var loadingState by remember { mutableStateOf<StudioLoadingState>(StudioLoadingState.Probing) }
    var initialProject by remember { mutableStateOf<MemeEditProject?>(null) }
    var history by remember { mutableStateOf<ProjectHistory?>(null) }
    var sourceProbeResult by remember { mutableStateOf<MemeMediaProbe.Result?>(null) }


    // Clean expired editor assets older than 8 days
    LaunchedEffect(Unit) {
        withContext(Dispatchers.IO) {
            EditorAssetStorage.cleanExpiredAssets(context)
        }
    }
    var closing by remember { mutableStateOf(false) }
    var journaledProject by remember { mutableStateOf<MemeEditProject?>(null) }
    var draftSaveFailed by remember { mutableStateOf(false) }

    // Probe media and check draft journal on enter
    LaunchedEffect(meme.uri) {
        val probe = withContext(Dispatchers.IO) {
            try {
                MemeMediaProbe.probe(context, meme.uri)
            } catch (_: Exception) {
                null
            }
        }
        sourceProbeResult = probe

        val kind = if (meme.kind == "video" || probe?.kind == "video") MediaEditKind.VIDEO else MediaEditKind.IMAGE
        val isRotated = probe?.rotationDegrees == 90 || probe?.rotationDegrees == 270
        val w = if (isRotated) (probe?.height ?: 1080) else (probe?.width ?: 1080)
        val h = if (isRotated) (probe?.width ?: 1080) else (probe?.height ?: 1080)
        val duration = probe?.durationUs ?: (if (kind == MediaEditKind.VIDEO) 5_000_000L else null)

        val src = MemeEditSource(
            uri = meme.uri,
            name = meme.name,
            kind = kind,
            width = w,
            height = h,
            durationUs = duration
        )

        val defaultProj = if (kind == MediaEditKind.VIDEO) {
            ProjectCore.createDefaultVideoProject(src)
        } else {
            ProjectCore.createDefaultImageProject(src)
        }
        initialProject = defaultProj

        // Check for existing draft using full source identity
        val expectedIdentity = DraftJournalStore.SourceIdentity(
            uri = meme.uri,
            name = meme.name,
            kind = kind.wire,
            width = w,
            height = h,
            durationUs = duration,
            byteSize = probe?.byteSize,
            modifiedTimeMs = probe?.modifiedTimeMs
        )

        val draftResult = DraftJournalStore.restoreDraft(context, sessionId, expectedIdentity)
        if (draftResult.restored && draftResult.project != null && draftResult.project != defaultProj) {
            loadingState = StudioLoadingState.PromptRestore(draftResult.project, defaultProj)
        } else {
            // A draft equal to a fresh project carries no edits; drop it instead of
            // ambushing the next open with a pointless restore prompt.
            if (draftResult.restored) DraftJournalStore.discardDraft(context, sessionId)
            journaledProject = defaultProj
            history = createProjectHistory(defaultProj)
            loadingState = StudioLoadingState.Ready
        }
    }

    suspend fun writeDraft(project: MemeEditProject): Boolean {
        // A cancelled write may already have reached disk. Don't skip a subsequent undo to the old value.
        journaledProject = null
        val saved = if (project == initialProject) {
            DraftJournalStore.discardDraft(context, sessionId)
            true
        } else {
            DraftJournalStore.saveDraft(
                context, sessionId, project, sourceProbeResult?.byteSize, sourceProbeResult?.modifiedTimeMs
            )
        }
        if (saved) journaledProject = project
        if (!saved && !draftSaveFailed) {
            Toast.makeText(context, "Draft not saved. Check free space and try again.", Toast.LENGTH_LONG).show()
        }
        draftSaveFailed = !saved
        return saved
    }

    // Only completed gestures belong in a draft. The parent can remove this dialog during the debounce
    // (notably on rotation), so flush the latest edit before the session goes away.
    LaunchedEffect(sessionId) {
        try {
            snapshotFlow { if (closing) null else history?.let { it.transaction?.baseline ?: it.present } }
                .collectLatest { project ->
                    if (project == null || project == journaledProject) return@collectLatest
                    if (project != initialProject) delay(500)
                    if (!closing) writeDraft(project)
                }
        } finally {
            val latest = history?.let { it.transaction?.baseline ?: it.present }
            if (!closing && latest != null && latest != journaledProject) {
                withContext(NonCancellable) { writeDraft(latest) }
            }
        }
    }

    val currentHistory = history

    // Restore draft prompt dialog
    val promptState = loadingState as? StudioLoadingState.PromptRestore
    if (promptState != null) {
        AlertDialog(
            onDismissRequest = onClose,
            title = { Text("Restore previous edits?", color = Color.White, fontWeight = FontWeight.Bold) },
            text = { Text("A previous unsaved editing session for this meme was recovered.", color = Color(0xFF8B949E)) },
            confirmButton = {
                Button(
                    onClick = {
                        journaledProject = promptState.restored
                        history = createProjectHistory(promptState.restored)
                        loadingState = StudioLoadingState.Ready
                    },
                    colors = ButtonDefaults.buttonColors(containerColor = Color(0xFFD8FF4A))
                ) {
                    Text("Restore", color = Color.Black, fontWeight = FontWeight.Bold)
                }
            },
            dismissButton = {
                TextButton(onClick = {
                    history = createProjectHistory(promptState.fresh)
                    loadingState = StudioLoadingState.Ready
                }) {
                    Text("Start Fresh", color = Color.White)
                }
            },
            containerColor = Color(0xFF161B22)
        )
    }

    if (loadingState is StudioLoadingState.Probing || history == null) {
        Box(
            modifier = Modifier
                .fillMaxSize()
                .background(Color(0xFF0A0B0E)),
            contentAlignment = Alignment.Center
        ) {
            CircularProgressIndicator(color = Color(0xFFD8FF4A))
        }
        return
    }

    val activeProject = currentHistory!!.present

    // UI state
    var activeTool by remember {
        mutableStateOf(if (activeProject.source.kind == MediaEditKind.VIDEO) "timeline" else "text")
    }
    var selectedLayerId by remember { mutableStateOf<String?>(null) }
    var beforeMode by remember { mutableStateOf(false) }
    var playheadUs by remember { mutableLongStateOf(0L) }
    var isPlaying by remember { mutableStateOf(false) }
    var drawSettings by remember { mutableStateOf(DrawSettings()) }
    var drawOpacity by remember { mutableFloatStateOf(1f) }
    var manualOcrMode by remember { mutableStateOf(false) }
    var manualOcrRegion by remember {
        mutableStateOf(NormalizedRect(0.2f, 0.2f, 0.6f, 0.15f))
    }
    var maskStrokes by remember { mutableStateOf<List<MaskStroke>>(emptyList()) }
    var maskBrushWidth by remember { mutableFloatStateOf(0.04f) }
    var maskErase by remember { mutableStateOf(false) }

    // Export dialog & state
    var showExportDialog by remember { mutableStateOf(false) }
    var isExporting by remember { mutableStateOf(false) }
    var exportProgress by remember { mutableFloatStateOf(0f) }
    var exportStage by remember { mutableStateOf("exporting") }
    var exportJob by remember { mutableStateOf<Job?>(null) }
    var showDiscardConfirmDialog by remember { mutableStateOf(false) }
    var panelExpanded by remember { mutableStateOf(true) }
    val focusManager = LocalFocusManager.current
    val stickerPickerLauncher = rememberLauncherForActivityResult(ActivityResultContracts.GetContent()) { uri ->
        if (uri != null) {
            scope.launch {
                try {
                    val copiedUri = withContext(Dispatchers.IO) {
                        EditorAssetStorage.copyAssetToEditorStorage(context, uri)
                    }
                    val layer = MemeEditLayer.Media(
                        id = "media_${System.currentTimeMillis()}",
                        assetUri = copiedUri.toString(),
                        keyframes = listOf(TransformKeyframe(center = NormalizedPoint(0.5f, 0.5f), scale = 1f))
                    )
                    val live = checkNotNull(history)
                    if (live.present.layers.size >= ProjectLimits.MAX_LAYERS) {
                        Toast.makeText(context, "Layer limit reached. Delete a layer first.", Toast.LENGTH_LONG).show()
                    } else {
                        history = applyProjectAction(live, ProjectAction.AddLayer(layer))
                        selectedLayerId = layer.id
                        beforeMode = false
                    }
                } catch (cancelled: CancellationException) {
                    throw cancelled
                } catch (e: Exception) {
                    withContext(Dispatchers.Main) {
                        Toast.makeText(context, "Failed to load sticker: ${e.message}", Toast.LENGTH_SHORT).show()
                    }
                }
            }
        }
    }

    fun exportTo(destination: StudioExportDestination) {
        if (isExporting) return
        isExporting = true
        exportProgress = 0f
        exportStage = "rendering"
        exportJob = scope.launch {
            var renderedFile: File? = null
            try {
                val output = renderOutputMedia(context, activeProject) { progress ->
                    exportProgress = progress.fraction
                    exportStage = progress.stage
                }
                renderedFile = output
                val uri = Uri.fromFile(output).toString()
                val name = "Remix_${meme.name.substringBeforeLast('.')}.${output.extension}"
                val isVideo = activeProject.source.kind == MediaEditKind.VIDEO
                when (destination) {
                    StudioExportDestination.LIBRARY -> {
                        val savedId = files.saveNew(uri, name, if (isVideo) "video" else "image")
                        closing = true
                        withContext(NonCancellable) { DraftJournalStore.discardDraft(context, sessionId) }
                        showExportDialog = false
                        onSaved(savedId)
                    }
                    StudioExportDestination.CLIPBOARD -> {
                        files.copyToClipboard(uri, name)
                        showExportDialog = false
                        val message = if (isVideo) "Video copied — paste in apps that accept videos"
                            else "Meme copied — paste it in another app"
                        Toast.makeText(context, message, Toast.LENGTH_SHORT).show()
                    }
                    StudioExportDestination.DOWNLOADS -> {
                        files.exportToDownloads(uri, name, if (isVideo) "video/mp4" else "image/png")
                        showExportDialog = false
                        Toast.makeText(context, "Exported to Downloads", Toast.LENGTH_SHORT).show()
                    }
                }
            } catch (cancelled: CancellationException) {
                throw cancelled
            } catch (failure: Exception) {
                Toast.makeText(context, "Export failed: ${failure.message}", Toast.LENGTH_LONG).show()
            } finally {
                withContext(NonCancellable + Dispatchers.IO) { renderedFile?.delete() }
                isExporting = false
            }
        }
    }

    fun exitStudio(discard: Boolean) {
        if (closing) return
        val project = checkNotNull(history).present
        closing = true
        scope.launch {
            val saved = withContext(NonCancellable) {
                if (discard) {
                    DraftJournalStore.discardDraft(context, sessionId)
                    true
                } else {
                    // Explicit Keep also renews an older restored draft's expiry.
                    (project == initialProject && project == journaledProject) || writeDraft(project)
                }
            }
            if (saved && (discard || history?.present == project)) {
                onClose()
            } else {
                closing = false
                showDiscardConfirmDialog = true
            }
        }
    }

    fun requestExit() {
        focusManager.clearFocus()
        if (checkNotNull(history).present != initialProject) showDiscardConfirmDialog = true
        else exitStudio(discard = false)
    }

    fun togglePanel() {
        focusManager.clearFocus()
        panelExpanded = !panelExpanded
    }

    BackHandler {
        when {
            closing -> Unit
            isExporting -> {
                exportJob?.cancel()
                showExportDialog = false
            }
            beforeMode -> beforeMode = false
            panelExpanded -> togglePanel()
            else -> requestExit()
        }
    }

    if (showDiscardConfirmDialog) {
        AlertDialog(
            onDismissRequest = { if (!closing) showDiscardConfirmDialog = false },
            title = { Text("Exit Editor", color = Color.White, fontWeight = FontWeight.Bold) },
            text = {
                Text(
                    if (draftSaveFailed) "Draft not saved. Check free space and try again, or keep editing."
                    else "Keep a draft for next time or discard your edits?",
                    color = if (draftSaveFailed) Color(0xFFFF5252) else Color(0xFF8B949E)
                )
            },
            confirmButton = {
                Button(
                    onClick = { exitStudio(discard = false) },
                    enabled = !closing,
                    modifier = Modifier.heightIn(min = 48.dp),
                    colors = ButtonDefaults.buttonColors(containerColor = Color(0xFFD8FF4A))
                ) {
                    Text("Keep Draft & Exit", color = Color.Black, fontWeight = FontWeight.Bold)
                }
            },
            dismissButton = {
                TextButton(
                    onClick = { showDiscardConfirmDialog = false },
                    enabled = !closing,
                    modifier = Modifier.heightIn(min = 48.dp)
                ) {
                    Text("Keep Editing", color = Color.White)
                }
                TextButton(
                    onClick = { exitStudio(discard = true) },
                    enabled = !closing,
                    modifier = Modifier.heightIn(min = 48.dp)
                ) {
                    Text("Discard", color = Color(0xFFFF5252))
                }
            },
            containerColor = Color(0xFF161B22)
        )
    }

    // Export Sheet / Dialog
    if (showExportDialog) {
        AlertDialog(
            onDismissRequest = { if (!isExporting) showExportDialog = false },
            title = {
                Text(
                    if (isExporting) "Rendering your remix" else "Export Meme",
                    color = Color.White,
                    fontWeight = FontWeight.Bold
                )
            },
            text = {
                Column(verticalArrangement = Arrangement.spacedBy(10.dp)) {
                    if (isExporting) {
                        CircularProgressIndicator(
                            progress = { exportProgress },
                            color = Color(0xFFD8FF4A),
                            modifier = Modifier.align(Alignment.CenterHorizontally).padding(16.dp)
                        )
                        Text(
                            "$exportStage (${(exportProgress * 100).roundToInt()}%)",
                            color = Color(0xFF8B949E),
                            fontSize = 13.sp,
                            modifier = Modifier.align(Alignment.CenterHorizontally)
                        )
                    } else {
                        Text("Choose how you want to export this meme:", color = Color(0xFF8B949E), fontSize = 13.sp)

                        Button(
                            onClick = { exportTo(StudioExportDestination.LIBRARY) },
                            modifier = Modifier.fillMaxWidth(),
                            colors = ButtonDefaults.buttonColors(containerColor = Color(0xFFD8FF4A))
                        ) {
                            Text("Save to Library", color = Color.Black, fontWeight = FontWeight.Bold)
                        }

                        OutlinedButton(
                            onClick = { exportTo(StudioExportDestination.CLIPBOARD) },
                            modifier = Modifier.fillMaxWidth(),
                            colors = ButtonDefaults.outlinedButtonColors(contentColor = Color.White)
                        ) {
                            Text("Copy to Clipboard")
                        }

                        OutlinedButton(
                            onClick = { exportTo(StudioExportDestination.DOWNLOADS) },
                            modifier = Modifier.fillMaxWidth(),
                            colors = ButtonDefaults.outlinedButtonColors(contentColor = Color.White)
                        ) {
                            Text("Save to Downloads")
                        }
                    }
                }
            },
            confirmButton = {},
            dismissButton = {
                TextButton(onClick = {
                    if (isExporting) {
                        exportJob?.cancel()
                    }
                    showExportDialog = false
                }) {
                    Text(if (isExporting) "Cancel Export" else "Cancel", color = Color.White)
                }
            },
            containerColor = Color(0xFF161B22)
        )
    }

    StudioLayout { panelHeight, compactInput ->
        // --- 1. Top Header Bar ---
        if (!compactInput) Row(
            modifier = Modifier
                .fillMaxWidth()
                .background(Color(0xFF161B22))
                .padding(horizontal = 8.dp, vertical = 6.dp),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.SpaceBetween
        ) {
            IconButton(onClick = { requestExit() }, enabled = !closing, modifier = Modifier.size(48.dp)) {
                Icon(MemegetIcons.Close, contentDescription = "Close editor", tint = Color.White)
            }

            Box(
                modifier = Modifier
                    .clip(RoundedCornerShape(6.dp))
                    .background(if (beforeMode) Color(0xFFD8FF4A) else Color(0xFF21262D))
                    .toggleable(value = beforeMode, role = Role.Button) {
                        focusManager.clearFocus()
                        beforeMode = it
                    }
                    .heightIn(min = 48.dp)
                    .padding(horizontal = 10.dp, vertical = 6.dp),
                contentAlignment = Alignment.Center
            ) {
                Text(
                    if (beforeMode) "ORIGINAL" else "BEFORE",
                    color = if (beforeMode) Color.Black else Color.White,
                    fontSize = 11.sp,
                    fontWeight = FontWeight.Bold
                )
            }

            // Export / Save Button
            Button(
                onClick = { showExportDialog = true },
                colors = ButtonDefaults.buttonColors(containerColor = Color(0xFFD8FF4A)),
                shape = RoundedCornerShape(8.dp)
            ) {
                Text("Export", color = Color.Black, fontWeight = FontWeight.Bold, fontSize = 13.sp)
            }
        }

        // --- 2. Center Canvas Area ---
        Box(
            modifier = Modifier
                .weight(1f)
                .fillMaxWidth()
        ) {
            StudioCanvas(
                project = activeProject,
                playheadUs = playheadUs,
                selectedLayerId = selectedLayerId,
                activeTool = activeTool,
                beforeMode = beforeMode,
                drawSettings = drawSettings,
                manualCrop = activeTool == "transform",
                manualOcrRegion = if (manualOcrMode) manualOcrRegion else null,
                isPlaying = isPlaying,
                onTogglePlayback = { isPlaying = !isPlaying },
                onSeekPlayhead = { playheadUs = it },
                onBeginTransaction = { history = beginProjectTransaction(checkNotNull(history)) },
                onCommitTransaction = { history = commitProjectTransaction(checkNotNull(history)) },
                onCancelTransaction = { history = cancelProjectTransaction(checkNotNull(history)) },
                onUpdateLayer = { updated ->
                    history = applyProjectAction(checkNotNull(history), ProjectAction.UpdateLayer(updated))
                },
                onSelectLayer = { id ->
                    if (id != selectedLayerId) focusManager.clearFocus()
                    selectedLayerId = id
                    val canExpandTextPanel = !panelExpanded && activeTool == "text" && id != null
                    if (canExpandTextPanel && activeProject.layers.any { it.id == id && it is MemeEditLayer.Text }) {
                        panelExpanded = true
                    }
                },
                onUpdateBase = { updatedBase ->
                    history = applyProjectAction(checkNotNull(history), ProjectAction.SetBaseTransform(updatedBase))
                },
                onStartDrawStroke = { startPt ->
                    val liveHistory = checkNotNull(history)
                    val drawLayer = liveHistory.present.layers.find { it is MemeEditLayer.Draw } as? MemeEditLayer.Draw
                        ?: MemeEditLayer.Draw(
                            id = "draw_${System.currentTimeMillis()}",
                            elements = emptyList(),
                            opacity = drawOpacity
                        )
                    val hasLayer = liveHistory.present.layers.any { it.id == drawLayer.id }
                    val newElem = DrawElement(
                        shape = drawSettings.shape,
                        color = drawSettings.color,
                        strokeScale = drawSettings.strokeScale,
                        points = listOf(startPt),
                        filled = drawSettings.filled
                    )
                    val updatedLayer = drawLayer.copy(elements = drawLayer.elements + newElem)
                    history = if (hasLayer) {
                        applyProjectAction(liveHistory, ProjectAction.UpdateLayer(updatedLayer))
                    } else {
                        applyProjectAction(liveHistory, ProjectAction.AddLayer(updatedLayer))
                    }
                },
                onUpdateDrawStroke = { currentPt ->
                    val liveHistory = checkNotNull(history)
                    val drawLayer = liveHistory.present.layers.find { it is MemeEditLayer.Draw } as? MemeEditLayer.Draw
                    if (drawLayer != null && drawLayer.elements.isNotEmpty()) {
                        val lastElem = drawLayer.elements.last()
                        val updatedElem = if (drawSettings.shape == DrawShape.FREE) {
                            val newPts = DrawToolCore.appendFreehandPoint(lastElem.points, currentPt)
                            lastElem.copy(points = newPts)
                        } else {
                            val startPt = lastElem.points.firstOrNull() ?: currentPt
                            lastElem.copy(points = listOf(startPt, currentPt))
                        }
                        val updatedElements = drawLayer.elements.dropLast(1) + updatedElem
                        history = applyProjectAction(liveHistory, ProjectAction.UpdateLayer(drawLayer.copy(elements = updatedElements)))
                    }
                },
                onAppendDrawPoint = { pt ->
                    val liveHistory = checkNotNull(history)
                    val drawLayer = liveHistory.present.layers.find { it is MemeEditLayer.Draw } as? MemeEditLayer.Draw
                    if (drawLayer != null && drawLayer.elements.isNotEmpty()) {
                        val lastElem = drawLayer.elements.last()
                        val newPts = DrawToolCore.appendFreehandPoint(lastElem.points, pt)
                        val updatedElements = drawLayer.elements.dropLast(1) + lastElem.copy(points = newPts)
                        history = applyProjectAction(liveHistory, ProjectAction.UpdateLayer(drawLayer.copy(elements = updatedElements)))
                    }
                },
                onUpdateManualOcrRegion = { manualOcrRegion = it },
                maskStrokes = if (activeTool == "remove") maskStrokes else null,
                maskBrushWidth = maskBrushWidth,
                maskErase = maskErase,
                onAddMaskStroke = { maskStrokes = maskStrokes + it }
            )
        }

        // --- 3. Active Tool Panel / Drawer ---
        StudioDrawer(activeTool, panelExpanded, panelHeight) { tool ->
            when (tool) {
                "text" -> {
                    val sel = activeProject.layers.find { it.id == selectedLayerId } as? MemeEditLayer.Text
                    TextInspectorPanel(
                        canAddLayer = activeProject.layers.size < ProjectLimits.MAX_LAYERS,
                        selectedLayer = sel,
                        onUpdateLayer = { updated ->
                            history = applyProjectAction(currentHistory, ProjectAction.UpdateLayer(updated))
                        },
                        onAddTextLayer = {
                            val nextId = "text_${System.currentTimeMillis()}"
                            val newLayer = MemeEditLayer.Text(
                                id = nextId,
                                text = "TAP TO EDIT",
                                width = 0.88f,
                                fontSize = 0.118f,
                                style = TextStyle(preset = "impact")
                            )
                            history = applyProjectAction(checkNotNull(history), ProjectAction.AddLayer(newLayer))
                            selectedLayerId = nextId
                            beforeMode = false
                            isPlaying = false
                        },
                        onDuplicateLayer = {
                            sel?.let {
                                val dupId = "${it.id}_dup_${System.currentTimeMillis()}"
                                history = applyProjectAction(currentHistory, ProjectAction.DuplicateLayer(it.id, dupId))
                                selectedLayerId = dupId
                            }
                        },
                        onDeleteLayer = {
                            sel?.let {
                                history = applyProjectAction(currentHistory, ProjectAction.RemoveLayer(it.id))
                                selectedLayerId = null
                            }
                        }
                    )
                }
                "transform" -> {
                    TransformInspectorPanel(
                        base = activeProject.base,
                        sourceWidth = activeProject.source.width,
                        sourceHeight = activeProject.source.height,
                        onUpdateBase = { newBase ->
                            history = applyProjectAction(currentHistory, ProjectAction.SetBaseTransform(newBase))
                        }
                    )
                }
                "draw" -> {
                    val drawing = activeProject.layers.firstOrNull { it is MemeEditLayer.Draw } as? MemeEditLayer.Draw
                    DrawToolPanel(
                        settings = drawSettings,
                        strokeCount = drawing?.elements?.size ?: 0,
                        drawingInProgress = currentHistory.transaction != null,
                        opacity = drawing?.opacity ?: drawOpacity,
                        onChangeSettings = { drawSettings = it },
                        onChangeOpacity = { newOp ->
                            drawOpacity = newOp
                            val drawLayer = activeProject.layers.find { it is MemeEditLayer.Draw } as? MemeEditLayer.Draw
                            if (drawLayer != null) {
                                history = applyProjectAction(currentHistory, ProjectAction.SetDrawOpacity(drawLayer.id, newOp))
                            }
                        },
                        onUndoLast = {
                            if (drawing != null) {
                                history = applyProjectAction(currentHistory, ProjectAction.SetDrawElements(drawing.id, drawing.elements.dropLast(1)))
                            }
                        },
                        onClearAll = {
                            if (drawing != null) {
                                history = applyProjectAction(currentHistory, ProjectAction.SetDrawElements(drawing.id, emptyList()))
                            }
                        }
                    )
                }
                "replace-text" -> {
                    TextReplaceToolPanel(
                        sourceUri = activeProject.materializedSourceUri ?: activeProject.source.uri,
                        engine = engine,
                        base = activeProject.base,
                        manualMode = manualOcrMode,
                        manualRegion = manualOcrRegion,
                        onToggleManualMode = { manualOcrMode = it },
                        onUpdateManualRegion = { manualOcrRegion = it },
                        onApplyCover = { rect, color ->
                            val layer = MemeEditLayer.Cover(
                                id = "cover_${System.currentTimeMillis()}",
                                rect = rect,
                                mode = "solid",
                                color = color
                            )
                            history = applyProjectAction(currentHistory, ProjectAction.AddLayer(layer))
                            Toast.makeText(context, "Cover applied", Toast.LENGTH_SHORT).show()
                        },
                        onApplyPixelate = { rect, pxSize ->
                            val layer = MemeEditLayer.Cover(
                                id = "pixelate_${System.currentTimeMillis()}",
                                rect = rect,
                                mode = "pixelate",
                                pixelSize = pxSize
                            )
                            history = applyProjectAction(currentHistory, ProjectAction.AddLayer(layer))
                            Toast.makeText(context, "Pixelation applied", Toast.LENGTH_SHORT).show()
                        },
                        onApplyReplace = { rect, coverCol, repText, inferred ->
                            val cover = MemeEditLayer.Cover(
                                id = "cover_${System.currentTimeMillis()}",
                                rect = rect,
                                mode = "solid",
                                color = coverCol
                            )
                            val textStyle = inferred?.let {
                                TextStyle(
                                    preset = it.preset,
                                    color = it.color,
                                    outlineColor = it.outlineColor,
                                    outlineScale = it.outlineScale,
                                    uppercase = it.uppercase
                                )
                            } ?: TextStyle(preset = "impact")

                            val textLayer = MemeEditLayer.Text(
                                id = "text_${System.currentTimeMillis()}",
                                text = repText,
                                width = rect.width.coerceIn(ProjectLimits.MIN_TEXT_WRAP_WIDTH, ProjectLimits.MAX_TEXT_WRAP_WIDTH),
                                fontSize = inferred?.fontSize ?: 0.08f,
                                style = textStyle,
                                keyframes = listOf(TransformKeyframe(
                                    center = NormalizedPoint(rect.x + rect.width / 2f, rect.y + rect.height / 2f)
                                ))
                            )
                            history = applyProjectAction(currentHistory, ProjectAction.AddLayers(listOf(cover, textLayer)))
                            selectedLayerId = textLayer.id
                            Toast.makeText(context, "Text replaced", Toast.LENGTH_SHORT).show()
                        }
                    )
                }
                "remove" -> {
                    LogoRemoveToolPanel(
                        isVideo = activeProject.source.kind == MediaEditKind.VIDEO,
                        hasPaint = maskStrokes.any { !it.erase },
                        brushWidth = maskBrushWidth,
                        onBrushWidth = { maskBrushWidth = it },
                        erase = maskErase,
                        onErase = { maskErase = it },
                        onClear = { maskStrokes = emptyList() },
                        onFindLogo = {
                            isPlaying = false
                            val project = activeProject
                            val uri = project.materializedSourceUri ?: project.source.uri
                            val boxes = if (project.source.kind == MediaEditKind.VIDEO) {
                                LogoFinder.inVideo(context, engine, uri, playheadUs)
                            } else {
                                LogoFinder.inImage(engine, uri)
                            }
                            val (workW, workH) = ProjectCore.visibleImageDimensions(project.source.width, project.source.height, project.base)
                            val strokes = boxes.map { LogoMask.strokeCovering(LogoTracker.sourceRectToWorking(it, project.base), workW, workH) }
                            maskStrokes = maskStrokes + strokes
                            strokes.size
                        },
                        onRemove = { track, report ->
                            isPlaying = false
                            val project = activeProject
                            val atUs = playheadUs
                            val uri = project.materializedSourceUri ?: project.source.uri
                            report("Finding the logo…", 0f)
                            val startedMs = SystemClock.uptimeMillis()
                            val built = LogoMask.build(context, project, maskStrokes, atUs)
                                ?: throw IOException("Paint over the logo first")
                            val maskMs = SystemClock.uptimeMillis() - startedMs
                            report("Getting the fill model…", 0f)
                            var fallbackNote: String? = null
                            val inpainter = try {
                                MiganInpainter.open(engine.inpaintModel())
                            } catch (cancelled: CancellationException) {
                                throw cancelled
                            } catch (failure: Exception) {
                                fallbackNote = "Detailed fill unavailable (${failure.message ?: "model error"}); used the simple fill"
                                null
                            }
                            val modelMs = SystemClock.uptimeMillis() - startedMs - maskMs
                            val layer = try {
                                if (project.source.kind == MediaEditKind.VIDEO) {
                                    val trackingStartedMs = SystemClock.uptimeMillis()
                                    val followed = if (track) {
                                        LogoTracker.track(
                                            context = context,
                                            uri = uri,
                                            base = project.base,
                                            sourceRect = built.sourceRect,
                                            mask = built.trackPixels,
                                            maskWidth = built.width,
                                            maskHeight = built.height,
                                            atSourceUs = atUs,
                                            onProgress = { report("Tracking", it) }
                                        )
                                    } else {
                                        LogoTracker.fixed(context, uri, built.sourceRect)
                                    }
                                    Log.i(
                                        "LogoFill",
                                        "mask $maskMs ms, fill model opened in $modelMs ms, " +
                                            "tracking ${SystemClock.uptimeMillis() - trackingStartedMs} ms"
                                    )
                                    val patchUri = LogoFill.video(
                                        context, uri, followed, built.pixels, built.width, built.height, inpainter
                                    ) { report("Rebuilding the background", it) }
                                    MemeEditLayer.Cover(
                                        id = "remove_${System.currentTimeMillis()}",
                                        rect = built.workingRect,
                                        mode = "remove",
                                        corrections = followed.corrections,
                                        maskUri = built.uri,
                                        patchUri = patchUri
                                    )
                                } else {
                                    val patchUri = inpainter?.let {
                                        report("Rebuilding the background", 0.5f)
                                        val picture = withContext(Dispatchers.IO) {
                                            VideoBackgroundEffect.decodeOrientedBitmap(context, uri, 4096)
                                        }
                                        try {
                                            LogoFill.image(context, picture, built.sourceRect, built.pixels, built.width, built.height, it)
                                        } finally {
                                            picture.recycle()
                                        }
                                    }
                                    MemeEditLayer.Cover(
                                        id = "remove_${System.currentTimeMillis()}",
                                        rect = built.workingRect,
                                        mode = "remove",
                                        maskUri = built.uri,
                                        patchUri = patchUri
                                    )
                                }
                            } finally {
                                inpainter?.close()
                            }
                            // This takes a while; add to the history as it is now, not as it was at the start.
                            history = applyProjectAction(checkNotNull(history), ProjectAction.AddLayer(layer))
                            maskStrokes = emptyList()
                            Toast.makeText(context, fallbackNote ?: "Logo removed", Toast.LENGTH_LONG).show()
                        }
                    )
                }
                "subject" -> {
                    SubjectCutoutToolPanel(
                        sourceUri = activeProject.materializedSourceUri ?: activeProject.source.uri,
                        engine = engine,
                        backgroundSpec = activeProject.background,
                        onUpdateBackground = { newBg ->
                            history = applyProjectAction(checkNotNull(history), ProjectAction.SetBackground(newBg))
                        },
                        onAddCutoutLayer = addCutout@ { result, subjectIdx, outline, shadow, duplicate ->
                            val cutout = if (subjectIdx != null && subjectIdx in result.subjects.indices) {
                                result.subjects[subjectIdx]
                            } else {
                                result.combined
                            }
                            if (cutout == null || cutout.cutoutUri.isBlank() || cutout.bounds.width <= 0 || cutout.bounds.height <= 0) {
                                Toast.makeText(context, "No subject cutout was produced", Toast.LENGTH_LONG).show()
                                return@addCutout
                            }
                            val live = checkNotNull(history)
                            val required = if (duplicate) 2 else 1
                            if (live.present.layers.size + required > ProjectLimits.MAX_LAYERS) {
                                Toast.makeText(context, "Not enough layer slots. Delete a layer first.", Toast.LENGTH_LONG).show()
                                return@addCutout
                            }
                            val sourceCenter = NormalizedPoint(
                                (cutout.bounds.x + cutout.bounds.width / 2).toFloat(),
                                (cutout.bounds.y + cutout.bounds.height / 2).toFloat()
                            )
                            val center = ProjectCore.sourceToWorking(sourceCenter, activeProject.base)
                            val (displayW, displayH) = ProjectCore.visibleImageDimensions(
                                activeProject.source.width, activeProject.source.height, activeProject.base
                            )
                            val bounds = NormalizedRect(
                                0f, 0f,
                                cutout.bounds.width.toFloat() * activeProject.source.width / displayW,
                                cutout.bounds.height.toFloat() * activeProject.source.height / displayH
                            )
                            val mainLayer = MemeEditLayer.Subject(
                                id = "subject_${System.currentTimeMillis()}",
                                bounds = bounds,
                                subjectIndex = subjectIdx,
                                maskTrackId = result.requestId,
                                cutoutUri = cutout.cutoutUri,
                                keyframes = listOf(TransformKeyframe(
                                    center = center,
                                    rotationDegrees = activeProject.base.rotation.degrees.toFloat()
                                )),
                                outlineColor = "#FFFFFF",
                                outlineScale = outline,
                                shadowScale = shadow
                            )
                            if (duplicate) {
                                val duplicateLayer = MemeEditLayer.Subject(
                                    id = "subject_dup_${System.currentTimeMillis()}",
                                    bounds = bounds,
                                    subjectIndex = subjectIdx,
                                    maskTrackId = result.requestId,
                                    cutoutUri = cutout.cutoutUri,
                                    keyframes = listOf(TransformKeyframe(
                                        center = ProjectCore.clampNormalizedPoint(NormalizedPoint(center.x + 0.04f, center.y + 0.04f)),
                                        rotationDegrees = activeProject.base.rotation.degrees.toFloat()
                                    )),
                                    outlineColor = "#FFFFFF",
                                    outlineScale = outline,
                                    shadowScale = 0f
                                )
                                history = applyProjectAction(live, ProjectAction.AddLayers(listOf(duplicateLayer, mainLayer)))
                            } else {
                                history = applyProjectAction(live, ProjectAction.AddLayer(mainLayer))
                            }
                            selectedLayerId = mainLayer.id
                            Toast.makeText(context, "Cutout added as layer", Toast.LENGTH_SHORT).show()
                        }
                    )
                }
                "layers" -> {
                    LayersListPanel(
                        layers = activeProject.layers,
                        selectedLayerId = selectedLayerId,
                        onSelectLayer = { selectedLayerId = it },
                        onMoveLayer = { layerId, toIndex ->
                            history = applyProjectAction(currentHistory, ProjectAction.MoveLayer(layerId, toIndex))
                        },
                        onDuplicateLayer = { layerId ->
                            val dupId = "${layerId}_dup_${System.currentTimeMillis()}"
                            history = applyProjectAction(currentHistory, ProjectAction.DuplicateLayer(layerId, dupId))
                            selectedLayerId = dupId
                        },
                        onDeleteLayer = { layerId ->
                            history = applyProjectAction(currentHistory, ProjectAction.RemoveLayer(layerId))
                            if (selectedLayerId == layerId) selectedLayerId = null
                        }
                    )
                }
                "timeline" -> {
                    VideoTimelinePanel(
                        project = activeProject,
                        playheadUs = playheadUs,
                        onScrubPlayhead = { playheadUs = it },
                        onSplitAtPlayhead = {
                            val duration = activeProject.source.durationUs ?: 1_000_000L
                            val ranges = activeProject.video?.retainedRanges ?: listOf(TimeRangeUs(0L, duration))
                            val nextRanges = mutableListOf<TimeRangeUs>()
                            for (r in ranges) {
                                if (playheadUs > r.startUs + 50_000L && playheadUs < r.endUs - 50_000L) {
                                    nextRanges.add(TimeRangeUs(r.startUs, playheadUs))
                                    nextRanges.add(TimeRangeUs(playheadUs, r.endUs))
                                } else {
                                    nextRanges.add(r)
                                }
                            }
                            history = applyProjectAction(currentHistory, ProjectAction.SetVideoRanges(nextRanges))
                        },
                        onTrimRange = { idx, start, end ->
                            val ranges = activeProject.video?.retainedRanges?.toMutableList() ?: mutableListOf()
                            if (idx in ranges.indices) {
                                ranges[idx] = TimeRangeUs(start, end)
                                history = applyProjectAction(currentHistory, ProjectAction.SetVideoRanges(ranges))
                            }
                        },
                        onRemoveSegment = { idx ->
                            val ranges = activeProject.video?.retainedRanges?.toMutableList() ?: mutableListOf()
                            if (idx in ranges.indices && ranges.size > 1) {
                                ranges.removeAt(idx)
                                history = applyProjectAction(currentHistory, ProjectAction.SetVideoRanges(ranges))
                            }
                        },
                        onAddCardWithContent = { text, bgColor, durUs ->
                            val cardFile = File(context.cacheDir, "card_${System.currentTimeMillis()}.png")
                            val bmp = Bitmap.createBitmap(800, 600, Bitmap.Config.ARGB_8888)
                            val canvas = android.graphics.Canvas(bmp)
                            val bgPaint = android.graphics.Paint().apply {
                                color = try { android.graphics.Color.parseColor(bgColor) } catch (_: Exception) { android.graphics.Color.BLACK }
                                style = android.graphics.Paint.Style.FILL
                            }
                            canvas.drawRect(0f, 0f, 800f, 600f, bgPaint)
                            val textPaint = android.text.TextPaint(android.graphics.Paint.ANTI_ALIAS_FLAG).apply {
                                color = android.graphics.Color.WHITE
                                textSize = 52f
                                textAlign = android.graphics.Paint.Align.CENTER
                            }
                            canvas.drawText(text, 400f, 320f, textPaint)
                            FileOutputStream(cardFile).use { out ->
                                bmp.compress(Bitmap.CompressFormat.PNG, 100, out)
                            }
                            bmp.recycle()
                            val card = InsertedCard(
                                uri = cardFile.toURI().toString(),
                                atUs = playheadUs,
                                durationUs = durUs
                            )
                            history = applyProjectAction(currentHistory, ProjectAction.AddInsertedCard(card))
                            Toast.makeText(context, "Title card added", Toast.LENGTH_SHORT).show()
                        }
                    )
                }
                "frames" -> {
                    VideoFrameStripPanel(
                        playheadUs = playheadUs,
                        durationUs = activeProject.source.durationUs ?: 1_000_000L,
                        sourceUri = activeProject.materializedSourceUri ?: activeProject.source.uri,
                        sourceFrameRate = sourceProbeResult?.frameRate,
                        onSeekFrame = { playheadUs = it }
                    )
                }
                "motion" -> {
                    val sel = activeProject.layers.find { it.id == selectedLayerId }
                    VideoMotionToolPanel(
                        selectedLayer = sel,
                        playheadUs = playheadUs,
                        durationUs = activeProject.source.durationUs ?: 1_000_000L,
                        onAddKeyframe = {
                            sel?.let {
                                val updated = ProjectCore.upsertKeyframeAtPlayhead(it, playheadUs)
                                history = applyProjectAction(currentHistory, ProjectAction.UpdateLayer(updated))
                            }
                        },
                        onRemoveKeyframe = {
                            if (sel is MemeEditLayer.Text && sel.keyframes.size > 1) {
                                val filtered = sel.keyframes.filter { it.timeUs != playheadUs }
                                history = applyProjectAction(currentHistory, ProjectAction.UpdateLayer(sel.copy(keyframes = filtered)))
                            } else if (sel is MemeEditLayer.Subject && sel.keyframes.size > 1) {
                                val filtered = sel.keyframes.filter { it.timeUs != playheadUs }
                                history = applyProjectAction(currentHistory, ProjectAction.UpdateLayer(sel.copy(keyframes = filtered)))
                            } else if (sel is MemeEditLayer.Media && sel.keyframes.size > 1) {
                                val filtered = sel.keyframes.filter { it.timeUs != playheadUs }
                                history = applyProjectAction(currentHistory, ProjectAction.UpdateLayer(sel.copy(keyframes = filtered)))
                            }
                        },
                        onUpdateLayer = { updated ->
                            history = applyProjectAction(currentHistory, ProjectAction.UpdateLayer(updated))
                        },
                        onSeekPlayhead = { playheadUs = it }
                    )
                }
                "audio" -> {
                    val videoSpec = activeProject.video ?: VideoEditSpec()
                    VideoAudioToolPanel(
                        audioSpec = videoSpec.audio,
                        speed = videoSpec.speed,
                        musicSpec = videoSpec.music,
                        onUpdateAudio = { newAudio ->
                            history = applyProjectAction(currentHistory, ProjectAction.SetVideoAudio(newAudio.muted, newAudio.volume))
                        },
                        onUpdateSpeed = { newSpeed ->
                            history = applyProjectAction(currentHistory, ProjectAction.SetVideoSpeed(newSpeed))
                        },
                        onUpdateMusic = { newMusic ->
                            history = applyProjectAction(currentHistory, ProjectAction.SetVideoMusic(newMusic))
                        }
                    )
                }
            }
        }

        // --- 4. Bottom Tool Rail ---
        if (!compactInput) StudioToolBar(
            history = currentHistory,
            onUndo = {
                history = undoProjectHistory(checkNotNull(history))
                beforeMode = false
            },
            onRedo = {
                history = redoProjectHistory(checkNotNull(history))
                beforeMode = false
            },
            expanded = panelExpanded,
            onTogglePanel = { togglePanel() }
        ) {
            val tools = if (activeProject.source.kind == MediaEditKind.VIDEO) {
                listOf(
                    Pair("timeline", "⏱ Timeline"),
                    Pair("frames", "⊞ Frames"),
                    Pair("transform", "⌗ Crop"),
                    Pair("remove", "⌫ Remove logo"),
                    Pair("text", "A Text"),
                    Pair("draw", "✎ Draw"),
                    Pair("motion", "➚ Motion"),
                    Pair("audio", "♪ Audio"),
                    Pair("layers", "▤ Layers")
                )
            } else {
                listOf(
                    Pair("text", "A Text"),
                    Pair("draw", "✎ Draw"),
                    Pair("transform", "⌗ Transform"),
                    Pair("replace-text", "▨ Replace"),
                    Pair("remove", "⌫ Remove logo"),
                    Pair("subject", "✂ Cut out"),
                    Pair("layers", "▤ Layers")
                )
            }

            for ((toolId, label) in tools) {
                val selected = activeTool == toolId
                Box(
                    modifier = Modifier
                        .clip(RoundedCornerShape(8.dp))
                        .background(if (selected) Color(0xFFD8FF4A) else Color(0xFF21262D))
                        .selectable(selected = selected, role = Role.Tab) {
                            focusManager.clearFocus()
                            // Cropping or painting over a moving frame is a fight; freeze it first.
                            if (toolId == "transform" || toolId == "remove") isPlaying = false
                            activeTool = toolId
                            panelExpanded = true
                            beforeMode = false
                        }
                        .heightIn(min = 48.dp)
                        .padding(horizontal = 14.dp, vertical = 8.dp),
                    contentAlignment = Alignment.Center
                ) {
                    Text(
                        label,
                        modifier = Modifier.clearAndSetSemantics { contentDescription = label.substringAfter(' ') },
                        color = if (selected) Color.Black else Color.White,
                        fontSize = 12.sp,
                        fontWeight = if (selected) FontWeight.Bold else FontWeight.Normal
                    )
                }
            }

            // Sticker import button
            Box(
                modifier = Modifier
                    .clip(RoundedCornerShape(8.dp))
                    .background(Color(0xFF21262D))
                    .clickable(role = Role.Button, onClickLabel = "Add sticker") {
                        focusManager.clearFocus()
                        stickerPickerLauncher.launch("image/*")
                    }
                    .heightIn(min = 48.dp)
                    .padding(horizontal = 14.dp, vertical = 8.dp),
                contentAlignment = Alignment.Center
            ) {
                Text(
                    "★ Sticker",
                    color = Color.White,
                    fontSize = 12.sp,
                    fontWeight = FontWeight.Bold
                )
            }
        }
    }
}

@kotlin.OptIn(ExperimentalLayoutApi::class)
@Composable
private fun StudioLayout(content: @Composable ColumnScope.(Dp, Boolean) -> Unit) {
    // safeDrawing includes the IME. On a short landscape keyboard viewport, give the field both bars' space.
    BoxWithConstraints(Modifier.fillMaxSize().background(Color(0xFF0E1116)).safeDrawingPadding()) {
        val compactInput = WindowInsets.isImeVisible && maxHeight < 250.dp
        val panelHeight = if (compactInput) minOf(maxHeight, 160.dp)
            else minOf(240.dp, maxOf(96.dp, (maxHeight - 120.dp) * 0.55f))
        Column(Modifier.fillMaxSize()) { content(panelHeight, compactInput) }
    }
}

@Composable
private fun StudioDrawer(
    activeTool: String,
    expanded: Boolean,
    height: Dp,
    panel: @Composable (String) -> Unit
) {
    Surface(
        modifier = Modifier.fillMaxWidth().height(if (expanded) height else 0.dp).placedOnlyWhen(expanded),
        color = Color(0xFF161B22),
        tonalElevation = 4.dp
    ) {
        // These two panels own unfinished input and results outside project history. Keep visited panels
        // composed but unplaced, just as the library stays alive behind Settings.
        Box {
            RetainedPanel(activeTool == "replace-text") { panel("replace-text") }
            RetainedPanel(activeTool == "subject") { panel("subject") }
            if (activeTool != "replace-text" && activeTool != "subject") panel(activeTool)
        }
    }
}

@Composable
private fun RetainedPanel(visible: Boolean, content: @Composable () -> Unit) {
    var visited by remember { mutableStateOf(visible) }
    if (visible && !visited) LaunchedEffect(Unit) { visited = true }
    if (visited || visible) Box(Modifier.placedOnlyWhen(visible)) { content() }
}

@Composable
private fun StudioToolBar(
    history: ProjectHistory,
    onUndo: () -> Unit,
    onRedo: () -> Unit,
    expanded: Boolean,
    onTogglePanel: () -> Unit,
    tools: @Composable () -> Unit
) {
    Row(
        modifier = Modifier.fillMaxWidth().padding(vertical = 6.dp),
        verticalAlignment = Alignment.CenterVertically
    ) {
        HistoryButton(true, history.past.size, history.transaction == null && canUndo(history), onUndo)
        HistoryButton(false, history.future.size, canRedo(history), onRedo)
        Row(
            modifier = Modifier.weight(1f).horizontalScroll(rememberScrollState()).padding(horizontal = 6.dp),
            horizontalArrangement = Arrangement.spacedBy(6.dp)
        ) { tools() }
        IconButton(
            onClick = onTogglePanel,
            modifier = Modifier.size(48.dp).semantics {
                stateDescription = if (expanded) "Expanded" else "Collapsed"
            }
        ) {
            Icon(
                if (expanded) MemegetIcons.KeyboardArrowDown else MemegetIcons.KeyboardArrowUp,
                contentDescription = if (expanded) "Hide tool panel" else "Show tool panel",
                tint = Color.White
            )
        }
    }
}

@Composable
private fun HistoryButton(undo: Boolean, count: Int, enabled: Boolean, onClick: () -> Unit) {
    val label = if (undo) "Undo" else "Redo"
    IconButton(
        onClick = onClick,
        enabled = enabled,
        modifier = Modifier.size(48.dp).semantics {
            if (enabled) stateDescription = if (count == 1) "1 step available" else "$count steps available"
        }
    ) {
        Column(horizontalAlignment = Alignment.CenterHorizontally) {
            Icon(
                if (undo) MemegetIcons.Undo else MemegetIcons.Redo,
                contentDescription = label,
                modifier = Modifier.size(22.dp),
                tint = if (enabled) Color.White else Color(0xFF8B949E)
            )
            if (enabled) {
                Text(
                    "$count",
                    modifier = Modifier.clearAndSetSemantics {},
                    color = Color(0xFFD8FF4A),
                    fontSize = 11.sp,
                    lineHeight = 13.sp
                )
            }
        }
    }
}

private suspend fun renderOutputMedia(
    context: Context,
    project: MemeEditProject,
    onProgress: (NativeVideoComposition.ExportProgress) -> Unit
): File = withContext(Dispatchers.IO) {
    if (project.source.kind == MediaEditKind.VIDEO) {
        val outcome = NativeVideoComposition.exportVideo(
            context = context,
            project = project,
            onProgress = onProgress
        )
        outcome.file
    } else {
        val plan = RenderPlanBuilder.buildImageRenderPlan(project)
        val renderedUri = MemeImageRenderer.render(context, plan.toString())
        File(java.net.URI(renderedUri))
    }
}
