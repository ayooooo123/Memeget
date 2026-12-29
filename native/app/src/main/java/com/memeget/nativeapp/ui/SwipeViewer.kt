package com.memeget.nativeapp

import androidx.activity.compose.BackHandler
import androidx.compose.animation.core.Spring
import androidx.compose.animation.core.animate
import androidx.compose.animation.core.spring
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.gestures.Orientation
import androidx.compose.foundation.gestures.awaitEachGesture
import androidx.compose.foundation.gestures.awaitFirstDown
import androidx.compose.foundation.gestures.calculateCentroid
import androidx.compose.foundation.gestures.calculatePan
import androidx.compose.foundation.gestures.calculateZoom
import androidx.compose.foundation.gestures.draggable
import androidx.compose.foundation.gestures.rememberDraggableState
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.interaction.MutableInteractionSource
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.BoxWithConstraints
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.aspectRatio
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.pager.HorizontalPager
import androidx.compose.foundation.pager.PagerState
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.IconButtonDefaults
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.derivedStateOf
import androidx.compose.runtime.getValue
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.key
import androidx.compose.runtime.mutableFloatStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.blur
import androidx.compose.ui.draw.clip
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.TransformOrigin
import androidx.compose.ui.graphics.graphicsLayer
import androidx.compose.ui.input.nestedscroll.NestedScrollConnection
import androidx.compose.ui.input.nestedscroll.NestedScrollSource
import androidx.compose.ui.input.nestedscroll.nestedScroll
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.semantics.LiveRegionMode
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.liveRegion
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.semantics.stateDescription
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.Velocity
import androidx.compose.ui.unit.dp
import coil.compose.AsyncImage
import coil.request.ImageRequest
import com.memeget.nativeapp.data.SearchText
import com.memeget.nativeapp.ui.MemegetIcons
import kotlinx.coroutines.Job
import kotlinx.coroutines.launch

/** The open sheet covers this much of the screen; the meme shrinks into the space above it. */
private const val SHEET_FRACTION = 0.78f
/** A fling faster than this (px/s) opens, closes or dismisses regardless of how far it travelled. */
private const val FLING_VELOCITY = 1200f

/**
 * The viewer's frame: the current meme on a card over a blurred copy of itself, a swipe to the next or previous
 * meme, and details behind a sheet. The dock works even when the image or video owns the touch gestures.
 */
@Composable
internal fun SwipeViewerFrame(
    pages: List<Meme>,
    pagerState: PagerState,
    current: Meme,
    title: String,
    settled: Boolean,
    quickActions: @Composable () -> Unit,
    onClose: () -> Unit,
    topActions: @Composable () -> Unit,
    sheetContent: @Composable () -> Unit,
    /** The search or quoted line the viewer was opened for: a video starts near where it's said. */
    searchText: String = "",
    /** Each change closes the sheet. */
    closeSheetSignal: Int = 0,
) {
    val density = LocalDensity.current
    val scope = rememberCoroutineScope()
    BoxWithConstraints(Modifier.fillMaxSize().background(Color.Black)) {
        val screenHeight = constraints.maxHeight.toFloat()
        val wide = maxWidth >= 600.dp
        val dockHeight = if (wide) 64.dp else 116.dp
        val sheetHeight = (maxHeight * SHEET_FRACTION).coerceAtMost(maxHeight - 64.dp).coerceAtLeast(dockHeight)
        val closedOffset = with(density) { (sheetHeight - dockHeight).toPx() }.coerceAtLeast(1f)
        var sheetOpen by rememberSaveable { mutableStateOf(false) }
        var sheetOffset by remember(closedOffset) { mutableFloatStateOf(if (sheetOpen) 0f else closedOffset) }
        var dismissOffset by remember(closedOffset) { mutableFloatStateOf(0f) }
        var settleJob by remember { mutableStateOf<Job?>(null) }
        LaunchedEffect(closedOffset) { settleJob?.cancel() }

        val page = pagerState.settledPage
        val zoom = remember(page, constraints.maxWidth, constraints.maxHeight) { ImageZoom() }
        val zoomed by remember(zoom) { derivedStateOf { zoom.scale > 1f } }
        val sheetVisible by remember(closedOffset) { derivedStateOf { sheetOpen || sheetOffset < closedOffset } }
        var mediaFailed by remember(page) { mutableStateOf(false) }
        var videoControlsVisible by remember(page) { mutableStateOf(false) }
        val image = pages.getOrNull(page)?.kind != "video"
        val mediaGestures = !zoomed && !sheetOpen && (image || mediaFailed)
        fun openness() = 1f - (sheetOffset / closedOffset).coerceIn(0f, 1f)

        fun settleSheet(open: Boolean, velocity: Float = 0f) {
            sheetOpen = open
            settleJob?.cancel()
            dismissOffset = 0f
            settleJob = scope.launch {
                animate(sheetOffset, if (open) 0f else closedOffset, velocity, spring(dampingRatio = 0.92f, stiffness = Spring.StiffnessMediumLow)) { value, _ ->
                    sheetOffset = value
                }
            }
        }
        fun settleAfterDrag(velocity: Float) {
            when {
                velocity < -FLING_VELOCITY -> settleSheet(true, velocity)
                velocity > FLING_VELOCITY -> settleSheet(false, velocity)
                else -> settleSheet(sheetOffset < closedOffset / 2f, velocity)
            }
        }

        // A drag starting on the dock or an open sheet can collapse it, never dismiss the viewer too.
        val sheetDrag = rememberDraggableState { delta ->
            settleJob?.cancel()
            sheetOffset = (sheetOffset + delta).coerceIn(0f, closedOffset)
        }
        val mediaDrag = rememberDraggableState { delta ->
            settleJob?.cancel()
            if (dismissOffset > 0f || (delta > 0f && sheetOffset >= closedOffset)) {
                dismissOffset = (dismissOffset + delta).coerceAtLeast(0f)
            } else {
                sheetOffset = (sheetOffset + delta).coerceIn(0f, closedOffset)
            }
        }
        fun onDragStopped(velocity: Float) {
            if (dismissOffset > 0f) {
                if (dismissOffset > screenHeight * 0.16f || velocity > FLING_VELOCITY) {
                    onClose()
                } else {
                    settleJob = scope.launch { animate(dismissOffset, 0f, velocity) { value, _ -> dismissOffset = value } }
                }
            } else {
                settleAfterDrag(velocity)
            }
        }
        // Scrolling the sheet's content past its top drags the sheet itself.
        val sheetScroll = remember(closedOffset) {
            object : NestedScrollConnection {
                override fun onPreScroll(available: Offset, source: NestedScrollSource): Offset {
                    if (available.y >= 0f || sheetOffset <= 0f) return Offset.Zero
                    val before = sheetOffset
                    sheetOffset = (sheetOffset + available.y).coerceAtLeast(0f)
                    return Offset(0f, sheetOffset - before)
                }

                override fun onPostScroll(consumed: Offset, available: Offset, source: NestedScrollSource): Offset {
                    if (available.y <= 0f || source != NestedScrollSource.UserInput) return Offset.Zero
                    val before = sheetOffset
                    sheetOffset = (sheetOffset + available.y).coerceAtMost(closedOffset)
                    return Offset(0f, sheetOffset - before)
                }

                override suspend fun onPreFling(available: Velocity): Velocity {
                    if (sheetOffset <= 0f) return Velocity.Zero
                    settleAfterDrag(available.y)
                    return available
                }
            }
        }
        BackHandler(enabled = sheetOpen || zoomed) {
            if (sheetOpen) settleSheet(false) else zoom.reset()
        }
        LaunchedEffect(closeSheetSignal) { if (closeSheetSignal > 0) settleSheet(false) }

        fun step(delta: Int) {
            val target = page + delta
            if (!settled || pagerState.isScrollInProgress || target !in pages.indices) return
            zoom.reset()
            if (sheetOpen) settleSheet(false)
            scope.launch { pagerState.animateScrollToPage(target) }
        }

        Backdrop(
            current,
            Modifier
                .fillMaxSize()
                .graphicsLayer { alpha = 1f - (dismissOffset / screenHeight * 2f).coerceIn(0f, 0.85f) },
        )

        // The memes. Opening the sheet shrinks the card into the space above it.
        Box(
            Modifier
                .fillMaxSize()
                .padding(top = 64.dp, bottom = dockHeight + 8.dp)
                .graphicsLayer {
                    val open = openness()
                    val scale = 1f - 0.62f * open
                    transformOrigin = TransformOrigin(0.5f, 0f)
                    scaleX = scale
                    scaleY = scale
                    translationY = dismissOffset
                    alpha = 1f - (dismissOffset / screenHeight).coerceIn(0f, 0.5f)
                }
                .draggable(mediaDrag, Orientation.Vertical, enabled = mediaGestures, onDragStopped = { onDragStopped(it) }),
        ) {
            HorizontalPager(
                state = pagerState,
                key = { page -> pages.getOrNull(page)?.id ?: page },
                beyondViewportPageCount = 1,
                pageSpacing = 16.dp,
                // Leave the entire seek gesture to the player. When its controls hide, sideways swipes work again.
                userScrollEnabled = !sheetOpen && !zoomed && (image || mediaFailed || !videoControlsVisible),
                modifier = Modifier.fillMaxSize(),
            ) { index ->
                val meme = pages.getOrNull(index) ?: return@HorizontalPager
                val active = index == page
                if (active && mediaFailed) {
                    Column(Modifier.fillMaxSize(), verticalArrangement = Arrangement.Center, horizontalAlignment = Alignment.CenterHorizontally) {
                        Text(if (image) "Couldn’t load this image" else "Couldn’t play this video", color = Color.White)
                        TextButton(onClick = { mediaFailed = false }) { Text("Retry") }
                    }
                } else {
                    MediaCard(
                        meme = meme,
                        active = active,
                        searchText = searchText,
                        zoom = if (active && image) zoom else null,
                        onControlsVisible = { videoControlsVisible = it },
                        onError = {
                            zoom.reset()
                            videoControlsVisible = false
                            mediaFailed = true
                        },
                    )
                }
            }
        }
        if (sheetOpen) {
            Box(
                Modifier
                    .fillMaxSize()
                    .semantics { contentDescription = "Hide details" }
                    .clickable(interactionSource = remember { MutableInteractionSource() }, indication = null, role = Role.Button) { settleSheet(false) },
            )
        }

        Row(
            modifier = Modifier
                .fillMaxWidth()
                .padding(horizontal = 12.dp, vertical = 8.dp),
            horizontalArrangement = Arrangement.SpaceBetween,
            verticalAlignment = Alignment.CenterVertically,
        ) {
            GlassCircle(onClick = onClose) { Icon(MemegetIcons.Close, contentDescription = "Close viewer", tint = Color.White) }
            val imageReady = settled && image && !mediaFailed
            if (imageReady && !sheetOpen) {
                TextButton(
                    onClick = { if (zoomed) zoom.reset() else zoom.scale = 2f },
                    modifier = Modifier.background(GlassFill, CircleShape).semantics {
                        stateDescription = if (zoomed) "Zoomed in" else "Fit to screen"
                    },
                    contentPadding = PaddingValues(horizontal = 8.dp),
                ) {
                    Text(if (zoomed) "Fit" else "Zoom", style = MaterialTheme.typography.labelLarge)
                }
            }
            Box(
                Modifier
                    .placedOnlyWhen(settled)
                    .clip(RoundedCornerShape(50))
                    .background(GlassFill)
                    .border(1.dp, GlassEdge, RoundedCornerShape(50))
                    .horizontalScroll(rememberScrollState()),
            ) {
                topActions()
            }
        }

        // The sheet: the dock while closed, the meme's details once pulled up.
        Box(
            Modifier
                .align(Alignment.BottomCenter)
                .fillMaxWidth()
                .height(sheetHeight)
                .graphicsLayer { translationY = sheetOffset },
        ) {
            Box(
                Modifier
                    .fillMaxSize()
                    .graphicsLayer { alpha = openness() }
                    .clip(RoundedCornerShape(topStart = 28.dp, topEnd = 28.dp))
                    .background(MemegetColors.Surface.copy(alpha = 0.97f)),
            )
            Column(Modifier.fillMaxSize()) {
                Box(
                    Modifier
                        .fillMaxWidth()
                        .height(dockHeight)
                        .draggable(sheetDrag, Orientation.Vertical, onDragStopped = { settleAfterDrag(it) }),
                ) {
                    Box(
                        Modifier
                            .align(Alignment.TopCenter)
                            .padding(top = 8.dp)
                            .size(width = 36.dp, height = 4.dp)
                            .clip(RoundedCornerShape(2.dp))
                            .background(Color.White.copy(alpha = 0.35f)),
                    )
                    val navigation: @Composable () -> Unit = {
                        Row(
                            modifier = Modifier.fillMaxWidth(),
                            horizontalArrangement = Arrangement.spacedBy(6.dp),
                            verticalAlignment = Alignment.CenterVertically,
                        ) {
                            GlassCircle(onClick = { step(-1) }, enabled = settled && page > 0) {
                                Icon(MemegetIcons.ArrowBack, contentDescription = "Previous meme")
                            }
                            Row(
                                modifier = Modifier
                                    .weight(1f)
                                    .height(48.dp)
                                    .clip(RoundedCornerShape(50))
                                    .background(GlassFill)
                                    .border(1.dp, GlassEdge, RoundedCornerShape(50))
                                    .semantics {
                                        liveRegion = LiveRegionMode.Polite
                                        stateDescription = if (sheetOpen) "Details expanded" else "Details collapsed"
                                    }
                                    .clickable(
                                        enabled = settled,
                                        role = Role.Button,
                                        onClickLabel = if (sheetOpen) "Hide details" else "Show details",
                                    ) { settleSheet(!sheetOpen) }
                                    .padding(horizontal = 12.dp),
                                verticalAlignment = Alignment.CenterVertically,
                            ) {
                                Column(Modifier.weight(1f), horizontalAlignment = Alignment.CenterHorizontally) {
                                    Text(
                                        text = "${page + 1} of ${pages.size}",
                                        style = MaterialTheme.typography.labelLarge,
                                        color = MemegetColors.Volt,
                                        maxLines = 1,
                                    )
                                    Text(
                                        text = title,
                                        style = MaterialTheme.typography.titleSmall,
                                        fontWeight = FontWeight.Bold,
                                        color = Color.White,
                                        maxLines = 1,
                                        overflow = TextOverflow.Ellipsis,
                                    )
                                }
                                Icon(if (sheetOpen) MemegetIcons.KeyboardArrowDown else MemegetIcons.KeyboardArrowUp, contentDescription = null, tint = Color.White)
                            }
                            GlassCircle(onClick = { step(1) }, enabled = settled && page < pages.lastIndex) {
                                Icon(MemegetIcons.ArrowForward, contentDescription = "Next meme")
                            }
                        }
                    }
                    val dock = Modifier.fillMaxWidth().padding(start = 12.dp, end = 12.dp, top = 14.dp)
                    if (wide) {
                        Row(dock, horizontalArrangement = Arrangement.spacedBy(12.dp)) {
                            Box(Modifier.weight(1f)) { navigation() }
                            Box(Modifier.weight(1f).background(GlassFill, CircleShape)) { quickActions() }
                        }
                    } else {
                        Column(dock, verticalArrangement = Arrangement.spacedBy(4.dp)) {
                            navigation()
                            Box(Modifier.background(GlassFill, CircleShape)) { quickActions() }
                        }
                    }
                }
                // Back at the top for every meme.
                key(current.id) {
                    Box(
                        Modifier
                            .weight(1f)
                            .fillMaxWidth()
                            .placedOnlyWhen(sheetVisible && settled)
                            .graphicsLayer { alpha = openness() }
                            .nestedScroll(sheetScroll)
                            .verticalScroll(rememberScrollState()),
                    ) {
                        sheetContent()
                    }
                }
            }
        }
    }
}

private val GlassFill = Color(0xFF1B2028).copy(alpha = 0.72f)
private val GlassEdge = Color.White.copy(alpha = 0.10f)

@Composable
private fun GlassCircle(onClick: () -> Unit, enabled: Boolean = true, content: @Composable () -> Unit) {
    IconButton(
        onClick = onClick,
        enabled = enabled,
        // The viewer has no Surface above it, so the default icon color would be black on dark glass.
        colors = IconButtonDefaults.iconButtonColors(
            contentColor = Color.White,
            disabledContentColor = Color.White.copy(alpha = 0.38f),
        ),
        modifier = Modifier
            .size(48.dp)
            .background(GlassFill, CircleShape)
            .border(1.dp, GlassEdge, CircleShape),
        content = content,
    )
}

private class ImageZoom {
    var scale by mutableFloatStateOf(1f)
    var pan by mutableStateOf(Offset.Zero)

    fun reset() {
        scale = 1f
        pan = Offset.Zero
    }
}

private fun Modifier.imageGestures(zoom: ImageZoom) = pointerInput(zoom) {
    awaitEachGesture {
        awaitFirstDown(requireUnconsumed = false)
        // At fit, leave one finger to the pager and sheet. Once pinching, keep the gesture until both fingers lift.
        var transforming = zoom.scale > 1f
        while (true) {
            val event = awaitPointerEvent()
            val pressed = event.changes.count { it.pressed }
            if (pressed == 0) break
            if (pressed > 1) transforming = true
            if (!transforming || event.changes.none { it.pressed && it.previousPressed }) continue
            val old = zoom.scale
            val scale = (old * event.calculateZoom()).coerceIn(1f, 5f)
            val center = Offset(size.width / 2f, size.height / 2f)
            val focus = event.calculateCentroid(useCurrent = false) - center
            val pan = focus + (zoom.pan - focus) * (scale / old) + event.calculatePan()
            val limit = center * (scale - 1f)
            zoom.pan = Offset(pan.x.coerceIn(-limit.x, limit.x), pan.y.coerceIn(-limit.y, limit.y))
            zoom.scale = scale
            event.changes.forEach { it.consume() }
        }
    }
}

/** The meme on a rounded card shaped like it. Only the settled page plays its video; neighbours show the poster. */
@Composable
private fun MediaCard(
    meme: Meme,
    active: Boolean,
    searchText: String,
    zoom: ImageZoom?,
    onControlsVisible: (Boolean) -> Unit,
    onError: () -> Unit,
) {
    val context = LocalContext.current
    var aspect by remember(meme.id) { mutableStateOf(MemeAspects.cached(meme)) }
    // Opened from the grid, a meme's shape may not be measured yet; a playing video never reports one to the card.
    LaunchedEffect(meme.id) {
        if (aspect == null) {
            MemeAspects.measure(context, listOf(meme)) {}
            aspect = MemeAspects.cached(meme)
        }
    }
    Box(Modifier.fillMaxSize().padding(horizontal = 16.dp), contentAlignment = Alignment.Center) {
        val shape = aspect?.let { Modifier.aspectRatio(it.coerceIn(0.2f, 5f)) } ?: Modifier.fillMaxSize()
        Box(
            Modifier
                .then(shape)
                .then(if (zoom == null) Modifier else Modifier.imageGestures(zoom))
                .clip(RoundedCornerShape(20.dp))
                .background(MemegetColors.SurfaceVariant),
        ) {
            if (meme.kind == "video" && active) {
                val startAt = remember(meme.id, searchText) { lineFraction(meme.transcript, searchText) }
                VideoPlayerView(uri = meme.uri, startAt = startAt, onControlsVisible = onControlsVisible, onError = onError)
            } else {
                val source = if (meme.kind == "video" && meme.thumbUri.isNotEmpty()) meme.thumbUri else meme.uri
                val request = remember(source) { ImageRequest.Builder(context).data(source).crossfade(120).build() }
                // A neighbouring image can fail before the pager settles. A failed video poster is not a playback error.
                var loadFailed by remember(source) { mutableStateOf(false) }
                if (active && loadFailed) LaunchedEffect(Unit) { onError() }
                AsyncImage(
                    model = request,
                    contentDescription = meme.name,
                    contentScale = if (aspect != null) ContentScale.Crop else ContentScale.Fit,
                    onSuccess = { state ->
                        val size = state.painter.intrinsicSize
                        if (aspect == null && size.width > 0f && size.height > 0f) aspect = size.width / size.height
                    },
                    onError = { loadFailed = true },
                    modifier = if (zoom == null) Modifier.fillMaxSize() else Modifier.fillMaxSize().graphicsLayer {
                        scaleX = zoom.scale
                        scaleY = zoom.scale
                        translationX = zoom.pan.x
                        translationY = zoom.pan.y
                    },
                )
            }
        }
    }
}

/**
 * Where [line] is said in a clip, as a fraction of the way through it, estimated from where it falls in the
 * [transcript]: transcripts carry no timings, and a short clip's speech runs at a steady enough pace for this to land
 * within a second or two. Falls back to the longest run of the line's first words; null when nothing matches.
 */
internal fun lineFraction(transcript: String, line: String): Float? {
    val text = " ${SearchText.phraseKey(transcript)} "
    val words = SearchText.phraseKey(line).split(' ').filter { it.isNotEmpty() }
    if (text.isBlank() || words.isEmpty()) return null
    for (n in words.size downTo minOf(2, words.size)) {
        val at = text.indexOf(" ${words.take(n).joinToString(" ")} ")
        if (at >= 0) return at.toFloat() / (text.length - 2)
    }
    return null
}

/** The current meme, tiny and blurred, filling the screen behind the card: each meme tints its own viewer. */
@Composable
private fun Backdrop(meme: Meme, modifier: Modifier) {
    val context = LocalContext.current
    val source = if (meme.thumbUri.isNotEmpty()) meme.thumbUri else meme.uri
    // A small decode: it is blurred anyway, and a full-size one would cost memory on every swipe.
    val request = remember(source) { ImageRequest.Builder(context).data(source).size(96).crossfade(250).build() }
    Box(modifier) {
        AsyncImage(
            model = request,
            contentDescription = null,
            contentScale = ContentScale.Crop,
            modifier = Modifier
                .fillMaxSize()
                .blur(40.dp),
        )
        Box(
            Modifier
                .fillMaxSize()
                .background(Brush.verticalGradient(listOf(Color.Black.copy(alpha = 0.2f), Color.Black.copy(alpha = 0.4f), Color.Black.copy(alpha = 0.75f)))),
        )
    }
}
