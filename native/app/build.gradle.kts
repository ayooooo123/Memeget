plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
    id("org.jetbrains.kotlin.plugin.compose")
    id("io.gitlab.arturbosch.detekt")
}

detekt {
    config.setFrom(files("$rootDir/detekt.yml"))
    baseline = file("detekt-baseline.xml")
    buildUponDefaultConfig = true
    parallel = true
}

val mediaSource = rootProject.file("../modules/memeget-bg/android/src/main")
val reusableMediaFiles = listOf(
    "AudioExtractor.kt", "VideoFrameExtractor.kt",
    "MemeMediaProbe.kt", "MemeMediaEditor.kt",
    "MemeVideoExporter.kt", "VideoExportPlan.kt",
    "MemeDynamicOverlay.kt", "MemeDrawPrimitives.kt", "MemeDrawPreviewView.kt",
    "MemeTextLayout.kt", "MemeTextDetector.kt", "MemeStillSubjectSegmenter.kt",
    "KeepAliveLease.kt", "KeepAliveService.kt", "MemeClipFileProvider.kt",
)
val syncReusableMedia by tasks.registering(Sync::class) {
    from(File(mediaSource, "java")) {
        reusableMediaFiles.forEach { include("**/$it") }
    }
    into(layout.buildDirectory.dir("generated/reusableMedia"))
}
val syncReusableFonts by tasks.registering(Sync::class) {
    from(File(mediaSource, "assets")) { include("fonts/**") }
    into(layout.buildDirectory.dir("generated/reusableAssets"))
}
// One release version for Android and iOS lives in ../version.xcconfig. Rolling `latest` builds share it, so a
// release build also names the commit it was built from (Settings shows it).
val marketingVersion: String = rootProject.file("../version.xcconfig").readLines()
    .firstNotNullOfOrNull { Regex("""^\s*MARKETING_VERSION\s*=\s*(\S+)\s*$""").find(it)?.groupValues?.get(1) }
    ?: error("version.xcconfig has no MARKETING_VERSION")
val marketingVersionCode: Int = marketingVersion.split(".").map { it.toInt() }.let { parts ->
    require(parts.size == 3 && parts.all { it in 0..99 }) { "MARKETING_VERSION must be X.Y.Z with parts 0-99: $marketingVersion" }
    parts[0] * 10000 + parts[1] * 100 + parts[2]
}
val buildCommit: String = runCatching {
    providers.exec { commandLine("git", "-C", rootDir.path, "rev-parse", "--short=7", "HEAD") }.standardOutput.asText.get().trim()
}.getOrDefault("")

android {
    namespace = "com.memeget.nativeapp"
    compileSdk = 36
    ndkVersion = "27.1.12297006"
    defaultConfig {
        applicationId = "com.memeget.nativeapp"
        minSdk = 26
        targetSdk = 36
        versionCode = marketingVersionCode
        versionName = marketingVersion
        testInstrumentationRunner = "androidx.test.runner.AndroidJUnitRunner"
        ndk { abiFilters += "arm64-v8a" }
        externalNativeBuild {
            cmake {
                cppFlags += listOf("-std=c++20", "-O2")
                arguments += "-DANDROID_STL=c++_shared"
            }
        }
    }
    // Releases use the key the original app pins in the repository (signing/debug.keystore), so a build from any
    // checkout installs over the last one and keeps the library. Debug builds keep this machine's debug key.
    signingConfigs {
        create("release") {
            storeFile = rootProject.file("../signing/debug.keystore")
            storePassword = "android"
            keyAlias = "androiddebugkey"
            keyPassword = "android"
        }
    }
    buildTypes {
        release {
            signingConfig = signingConfigs.getByName("release")
            if (buildCommit.isNotEmpty()) versionNameSuffix = "-$buildCommit"
        }
    }
    buildFeatures { compose = true; buildConfig = true }
    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
    kotlinOptions { jvmTarget = "17" }
    sourceSets.getByName("main") {
        java.srcDir(layout.buildDirectory.dir("generated/reusableMedia"))
        assets.srcDir(layout.buildDirectory.dir("generated/reusableAssets"))
    }
    externalNativeBuild {
        cmake {
            path = file("src/main/cpp/CMakeLists.txt")
            version = "3.22.1"
        }
    }
    packaging {
        resources.excludes += setOf("META-INF/AL2.0", "META-INF/LGPL2.1")
        jniLibs.useLegacyPackaging = false
    }
    testOptions { unitTests.isIncludeAndroidResources = true }
}
tasks.named("preBuild") { dependsOn(syncReusableMedia, syncReusableFonts) }

// The OpenCV-free native code (logo removal's source choices and read checks) built for this machine and run.
val nativeHostTest by tasks.registering(Exec::class) {
    val source = file("src/test/cpp/NativeHostTest.cpp")
    val coreSearch = file("../core/ResidentSearchCore.cpp")
    val binary = layout.buildDirectory.file("nativeHostTest/native_host_test").get().asFile
    inputs.files(
        source,
        coreSearch,
        file("../core/ResidentSearchCore.hpp"),
        fileTree("src/main/cpp") { include("CompletionSource.hpp", "MatchPath.hpp", "SampleFootprint.hpp", "OcrFailClosedPolicy.hpp") },
    )
    outputs.file(binary)
    doFirst { binary.parentFile.mkdirs() }
    commandLine(
        "sh", "-c",
        "c++ -std=c++17 -O1 -Wall -I'${file("src/main/cpp")}' -I'${file("../core")}' '$source' '$coreSearch' -o '$binary' && '$binary'"
    )
}
tasks.matching { it.name.matches(Regex("test.*UnitTest")) }.configureEach { dependsOn(nativeHostTest) }

kotlin { jvmToolchain(17) }

dependencies {
    implementation(platform("androidx.compose:compose-bom:2025.08.01"))
    implementation("androidx.compose.ui:ui")
    implementation("androidx.compose.foundation:foundation")
    implementation("androidx.compose.material3:material3")
    implementation("androidx.activity:activity-compose:1.10.1")
    implementation("androidx.core:core-ktx:1.16.0")
    implementation("androidx.lifecycle:lifecycle-runtime-compose:2.9.3")
    implementation("androidx.lifecycle:lifecycle-process:2.9.3")
    implementation("org.jetbrains.kotlinx:kotlinx-coroutines-android:1.10.2")
    implementation("androidx.work:work-runtime-ktx:2.10.3")
    implementation("androidx.documentfile:documentfile:1.1.0")
    implementation("androidx.media3:media3-exoplayer:1.9.0")
    implementation("androidx.media3:media3-ui:1.9.0")
    // MemeDynamicOverlay uses BitmapOverlay, never LottieOverlay; strip Lottie + AppCompat + Fragment transitive bloat.
    implementation("androidx.media3:media3-transformer:1.9.0") {
        exclude(group = "com.airbnb.android", module = "lottie")
        exclude(group = "androidx.appcompat")
        exclude(group = "androidx.fragment")
    }
    implementation("androidx.media3:media3-effect:1.9.0") {
        exclude(group = "com.airbnb.android", module = "lottie")
        exclude(group = "androidx.appcompat")
        exclude(group = "androidx.fragment")
    }
    implementation("io.coil-kt:coil-compose:2.7.0")
    implementation("io.coil-kt:coil-gif:2.7.0")
    implementation("io.coil-kt:coil-video:2.7.0")
    implementation("com.squareup.okhttp3:okhttp:4.12.0")
    implementation("com.facebook.fbjni:fbjni:0.7.0")
    // MI-GAN runs on LiteRT's GPU accelerator from a local file; strip Google Play dynamic-delivery & GMS bloat.
    implementation("com.google.ai.edge.litert:litert:2.2.0") {
        exclude(group = "com.google.android.play")
        exclude(group = "com.google.android.gms")
        exclude(group = "androidx.fragment")
    }
    testImplementation("junit:junit:4.13.2")
    testImplementation("org.robolectric:robolectric:4.15.1")
    testImplementation("org.jetbrains.kotlinx:kotlinx-coroutines-test:1.10.2")
    testImplementation("androidx.work:work-testing:2.10.3")
    testImplementation("com.squareup.okhttp3:mockwebserver:4.12.0")
    testImplementation("org.json:json:20250517")
    androidTestImplementation("androidx.test:runner:1.6.2")
    androidTestImplementation("androidx.test.ext:junit:1.2.1")
    androidTestImplementation("androidx.test.uiautomator:uiautomator:2.3.0")
    // Keep UI tooling strictly out of shipping builds.
}
