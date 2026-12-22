# Memeget

Memeget is a private, on-device meme library and search app for Android and iOS that indexes images and videos locally using visual embeddings, OCR, and speech transcripts. It is built for people who want instant semantic and spoken-quote search across their meme collection without uploading media to a cloud service.

## Install

- **Android (API 26+, `arm64-v8a`):** [Download the latest APK](https://github.com/ayooooo123/Memeget/releases/download/latest/memeget-latest.apk) (signed rolling pre-release from `main`; updates in place without wiping your library).
- **iOS (iOS 17+):** [Download the latest IPA](https://github.com/ayooooo123/Memeget/releases/download/latest/memeget-latest.ipa) (unsigned; install with AltStore or SideStore).
- **Pinned versions:** See [GitHub Releases](https://github.com/ayooooo123/Memeget/releases) for permanent `vX.Y.Z` builds.

Optional cloud assistance requires an explicit opt-in in app settings. Both apps also include `uBit`'s lightweight zero-FFmpeg video downloader, so you can share or paste links directly from YouTube (including Shorts), TikTok, Instagram Reels, Reddit (`v.redd.it` with merged audio), X/Twitter, Bluesky, Twitch and Kick clips/VODs, Streamable, Vimeo, Bilibili, Rumble, Dailymotion, Coub, 9GAG, Imgur, Mastodon, HLS/DASH streams, and unwatermarked Imgflip `/memegenerator/<id>` templates.

## Build & Test

### Android (`native/`)

Requires JDK 17, Android SDK platform 36, NDK `27.1.12297006`, and CMake `3.22.1`. See [`native/README.md`](native/README.md) for full architecture, on-device model bootstrap, benchmarks, and migration details.

```sh
cd native
./gradlew :app:assembleDebug :app:testDebugUnitTest
./gradlew :app:detekt
```

Code-rule checks run from the repository root:

```sh
ast-grep test && ast-grep scan
```

### iOS (`ios/`)

Generate the Xcode project with `xcodegen`, then build and test the `Memeget` scheme in Xcode or `xcodebuild`:

```sh
cd ios && xcodegen generate
```

## Versioning & Releases

[`version.xcconfig`](version.xcconfig) holds the single release version (`MARKETING_VERSION = X.Y.Z`) shared by both apps. iOS uses it for `CFBundleShortVersionString` and `CFBundleVersion`; Android uses it for `versionName` and derives `versionCode` as `X*10000 + Y*100 + Z`. Pushes to `main` publish the rolling `latest` pre-release via [`.github/workflows/release.yml`](.github/workflows/release.yml); tagged `vX.Y.Z` releases are permanent and must match `version.xcconfig`.

## Repository Layout

- [`native/`](native/) — Native Android app (Kotlin, Jetpack Compose, C++/JNI, SQLite) and shared C++ inference/search core in [`native/core/`](native/core/). Full guide in [`native/README.md`](native/README.md).
- [`ios/`](ios/) — Standalone native iOS app (SwiftUI, Objective-C++, Metal, PhotoKit) sharing [`native/core/`](native/core/).
- [`modules/memeget-bg/android/src/main/`](modules/memeget-bg/android/src/main/) — Reusable Android media utilities and fonts compiled into `native/` via Gradle sync tasks (the Expo/React Native app is retired).
- [`tools/`](tools/) — Standalone dataset, evaluation, model export, and local extraction scripts.
- [`signing/debug.keystore`](signing/debug.keystore) — Pinned Android release signing key; keep unchanged so release APKs update in place.

For migrating an older collection into the native Android app, see [Local use and migration](native/README.md#local-use-and-migration).

## License

MIT — see [`LICENSE`](LICENSE).
