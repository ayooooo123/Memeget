# AGENTS.md — Memeget

Thin router for coding agents. Full Android architecture, runtime bootstrap, benchmarks, and migration live in [`native/README.md`](native/README.md).

## Commands

Android (run from `native/`; requires JDK 17, Android SDK 36, NDK `27.1.12297006`, CMake `3.22.1`):

```sh
./gradlew :app:detekt --no-daemon                          # Kotlin lint
./gradlew :app:testDebugUnitTest --no-daemon --stacktrace  # Robolectric + C++ nativeHostTest
./gradlew :app:nativeHostTest                              # OpenCV-free C++ host test only
./gradlew :app:assembleDebug                               # Debug APK (arm64-v8a)
```

Repo root & iOS:

```sh
ast-grep test && ast-grep scan                             # Code rules (CI-gated)
cd ios && xcodegen generate                                # Regenerate Xcode project
```

## Traps & Boundaries

- **`tools/model-export/` CI trigger**: Pushing to `main` with edits under `tools/model-export/**` or `.github/workflows/export-models.yml` triggers a 90-minute PyTorch/ExecuTorch job that overwrites the `models-v1` release assets. Only touch those paths when intentionally re-exporting models and updating SHA-256 digests in `native/app/src/main/java/com/memeget/nativeapp/inference/ModelRegistry.kt`.
- **Assets & privacy**: `native/app/src/main/assets/knowledge/open_vocab_concepts.bin` (~12 MB) is a checked-in knowledge asset; avoid unnecessary APK bloat. Never commit `.pte` model weights, personal media, or `.immich.env`.
- **Release identity**: Never change `signing/debug.keystore`, `com.memeget.nativeapp`, or `com.memeget.iosapp`; release CI enforces exact matches to protect in-place updates. `version.xcconfig` must match `vX.Y.Z` tags.
- **Reusable media allowlist**: `native/app/build.gradle.kts` syncs only `reusableMediaFiles` from `modules/memeget-bg/android/src/main`.

## Pointers

- [`native/README.md`](native/README.md) · [`.github/workflows/ci.yml`](.github/workflows/ci.yml) · [`.github/workflows/release.yml`](.github/workflows/release.yml)
