# JuriMetrics Mobile v15.1 — Android Studio (Java)

An Android WebView client using the **existing remote HTTPS Django backend**. This is not an Android Python/pywebview or offline Django server. Register/login and personal history exist on the connected Django server only; a local Windows SQLite profile is not automatically synchronized.

## Build

1. Install Android Studio, JDK 17 and Android SDK 35.
2. Open this directory (`android/JuriMetricsMobile`) as a project.
3. Use Gradle 8.11.1; generate a Gradle wrapper if desired with `CREATE_GRADLE_WRAPPER_WINDOWS.bat` when Gradle is available.
4. Run on a device or emulator, or select **Build > Build Bundle(s) / APK(s) > Build APK(s)**.
5. Enter the real public HTTPS base URL of your deployed Django server; `localhost` in the Android app is the phone itself, not the PC.

## v15.1 improvements

- Manual **Повторити** (Retry) button and 4xx/5xx HTTP error feedback.
- WebView state restoration on rotation and layout insets for modern Android system bars.
- Preserved HTTPS-only navigation, canceled TLS errors, blocked file access and JS bridges, disabled third-party cookies.

**No APK was built or verified in the creation environment.** This is Java source for Android Studio; an externally hosted HTTPS Django server is required to use the application. Store-ready signing and distribution are not part of this release.

## v16 document chooser and portability

- The server's document upload fields now open Android's `ACTION_OPEN_DOCUMENT` picker for PDF, TXT, CSV or JSON.
- The WebView does **not** permit arbitrary `file://` access; only one explicitly selected `content://` URI is passed to the trusted HTTPS origin.
- You can manually move personal history by exporting JSON on the Windows app and importing it after signing into the Android server account; this does **not** transfer passwords or databases.
- The Android app still requires a separately deployed, trusted Django HTTPS server. No real-time sync, APK or Play Store signing is included.
