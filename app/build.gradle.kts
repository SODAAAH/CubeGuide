import java.util.Properties
import org.jetbrains.kotlin.gradle.dsl.JvmTarget

plugins {
  alias(libs.plugins.android.application)
  alias(libs.plugins.compose.compiler)
  alias(libs.plugins.kotlin.serialization)
}

val keystorePropsFile = rootProject.file("keystore.properties")
val keystoreProps = Properties().apply {
  if (keystorePropsFile.exists()) {
    keystorePropsFile.inputStream().use { load(it) }
  }
}
val enableAbiSplits = providers.gradleProperty("enableAbiSplits")
  .map { it.toBoolean() }
  .getOrElse(false)

android {
  namespace = "com.cubeguide.app"
  compileSdk = 36

  defaultConfig {
    applicationId = "com.cubeguide.app"
    minSdk = 21
    targetSdk = 36
    versionCode = 4
    versionName = "1.3.0"

    testInstrumentationRunner = "androidx.test.runner.AndroidJUnitRunner"
  }

  signingConfigs {
    create("release") {
      val ksPath = keystoreProps.getProperty("storeFile")
        ?: providers.environmentVariable("RELEASE_STORE_FILE").orNull
      val ksPass = keystoreProps.getProperty("storePassword")
        ?: providers.environmentVariable("RELEASE_STORE_PASSWORD").orNull
      val kAlias = keystoreProps.getProperty("keyAlias")
        ?: providers.environmentVariable("RELEASE_KEY_ALIAS").orNull
      val kPass = keystoreProps.getProperty("keyPassword")
        ?: providers.environmentVariable("RELEASE_KEY_PASSWORD").orNull
      if (!ksPath.isNullOrBlank() && !ksPass.isNullOrBlank() && !kAlias.isNullOrBlank() && !kPass.isNullOrBlank()) {
        val ksFile = rootProject.file(ksPath)
        if (ksFile.exists()) {
          storeFile = ksFile
          storePassword = ksPass
          keyAlias = kAlias
          keyPassword = kPass
        }
      }
    }
  }

  buildTypes {
    debug {
      isMinifyEnabled = false
      applicationIdSuffix = ".debug"
      versionNameSuffix = "-debug"
      if (!enableAbiSplits) {
        ndk {
          // Support physical 64-bit/32-bit ARM phones AND x86_64/x86 Android Emulators
          abiFilters += listOf("arm64-v8a", "armeabi-v7a", "x86_64", "x86")
        }
      }
    }
    release {
      isMinifyEnabled = true
      isShrinkResources = true
      if (!enableAbiSplits) {
        ndk {
          // All 4 verified ABIs packaged into Google Play AAB (Play delivers per-device ABI splits automatically)
          abiFilters += listOf("arm64-v8a", "armeabi-v7a", "x86_64", "x86")
        }
      }
      proguardFiles(
        getDefaultProguardFile("proguard-android-optimize.txt"),
        "proguard-rules.pro"
      )
      val releaseSigning = signingConfigs.getByName("release")
      if (releaseSigning.storeFile != null) {
        signingConfig = releaseSigning
      }
    }
  }

  // Per-ABI release APK generation via: ./gradlew assembleRelease -PenableAbiSplits=true
  // Produces app-arm64-v8a-release.apk, app-armeabi-v7a-release.apk, and app-universal-release.apk
  if (enableAbiSplits) {
    splits {
      abi {
        isEnable = true
        reset()
        include("arm64-v8a", "armeabi-v7a")
        isUniversalApk = true
      }
    }
  }

  bundle {
    abi { enableSplit = true }
    density { enableSplit = true }
    language { enableSplit = true }
  }

  compileOptions {
    sourceCompatibility = JavaVersion.VERSION_17
    targetCompatibility = JavaVersion.VERSION_17
  }

  buildFeatures {
    compose = true
    aidl = false
    buildConfig = true
    shaders = false
  }

  packaging {
    resources {
      excludes += "/META-INF/{AL2.0,LGPL2.1}"
    }
  }

  androidResources {
    // Required so native loaders / openFd() can memory-map bundled ML models directly
    noCompress += listOf("tflite", "onnx")
  }

  testOptions {
    unitTests {
      isReturnDefaultValues = true
    }
  }
}

kotlin {
  compilerOptions {
    jvmTarget.set(JvmTarget.JVM_17)
  }
}

dependencies {
  val composeBom = platform(libs.androidx.compose.bom)
  implementation(composeBom)
  androidTestImplementation(composeBom)

  // Core & Lifecycle
  implementation(libs.androidx.core.ktx)
  implementation(libs.androidx.lifecycle.runtime.ktx)
  implementation(libs.androidx.lifecycle.runtime.compose)
  implementation(libs.androidx.lifecycle.viewmodel.compose)
  implementation(libs.androidx.activity.compose)
  implementation(libs.kotlinx.coroutines.android)
  implementation(libs.kotlinx.serialization.json)

  // Jetpack Compose + Material 3
  implementation(libs.androidx.compose.ui)
  implementation(libs.androidx.compose.ui.graphics)
  implementation(libs.androidx.compose.ui.tooling.preview)
  implementation(libs.androidx.compose.material3)
  implementation(libs.androidx.compose.material.icons)

  // CameraX
  implementation(libs.androidx.camera.core)
  implementation(libs.androidx.camera.camera2)
  implementation(libs.androidx.camera.lifecycle)
  implementation(libs.androidx.camera.view)

  // Computer Vision (OpenCV 4.12.0, Apache-2.0)
  implementation(libs.opencv.android)

  // Stage-0 Whole-Cube ROI Detector runtime (ONNX Runtime Android, MIT)
  implementation(libs.onnxruntime.android)

  // Local Preferences Persistence
  implementation(libs.androidx.datastore.preferences)

  // Tooling
  debugImplementation(libs.androidx.compose.ui.tooling)
  debugImplementation(libs.androidx.compose.ui.test.manifest)

  // Unit tests
  testImplementation(libs.junit)
  testImplementation(libs.kotlinx.coroutines.test)

  // Instrumented tests
  androidTestImplementation(libs.androidx.compose.ui.test.junit4)
  androidTestImplementation(libs.androidx.test.core)
  androidTestImplementation(libs.androidx.test.ext.junit)
  androidTestImplementation(libs.androidx.test.runner)
  androidTestImplementation(libs.androidx.test.espresso.core)
}
