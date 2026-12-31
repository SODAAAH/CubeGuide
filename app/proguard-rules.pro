# Keep JNI bridge methods and progress callbacks called from libcubeguide_solver.so
-keep class com.cubeguide.app.solver.NativeSolverBridge {
    *;
}
-keep interface com.cubeguide.app.solver.NativeSolveProgressCallback {
    *;
}
-keep class * implements com.cubeguide.app.solver.NativeSolveProgressCallback {
    public void onBestLengthFound(int, long, long);
}

# Keep OpenCV JNI bindings
-keep class org.opencv.** { *; }
-dontwarn org.opencv.**

# Keep ONNX Runtime JNI bindings
-keep class ai.onnxruntime.** { *; }
-dontwarn ai.onnxruntime.**

# Keep Kotlinx Serialization models
-keepattributes *Annotation*, InnerClasses
-dontnote kotlinx.serialization.AnnotationsKt
-keepclassmembers class kotlinx.serialization.json.** {
    *** Companion;
}
-keepclasseswithmembers class kotlinx.serialization.json.** {
    kotlinx.serialization.KSerializer serializer(...);
}
-keep,includedescriptorclasses class com.cubeguide.app.**$$serializer { *; }
-keepclassmembers class com.cubeguide.app.** {
    *** Companion;
}
-keepclasseswithmembers class com.cubeguide.app.** {
    kotlinx.serialization.KSerializer serializer(...);
}
