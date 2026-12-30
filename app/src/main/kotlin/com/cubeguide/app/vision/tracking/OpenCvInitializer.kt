package com.cubeguide.app.vision.tracking

import org.opencv.android.OpenCVLoader

/**
 * One-time safe loader for Apache-2.0 OpenCV 4.12.0 native bindings.
 */
object OpenCvInitializer {
    @Volatile
    private var initialized: Boolean = false

    @Volatile
    private var available: Boolean = false

    fun ensureInitialized(): Boolean {
        if (initialized) return available
        synchronized(this) {
            if (!initialized) {
                available = try {
                    OpenCVLoader.initLocal()
                } catch (_: Throwable) {
                    false
                }
                initialized = true
            }
        }
        return available
    }

    fun isAvailable(): Boolean = available
}
