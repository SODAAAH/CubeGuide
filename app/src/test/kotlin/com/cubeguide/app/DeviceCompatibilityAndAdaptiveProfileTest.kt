package com.cubeguide.app

import com.cubeguide.app.render.Cube3DRenderer
import com.cubeguide.app.render.CubeCameraFraming
import com.cubeguide.app.render.CurvedArrowOverlayRenderer
import com.cubeguide.app.system.DeviceCapabilitiesSnapshot
import com.cubeguide.app.system.DeviceCapabilityManager
import com.cubeguide.app.system.GraphicsPath
import com.cubeguide.app.system.MemoryPressureLevel
import com.cubeguide.app.system.PerformanceTier
import com.cubeguide.app.system.ThermalTier
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class DeviceCompatibilityAndAdaptiveProfileTest {

    private fun pocoX6Snapshot() = DeviceCapabilitiesSnapshot(
        apiLevel = 36,
        supportedAbis = listOf("arm64-v8a", "armeabi-v7a", "armeabi"),
        is64BitCapable = true,
        cpuCoreCount = 8,
        totalRamMb = 7680L,
        memoryClassMb = 256,
        isLowRamDevice = false,
        glEsVersionHex = 0x00030002, // GLES 3.2
        displayRefreshRateHz = 120f,
        smallestScreenWidthDp = 406,
        hasRearCamera = true,
        hasAutoFocus = true,
        cameraHardwareLevel = "LEVEL_3",
        isLegacyCamera = false,
        supportedYuvResolutionCount = 18
    )

    @Test
    fun pocoX6ReceivesFullEnhancedExperienceWithoutCompromise() {
        val profile = DeviceCapabilityManager.computeProfile(pocoX6Snapshot())

        assertEquals(PerformanceTier.HIGH, profile.baseTier)
        assertEquals(PerformanceTier.HIGH, profile.effectiveTier)
        assertEquals(GraphicsPath.ENHANCED_GLES3, profile.graphicsPath)
        assertEquals(960, profile.scannerAnalysisWidth)
        assertEquals(540, profile.scannerAnalysisHeight)
        assertEquals(4, profile.fewestMovesThreads)
        assertEquals(1, profile.fastSolverThreads)
        assertEquals(3500L, profile.fewestMovesBudgetMs)
        assertTrue(profile.enableLiveArOverlay)
        assertTrue(profile.enableMultiScaleHalfPass)
        assertEquals(0, profile.targetRenderFps) // Unconstrained 120 Hz VSync
        assertFalse(profile.useCompactGlyphAtlas)
        assertFalse(profile.deferOpenCvWarmup)
        assertNull(profile.reducedCapabilityNotice)
    }

    @Test
    fun matrixAndroidApi21To35AndRam1GbTo8GbSelectAppropriateTiers() {
        // 1. 1 GB Android 5.0 (API 21) 32-bit ARMv7 GLES 2.0 low-end phone
        val api21Low = DeviceCapabilitiesSnapshot(
            apiLevel = 21,
            supportedAbis = listOf("armeabi-v7a", "armeabi"),
            is64BitCapable = false,
            cpuCoreCount = 4,
            totalRamMb = 1024L,
            memoryClassMb = 64,
            isLowRamDevice = true,
            glEsVersionHex = 0x00020000,
            displayRefreshRateHz = 60f,
            smallestScreenWidthDp = 320,
            hasRearCamera = true,
            hasAutoFocus = false,
            cameraHardwareLevel = "LEGACY",
            isLegacyCamera = true
        )
        val p21 = DeviceCapabilityManager.computeProfile(api21Low)
        assertEquals(PerformanceTier.LOW, p21.effectiveTier)
        assertEquals(GraphicsPath.BASELINE_GLES2, p21.graphicsPath)
        assertEquals(480, p21.scannerAnalysisWidth)
        assertEquals(360, p21.scannerAnalysisHeight)
        assertEquals(1, p21.fewestMovesThreads)
        assertEquals(30, p21.targetRenderFps)
        assertTrue(p21.useCompactGlyphAtlas)
        assertTrue(p21.deferOpenCvWarmup)
        assertFalse(p21.enableLiveArOverlay)
        assertNotNull(p21.reducedCapabilityNotice)

        // 2. 2 GB Android 6.0 (API 23) 32-bit ARMv7 GLES 3.0 budget phone
        val api23Budget = api21Low.copy(
            apiLevel = 23,
            totalRamMb = 2048L,
            memoryClassMb = 128,
            isLowRamDevice = false,
            glEsVersionHex = 0x00030000,
            cameraHardwareLevel = "LIMITED",
            isLegacyCamera = false
        )
        val p23 = DeviceCapabilityManager.computeProfile(api23Budget)
        assertEquals(PerformanceTier.LOW, p23.effectiveTier)
        assertEquals(GraphicsPath.BASELINE_GLES2, p23.graphicsPath)
        assertEquals(1, p23.fewestMovesThreads)

        // 3. 3 GB Android 8.0 (API 26) mid-range phone
        val api26Mid = DeviceCapabilitiesSnapshot(
            apiLevel = 26,
            supportedAbis = listOf("arm64-v8a", "armeabi-v7a"),
            is64BitCapable = true,
            cpuCoreCount = 4,
            totalRamMb = 3072L,
            memoryClassMb = 192,
            isLowRamDevice = false,
            glEsVersionHex = 0x00030000,
            displayRefreshRateHz = 60f,
            smallestScreenWidthDp = 360,
            hasRearCamera = true,
            hasAutoFocus = true,
            cameraHardwareLevel = "LIMITED",
            isLegacyCamera = false
        )
        val p26 = DeviceCapabilityManager.computeProfile(api26Mid)
        assertEquals(PerformanceTier.MID, p26.effectiveTier)
        assertEquals(GraphicsPath.ENHANCED_GLES3, p26.graphicsPath)
        assertEquals(640, p26.scannerAnalysisWidth)
        assertEquals(480, p26.scannerAnalysisHeight)
        assertEquals(2, p26.fewestMovesThreads)
        assertTrue(p26.enableLiveArOverlay)

        // 4. 4 GB Android 11/13 (API 30/33) mid-range phone
        val api33Mid = api26Mid.copy(apiLevel = 33, totalRamMb = 4096L, cpuCoreCount = 8)
        val p33 = DeviceCapabilityManager.computeProfile(api33Mid)
        assertEquals(PerformanceTier.MID, p33.effectiveTier)
        assertEquals(GraphicsPath.ENHANCED_GLES3, p33.graphicsPath)
        assertEquals(2, p33.fewestMovesThreads)
    }

    @Test
    fun legacyCameraOrGles2FallbackNeverDisablesCoreScanningOr3DGuidance() {
        val gles2Only = pocoX6Snapshot().copy(glEsVersionHex = 0x00020000)
        val gles2Profile = DeviceCapabilityManager.computeProfile(gles2Only)
        assertEquals(GraphicsPath.BASELINE_GLES2, gles2Profile.graphicsPath)
        assertEquals(PerformanceTier.LOW, gles2Profile.effectiveTier)
        assertTrue("Notice must explain reduced feature calmly", gles2Profile.reducedCapabilityNotice!!.contains("OpenGL ES 2.0"))

        val legacyCam = pocoX6Snapshot().copy(isLegacyCamera = true, cameraHardwareLevel = "LEGACY")
        val legacyProfile = DeviceCapabilityManager.computeProfile(legacyCam)
        assertFalse("Legacy camera disables 6-DoF AR overlay", legacyProfile.enableLiveArOverlay)
        assertTrue("Legacy camera retains usable 3x3 scan resolution", legacyProfile.scannerAnalysisWidth >= 480)
        assertNotNull(legacyProfile.reducedCapabilityNotice)
    }

    @Test
    fun dynamicThermalAndMemoryPressureStepDownConcurrencyAndFeatures() {
        val base = pocoX6Snapshot()

        val hot = DeviceCapabilityManager.computeProfile(base, thermalTier = ThermalTier.HOT)
        assertEquals(PerformanceTier.MID, hot.effectiveTier)
        assertEquals(2, hot.fewestMovesThreads)
        assertTrue(hot.arMinIntervalMs >= 66L)

        val criticalThermal = DeviceCapabilityManager.computeProfile(base, thermalTier = ThermalTier.CRITICAL)
        assertEquals(PerformanceTier.LOW, criticalThermal.effectiveTier)
        assertEquals(1, criticalThermal.fewestMovesThreads)
        assertEquals(GraphicsPath.BASELINE_GLES2, criticalThermal.graphicsPath)
        assertFalse(criticalThermal.enableLiveArOverlay)

        val criticalMem = DeviceCapabilityManager.computeProfile(base, memoryPressure = MemoryPressureLevel.CRITICAL)
        assertEquals(PerformanceTier.LOW, criticalMem.effectiveTier)
        assertTrue(criticalMem.useCompactGlyphAtlas)
        assertFalse(criticalMem.enableLiveArOverlay)
        assertEquals(1, criticalMem.fewestMovesThreads)
        assertTrue(criticalMem.reducedCapabilityNotice!!.contains("Low memory", ignoreCase = true))
    }

    @Test
    fun gles2BaselineShadersAreStrictlyGlslEs100CompliantAndLowPoly() {
        val gles2Shaders = listOf(
            Cube3DRenderer.VERTEX_SHADER_GLES2,
            Cube3DRenderer.FRAGMENT_SHADER_GLES2,
            CurvedArrowOverlayRenderer.OCCLUSION_VS_GLES2,
            CurvedArrowOverlayRenderer.OCCLUSION_FS_GLES2,
            CurvedArrowOverlayRenderer.ARROW_VS_GLES2,
            CurvedArrowOverlayRenderer.ARROW_FS_GLES2
        )
        for (src in gles2Shaders) {
            assertFalse("GLES2 shader must not declare #version 300 es", src.contains("#version 300 es"))
            assertFalse("GLES2 shader must not use layout(location)", src.contains("layout(location"))
            assertFalse("GLES2 shader must not use mat3(uModel) constructor", src.contains("mat3(uModel)"))
            assertFalse("GLES2 shader must not call GLSL 3.0 texture()", Regex("\\btexture\\(").containsMatchIn(src))
        }
        assertTrue(Cube3DRenderer.FRAGMENT_SHADER_GLES2.contains("texture2D("))
        assertTrue(Cube3DRenderer.FRAGMENT_SHADER_GLES2.contains("gl_FragColor"))

        // Low-poly 18-segment GLES2 arrow uses strictly fewer vertices than 36-segment GLES3 arrow
        val (_, lowVerts) = CurvedArrowOverlayRenderer.buildCurvedRibbonArrow(1.9f, 0.25f, 132f, false, segments = 18)
        val (_, highVerts) = CurvedArrowOverlayRenderer.buildCurvedRibbonArrow(1.9f, 0.25f, 132f, false, segments = 36)
        assertTrue("GLES2 arrow vertices ($lowVerts) must be significantly smaller than GLES3 ($highVerts)", lowVerts < highVerts)
    }

    @Test
    fun responsiveFramingHandlesSmallOlderDisplaysAndHighResModernScreensWithoutClipping() {
        val screenSizes = listOf(
            320 to 480,   // Legacy compact 3.5-4" screen
            360 to 640,   // Standard low-end 720p portrait
            480 to 800,   // Classic WVGA portrait
            720 to 1280,  // HD 720p
            1080 to 1920, // FHD 16:9
            1220 to 2712, // POCO X6 5G 20:9
            800 to 480    // Landscape
        )
        for ((w, h) in screenSizes) {
            val framing = CubeCameraFraming.compute(w, h, targetVisualFill = 0.56f)
            assertTrue("Camera distance must exceed bounding radius at ${w}x${h}", framing.cameraDistance > CubeCameraFraming.CUBE_BOUNDING_RADIUS * 2.5f)
            assertTrue("Near plane must stay in front of cube at ${w}x${h}", framing.nearPlane < framing.cameraDistance - CubeCameraFraming.CUBE_BOUNDING_RADIUS)
            assertTrue("Far plane must enclose cube at ${w}x${h}", framing.farPlane > framing.cameraDistance + CubeCameraFraming.CUBE_BOUNDING_RADIUS)
        }
    }
}
