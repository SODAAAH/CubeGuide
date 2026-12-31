package com.cubeguide.app

import android.app.Application
import com.cubeguide.app.data.SolveHistoryDatabase
import com.cubeguide.app.data.UserPreferencesRepository
import com.cubeguide.app.solver.CubeSolverRepository
import com.cubeguide.app.system.DeviceCapabilityManager
import com.cubeguide.app.system.FeedbackController
import com.cubeguide.app.system.ThermalGovernor
import com.cubeguide.app.vision.hybrid.NeuralDetectorConfig
import com.cubeguide.app.vision.hybrid.NeuralFaceKeypointDetector
import com.cubeguide.app.vision.hybrid.OnnxCubeBboxDetector
import com.cubeguide.app.vision.hybrid.OnnxMobileNetV3FaceDetector
import com.cubeguide.app.vision.tracking.OpenCvInitializer
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.launch

class CubeGuideApplication : Application() {
    val appScope = CoroutineScope(SupervisorJob() + Dispatchers.Default)

    lateinit var deviceCapabilities: DeviceCapabilityManager
        private set
    lateinit var solverRepository: CubeSolverRepository
        private set
    lateinit var historyDb: SolveHistoryDatabase
        private set
    lateinit var preferencesRepository: UserPreferencesRepository
        private set
    lateinit var thermalGovernor: ThermalGovernor
        private set
    lateinit var feedbackController: FeedbackController
        private set
    lateinit var sharedNeuralDetector: OnnxMobileNetV3FaceDetector
        private set
    lateinit var sharedCubeBboxDetector: OnnxCubeBboxDetector
        private set

    override fun onCreate() {
        super.onCreate()
        deviceCapabilities = DeviceCapabilityManager(this)
        solverRepository = CubeSolverRepository()
        historyDb = SolveHistoryDatabase(this)
        preferencesRepository = UserPreferencesRepository(this)
        thermalGovernor = ThermalGovernor(this)
        feedbackController = FeedbackController(this)

        val startupProfile = deviceCapabilities.currentProfile
        sharedNeuralDetector = OnnxMobileNetV3FaceDetector(
            context = this,
            config = NeuralDetectorConfig(
                inputSize = 320,
                numThreads = startupProfile.neuralThreads.coerceIn(1, 2),
                preferGpuDelegate = false,
                modelAssetPath = OnnxMobileNetV3FaceDetector.DEFAULT_MODEL_ASSET_PATH
            )
        )
        sharedCubeBboxDetector = OnnxCubeBboxDetector(
            context = this,
            config = com.cubeguide.app.vision.hybrid.CubeBboxDetectorConfig(
                // Pin to 2 threads so ORT stays on Cortex-A78 big cores instead of spilling onto A55 cores
                numThreads = startupProfile.neuralThreads.coerceIn(1, 2)
            )
        )

        // Warm up native solver tables (~1.5 MB RAM), SQLite history, and thermal state off main thread.
        // On low-RAM devices (<2.6 GB or isLowRamDevice), defer OpenCV & ONNX native loading until camera opens.
        appScope.launch {
            if (!startupProfile.deferOpenCvWarmup) {
                OpenCvInitializer.ensureInitialized()
                if (startupProfile.allowNeuralInference) {
                    sharedCubeBboxDetector.ensureLoaded()
                    sharedNeuralDetector.ensureLoaded()
                }
            }
            solverRepository.warmup()
            historyDb.loadAll()
            val thermal = thermalGovernor.refreshIfDue()
            deviceCapabilities.updateThermalTier(thermal.tier)
        }
    }

    override fun onTrimMemory(level: Int) {
        super.onTrimMemory(level)
        if (::deviceCapabilities.isInitialized) {
            deviceCapabilities.onMemoryTrim(level)
        }
    }

    @Suppress("DEPRECATION")
    override fun onLowMemory() {
        super.onLowMemory()
        if (::deviceCapabilities.isInitialized) {
            deviceCapabilities.onMemoryTrim(TRIM_MEMORY_COMPLETE)
        }
    }
}
