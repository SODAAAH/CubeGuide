package com.cubeguide.app

import android.app.Application
import com.cubeguide.app.data.SolveHistoryDatabase
import com.cubeguide.app.data.UserPreferencesRepository
import com.cubeguide.app.solver.CubeSolverRepository
import com.cubeguide.app.system.FeedbackController
import com.cubeguide.app.system.ThermalGovernor
import com.cubeguide.app.vision.tracking.OpenCvInitializer
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.launch

class CubeGuideApplication : Application() {
    val appScope = CoroutineScope(SupervisorJob() + Dispatchers.Default)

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

    override fun onCreate() {
        super.onCreate()
        solverRepository = CubeSolverRepository()
        historyDb = SolveHistoryDatabase(this)
        preferencesRepository = UserPreferencesRepository(this)
        thermalGovernor = ThermalGovernor(this)
        feedbackController = FeedbackController(this)

        // Warm up OpenCV, min2phase tables (~1.5 MB RAM, ~150 ms), and SQLite history off main thread
        appScope.launch {
            OpenCvInitializer.ensureInitialized()
            solverRepository.warmup()
            historyDb.loadAll()
            thermalGovernor.refreshIfDue()
        }
    }
}
