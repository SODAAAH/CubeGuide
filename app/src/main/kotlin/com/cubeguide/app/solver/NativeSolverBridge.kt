package com.cubeguide.app.solver

/**
 * Callback invoked from native Rust threads whenever Fewest Moves finds a strictly shorter solution.
 * Kept via ProGuard/R8 rules.
 */
interface NativeSolveProgressCallback {
    fun onBestLengthFound(bestLen: Int, probes: Long, elapsedMs: Long)
}

/**
 * JNI bridge to `libcubeguide_solver.so` (MIT-licensed cs0x7f/min2phase Rust core).
 * Isolated from Android UI and CameraX layers so the solver can be tested independently.
 */
object NativeSolverBridge {

    @Volatile
    private var loaded: Boolean = false

    @Volatile
    private var loadError: String? = null

    init {
        try {
            System.loadLibrary("cubeguide_solver")
            loaded = nativeIsLoaded()
        } catch (t: Throwable) {
            loaded = false
            loadError = t.message ?: t.javaClass.simpleName
        }
    }

    fun isAvailable(): Boolean = loaded
    fun getLoadError(): String? = loadError

    @JvmStatic
    external fun nativeIsLoaded(): Boolean

    @JvmStatic
    external fun nativeInitTables(): Long

    @JvmStatic
    external fun nativeNextRequestId(): Long

    @JvmStatic
    external fun nativeCancelSolve(requestId: Long)

    @JvmStatic
    external fun nativeValidateCube(facelet: String): Int

    @JvmStatic
    external fun nativeApplyMoves(facelet: String, moves: String): String?

    @JvmStatic
    external fun nativeSolve(
        requestId: Long,
        facelet: String,
        modeId: Int,
        budgetMs: Long,
        maxThreads: Int,
        progressCallback: NativeSolveProgressCallback?
    ): String
}
