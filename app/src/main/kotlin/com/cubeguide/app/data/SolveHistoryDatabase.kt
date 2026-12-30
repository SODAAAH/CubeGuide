package com.cubeguide.app.data

import android.content.ContentValues
import android.content.Context
import android.database.sqlite.SQLiteDatabase
import android.database.sqlite.SQLiteOpenHelper
import com.cubeguide.app.solver.OptimalityStatus
import com.cubeguide.app.solver.SolveMode
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.withContext

data class SolveHistoryRecord(
    val id: Long,
    val timestampMs: Long,
    val canonicalFacelet: String,
    val movesNotation: String,
    val moveCount: Int,
    val solveComputeMs: Long,
    val userElapsedMs: Long,
    val mode: SolveMode,
    val optimality: OptimalityStatus
)

/**
 * Fully offline SQLite persistence for local solve history.
 * Zero network sync, zero external telemetry.
 */
class SolveHistoryDatabase(context: Context) :
    SQLiteOpenHelper(context.applicationContext, DB_NAME, null, DB_VERSION) {

    private val _records = MutableStateFlow<List<SolveHistoryRecord>>(emptyList())
    val records: StateFlow<List<SolveHistoryRecord>> = _records.asStateFlow()

    override fun onCreate(db: SQLiteDatabase) {
        db.execSQL(
            """
            CREATE TABLE IF NOT EXISTS $TABLE_SOLVES (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp_ms INTEGER NOT NULL,
                canonical_facelet TEXT NOT NULL,
                moves_notation TEXT NOT NULL,
                move_count INTEGER NOT NULL,
                solve_compute_ms INTEGER NOT NULL,
                user_elapsed_ms INTEGER NOT NULL,
                mode_id INTEGER NOT NULL,
                optimality TEXT NOT NULL
            )
            """.trimIndent()
        )
    }

    override fun onUpgrade(db: SQLiteDatabase, oldVersion: Int, newVersion: Int) {
        // Additive future migrations preserve user history
    }

    suspend fun loadAll() = withContext(Dispatchers.IO) {
        _records.value = queryAllSync()
    }

    suspend fun insertSolve(
        canonicalFacelet: String,
        movesNotation: String,
        moveCount: Int,
        solveComputeMs: Long,
        userElapsedMs: Long,
        mode: SolveMode,
        optimality: OptimalityStatus,
        timestampMs: Long = System.currentTimeMillis()
    ): Long = withContext(Dispatchers.IO) {
        val values = ContentValues().apply {
            put("timestamp_ms", timestampMs)
            put("canonical_facelet", canonicalFacelet)
            put("moves_notation", movesNotation)
            put("move_count", moveCount)
            put("solve_compute_ms", solveComputeMs)
            put("user_elapsed_ms", userElapsedMs)
            put("mode_id", mode.id)
            put("optimality", optimality.wireName)
        }
        val rowId = writableDatabase.insert(TABLE_SOLVES, null, values)
        _records.value = queryAllSync()
        rowId
    }

    suspend fun deleteSolve(id: Long) = withContext(Dispatchers.IO) {
        writableDatabase.delete(TABLE_SOLVES, "id = ?", arrayOf(id.toString()))
        _records.value = queryAllSync()
    }

    suspend fun clearAll() = withContext(Dispatchers.IO) {
        writableDatabase.delete(TABLE_SOLVES, null, null)
        _records.value = emptyList()
    }

    private fun queryAllSync(): List<SolveHistoryRecord> {
        val out = mutableListOf<SolveHistoryRecord>()
        readableDatabase.query(
            TABLE_SOLVES,
            null,
            null,
            null,
            null,
            null,
            "timestamp_ms DESC",
            "100"
        ).use { c ->
            val idxId = c.getColumnIndexOrThrow("id")
            val idxTs = c.getColumnIndexOrThrow("timestamp_ms")
            val idxFacelet = c.getColumnIndexOrThrow("canonical_facelet")
            val idxMoves = c.getColumnIndexOrThrow("moves_notation")
            val idxCount = c.getColumnIndexOrThrow("move_count")
            val idxCompute = c.getColumnIndexOrThrow("solve_compute_ms")
            val idxElapsed = c.getColumnIndexOrThrow("user_elapsed_ms")
            val idxMode = c.getColumnIndexOrThrow("mode_id")
            val idxOpt = c.getColumnIndexOrThrow("optimality")

            while (c.moveToNext()) {
                val modeId = c.getInt(idxMode)
                out.add(
                    SolveHistoryRecord(
                        id = c.getLong(idxId),
                        timestampMs = c.getLong(idxTs),
                        canonicalFacelet = c.getString(idxFacelet),
                        movesNotation = c.getString(idxMoves),
                        moveCount = c.getInt(idxCount),
                        solveComputeMs = c.getLong(idxCompute),
                        userElapsedMs = c.getLong(idxElapsed),
                        mode = if (modeId == SolveMode.FEWEST_MOVES.id) SolveMode.FEWEST_MOVES else SolveMode.FAST_PRACTICAL,
                        optimality = OptimalityStatus.fromWire(c.getString(idxOpt))
                    )
                )
            }
        }
        return out
    }

    companion object {
        private const val DB_NAME = "cubeguide_history.db"
        private const val DB_VERSION = 1
        private const val TABLE_SOLVES = "solves"
    }
}
