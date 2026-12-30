package com.cubeguide.app.data

import android.content.Context
import androidx.datastore.core.DataStore
import androidx.datastore.preferences.core.Preferences
import androidx.datastore.preferences.core.booleanPreferencesKey
import androidx.datastore.preferences.core.edit
import androidx.datastore.preferences.core.intPreferencesKey
import androidx.datastore.preferences.preferencesDataStore
import com.cubeguide.app.solver.SolveMode
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.catch
import kotlinx.coroutines.flow.map
import java.io.IOException

private val Context.cubeGuideDataStore: DataStore<Preferences> by preferencesDataStore(name = "cubeguide_prefs")

data class UserPreferences(
    val preferredMode: SolveMode = SolveMode.FAST_PRACTICAL,
    val hapticsEnabled: Boolean = true,
    val autoAdvanceVerification: Boolean = true,
    val colorblindSymbols: Boolean = false,
    val voiceCoachingEnabled: Boolean = false,
    val directToCameraLaunch: Boolean = false,
    val lightingTipDismissed: Boolean = false
)

class UserPreferencesRepository(private val context: Context) {

    val preferencesFlow: Flow<UserPreferences> = context.cubeGuideDataStore.data
        .catch { e ->
            if (e is IOException) emit(androidx.datastore.preferences.core.emptyPreferences()) else throw e
        }
        .map { p ->
            val modeId = p[KEY_PREFERRED_MODE] ?: SolveMode.FAST_PRACTICAL.id
            UserPreferences(
                preferredMode = if (modeId == SolveMode.FEWEST_MOVES.id) SolveMode.FEWEST_MOVES else SolveMode.FAST_PRACTICAL,
                hapticsEnabled = p[KEY_HAPTICS] ?: true,
                autoAdvanceVerification = p[KEY_AUTO_ADVANCE] ?: true,
                colorblindSymbols = p[KEY_COLORBLIND] ?: false,
                voiceCoachingEnabled = p[KEY_VOICE_COACHING] ?: false,
                directToCameraLaunch = p[KEY_DIRECT_CAMERA] ?: false,
                lightingTipDismissed = p[KEY_TIP_DISMISSED] ?: false
            )
        }

    suspend fun setPreferredMode(mode: SolveMode) {
        context.cubeGuideDataStore.edit { it[KEY_PREFERRED_MODE] = mode.id }
    }

    suspend fun setHapticsEnabled(enabled: Boolean) {
        context.cubeGuideDataStore.edit { it[KEY_HAPTICS] = enabled }
    }

    suspend fun setAutoAdvanceVerification(enabled: Boolean) {
        context.cubeGuideDataStore.edit { it[KEY_AUTO_ADVANCE] = enabled }
    }

    suspend fun setColorblindSymbols(enabled: Boolean) {
        context.cubeGuideDataStore.edit { it[KEY_COLORBLIND] = enabled }
    }

    suspend fun setVoiceCoachingEnabled(enabled: Boolean) {
        context.cubeGuideDataStore.edit { it[KEY_VOICE_COACHING] = enabled }
    }

    suspend fun setDirectToCameraLaunch(enabled: Boolean) {
        context.cubeGuideDataStore.edit { it[KEY_DIRECT_CAMERA] = enabled }
    }

    suspend fun dismissLightingTip() {
        context.cubeGuideDataStore.edit { it[KEY_TIP_DISMISSED] = true }
    }

    companion object {
        private val KEY_PREFERRED_MODE = intPreferencesKey("preferred_solve_mode")
        private val KEY_HAPTICS = booleanPreferencesKey("haptics_enabled")
        private val KEY_AUTO_ADVANCE = booleanPreferencesKey("auto_advance_verification")
        private val KEY_COLORBLIND = booleanPreferencesKey("colorblind_symbols")
        private val KEY_VOICE_COACHING = booleanPreferencesKey("voice_coaching_enabled")
        private val KEY_DIRECT_CAMERA = booleanPreferencesKey("direct_to_camera_launch")
        private val KEY_TIP_DISMISSED = booleanPreferencesKey("lighting_tip_dismissed")
    }
}
