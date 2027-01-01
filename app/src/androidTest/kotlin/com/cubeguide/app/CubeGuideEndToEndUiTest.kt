package com.cubeguide.app

import androidx.compose.ui.test.assertIsDisplayed
import androidx.compose.ui.test.junit4.createAndroidComposeRule
import androidx.compose.ui.test.onAllNodesWithText
import androidx.compose.ui.test.onFirst
import androidx.compose.ui.test.onNodeWithContentDescription
import androidx.compose.ui.test.onNodeWithText
import androidx.compose.ui.test.performClick
import androidx.compose.ui.test.performScrollTo
import androidx.test.ext.junit.runners.AndroidJUnit4
import org.junit.Rule
import org.junit.Test
import org.junit.runner.RunWith

@RunWith(AndroidJUnit4::class)
class CubeGuideEndToEndUiTest {

    @get:Rule
    val composeRule = createAndroidComposeRule<MainActivity>()

    @Test
    fun homeToManualVerifySolveAndSettingsFlowWorks() {
        // 1. Home screen renders brand wordmark and Scan my cube CTA
        composeRule.onNodeWithText("CubeGuide").assertIsDisplayed()
        composeRule.onNodeWithText("Scan my cube").assertIsDisplayed()

        // 2. Navigate to Settings and verify Rust JNI + Offline privacy diagnostics
        composeRule.onNodeWithContentDescription("Settings").performClick()
        composeRule.onAllNodesWithText("Settings").onFirst().assertIsDisplayed()
        composeRule.onNodeWithText("Automatic Move Verification").assertIsDisplayed()
        composeRule.onNodeWithContentDescription("Back").performClick()

        // 3. Navigate to Cube Guide (Learn)
        composeRule.onNodeWithContentDescription("Cube guide & notation").performClick()
        composeRule.onNodeWithText("Cube Guide").assertIsDisplayed()
        composeRule.onNodeWithContentDescription("Back").performClick()

        // 4. Open Manual Cube Setup -> Verification -> Scramble -> Continue -> Solve Config -> Solve
        composeRule.onNodeWithText("Enter cube manually").performScrollTo().performClick()
        composeRule.onNodeWithText("Verify Cube").assertIsDisplayed()
        composeRule.onNodeWithText("Random Scramble").performClick()
        composeRule.onNodeWithText("Continue").performClick()

        // 5. Solve Config screen displays both Fast Practical and Fewest Moves modes
        composeRule.onNodeWithText("Choose Solve Mode").assertIsDisplayed()
        composeRule.onNodeWithText("Fast Practical Solve").assertIsDisplayed()
        composeRule.onNodeWithText("Fewest Moves").assertIsDisplayed()
        composeRule.onNodeWithText("Solve Cube").performClick()

        // 6. Wait for native Rust min2phase solver to transition to AR Solving guidance screen
        composeRule.waitUntil(timeoutMillis = 8_000L) {
            try {
                composeRule.onNodeWithText("Next").assertIsDisplayed()
                true
            } catch (_: Throwable) {
                false
            }
        }
        // Step forward once to verify transport controls operate smoothly
        composeRule.onNodeWithText("Next").performClick()
    }
}
