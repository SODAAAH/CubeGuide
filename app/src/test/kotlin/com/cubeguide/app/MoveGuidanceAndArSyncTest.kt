package com.cubeguide.app

import com.cubeguide.app.model.CubeColor
import com.cubeguide.app.model.CubeMove
import com.cubeguide.app.model.CubeOrientation
import com.cubeguide.app.model.CubeState
import com.cubeguide.app.model.Face
import com.cubeguide.app.model.GuidanceActionKind
import com.cubeguide.app.model.UnifiedMoveInstruction
import com.cubeguide.app.model.WholeCubeAxis
import com.cubeguide.app.vision.tracking.CameraIntrinsics
import com.cubeguide.app.vision.tracking.MoveVerificationMachine
import com.cubeguide.app.vision.tracking.TrackingStatus
import com.cubeguide.app.vision.tracking.VerificationState
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.abs

class MoveGuidanceAndArSyncTest {

    @Test
    fun all18OuterMovesHaveExactBeginnerSubtitlesAndArrowKinematics() {
        val expectedSubtitles = mapOf(
            "R" to "Turn the right face clockwise",
            "R'" to "Turn the right face counterclockwise",
            "R2" to "Turn the right face halfway",
            "L" to "Turn the left face clockwise",
            "L'" to "Turn the left face counterclockwise",
            "L2" to "Turn the left face halfway",
            "U" to "Turn the top face clockwise",
            "U'" to "Turn the top face counterclockwise",
            "U2" to "Turn the top face halfway",
            "D" to "Turn the bottom face clockwise",
            "D'" to "Turn the bottom face counterclockwise",
            "D2" to "Turn the bottom face halfway",
            "F" to "Turn the front face clockwise",
            "F'" to "Turn the front face counterclockwise",
            "F2" to "Turn the front face halfway",
            "B" to "Turn the back face clockwise",
            "B'" to "Turn the back face counterclockwise",
            "B2" to "Turn the back face halfway"
        )

        assertEquals(18, CubeMove.ALL_18.size)
        for (move in CubeMove.ALL_18) {
            val expected = expectedSubtitles[move.notation]
            assertNotNull("Missing subtitle mapping for ${move.notation}", expected)
            assertEquals(expected, move.plainLanguageInstruction())

            val instruction = UnifiedMoveInstruction.buildForMove(
                canonicalState = CubeState.SOLVED,
                canonicalMove = move,
                activeOrientation = CubeOrientation.IDENTITY,
                stepIndex = 0,
                totalSteps = 18
            )
            assertEquals(GuidanceActionKind.FACE_TURN, instruction.kind)
            assertEquals(expected, instruction.primaryInstruction)
            assertEquals(move.notation, instruction.supplementaryNotation)
            assertEquals(move, instruction.viewMove)
            assertNull("Single-layer turn must never set wholeCubeRotation", instruction.wholeCubeRotation)
            assertEquals(move.face == Face.B, instruction.isHiddenBackFace)

            val kin = instruction.arrowKinematics
            assertNotNull(kin)
            assertEquals(move.face, kin!!.targetFace)
            when (move.quarterTurns) {
                1 -> {
                    assertEquals(-90f, kin.layerSweepAngleDeg, 1e-4f)
                    assertFalse(kin.isCounterClockwiseLookingAtFace)
                    assertFalse(kin.isHalfTurn)
                    assertFalse(kin.doubleArrowhead)
                    assertEquals(132f, kin.arrowSweepDeg, 1e-4f)
                }
                2 -> {
                    assertEquals(-180f, kin.layerSweepAngleDeg, 1e-4f)
                    assertTrue(kin.isHalfTurn)
                    assertTrue(kin.doubleArrowhead)
                    assertEquals(195f, kin.arrowSweepDeg, 1e-4f)
                }
                3 -> {
                    assertEquals(90f, kin.layerSweepAngleDeg, 1e-4f)
                    assertTrue(kin.isCounterClockwiseLookingAtFace)
                    assertFalse(kin.isHalfTurn)
                    assertFalse(kin.doubleArrowhead)
                    assertEquals(132f, kin.arrowSweepDeg, 1e-4f)
                }
            }
        }
    }

    @Test
    fun all24OrientationsAnd18MovesPreservePhysicalActionAcrossAr3DAndSubtitle() {
        assertEquals(24, CubeOrientation.ALL_24.size)
        val (scrambled, _) = CubeState.randomScramble(16, seed = 42L)

        for (orient in CubeOrientation.ALL_24) {
            val viewCube = orient.applyToState(scrambled)
            for (canonMove in CubeMove.ALL_18) {
                val instruction = UnifiedMoveInstruction.buildForMove(
                    canonicalState = scrambled,
                    canonicalMove = canonMove,
                    activeOrientation = orient,
                    stepIndex = 2,
                    totalSteps = 20
                )
                val viewMove = instruction.viewMove!!

                // 1. Round-trip physical <-> canonical remapping is exact
                assertEquals(canonMove, orient.remapViewMoveToCanonical(viewMove))

                // 2. Physical center color matches canonical move's center color in EVERY grip
                val canonicalTargetColor = scrambled.centerColor(canonMove.face)
                assertEquals(canonicalTargetColor, instruction.targetCenterColor)
                assertEquals(canonicalTargetColor, viewCube.centerColor(viewMove.face))

                // 3. Applying viewMove to the rotated 3D tutor cube produces the EXACT SAME physical cube
                // as applying canonMove to canonical state and rotating to the user's grip!
                val expectedAfterCanon = orient.applyToState(scrambled.applyMove(canonMove))
                val actualAfterView = viewCube.applyMove(viewMove)
                assertEquals(
                    "Mismatch for orient=${orient.id}, move=${canonMove.notation} -> ${viewMove.notation}",
                    expectedAfterCanon,
                    actualAfterView
                )

                // 4. AR arrow kinematics, 3D tutor highlight face, and plain-language subtitle agree 100%
                assertEquals(viewMove.face, instruction.arrowKinematics!!.targetFace)
                assertEquals(viewMove.isHalfTurn, instruction.arrowKinematics.isHalfTurn)
                assertEquals(viewMove.isCounterClockwise, instruction.arrowKinematics.isCounterClockwiseLookingAtFace)
                assertEquals(viewMove.plainLanguageInstruction(), instruction.primaryInstruction)
                assertTrue(
                    "Detail text must anchor to physical center color ${canonicalTargetColor.displayName}",
                    instruction.touchAndDirectionDetail.contains(canonicalTargetColor.displayName, ignoreCase = true)
                )
            }
        }
    }

    @Test
    fun cameraOrientationChangeDynamicallyRemapsOverlay3DCubeAndSubtitleWithoutDisagreement() {
        val (s0, _) = CubeState.randomScramble(14, seed = 99L)
        val canonMove = CubeMove.parse("R'")!! // Red center in standard Western scheme
        val machine = MoveVerificationMachine(settleWindowMs = 300L)

        // Initially IDENTITY (Green Front, White Up): canonical R' is physical R' ("Turn the right face counterclockwise")
        val initialSnap = machine.onObservation(s0, canonMove, s0.faceStickers(Face.F), TrackingStatus.LOCKED_6DOF, true, 1000L)
        val initialGuidance = UnifiedMoveInstruction.buildForMove(s0, canonMove, initialSnap.activeOrientation, 0, 12)
        assertEquals("R'", initialGuidance.supplementaryNotation)
        assertEquals("Turn the right face counterclockwise", initialGuidance.primaryInstruction)
        assertEquals(Face.R, initialGuidance.arrowKinematics!!.targetFace)
        assertEquals(90f, initialGuidance.arrowKinematics.layerSweepAngleDeg, 1e-4f)

        // User rotates entire cube in hands so Red (canonical R) now faces the camera (White still Up)
        val redFrontOrient = CubeOrientation.findByFrontAndUp(Face.R, Face.U)!!
        val observedRedFront = redFrontOrient.applyToState(s0).faceStickers(Face.F)
        val rotatedSnap = machine.onObservation(s0, canonMove, observedRedFront, TrackingStatus.LOCKED_6DOF, true, 1100L)

        assertEquals(VerificationState.WAITING, rotatedSnap.state)
        assertEquals(redFrontOrient.id, rotatedSnap.activeOrientation.id)

        // UnifiedMoveInstruction now remaps R' -> F' seamlessly across AR arrow, 3D cube, and subtitle!
        val rotatedGuidance = UnifiedMoveInstruction.buildForMove(s0, canonMove, rotatedSnap.activeOrientation, 0, 12)
        assertEquals("F'", rotatedGuidance.supplementaryNotation)
        assertEquals("Turn the front face counterclockwise", rotatedGuidance.primaryInstruction)
        assertEquals(Face.F, rotatedGuidance.arrowKinematics!!.targetFace)
        assertEquals(90f, rotatedGuidance.arrowKinematics.layerSweepAngleDeg, 1e-4f)
        assertEquals(CubeColor.RED, rotatedGuidance.targetCenterColor)
        assertEquals(CubeColor.RED, rotatedGuidance.expectedFrontColor)
        assertEquals(CubeColor.WHITE, rotatedGuidance.expectedTopColor)
    }

    @Test
    fun wholeCubeOrientationAssistantUsesActualScannedColorsIncludingNonstandardSchemes() {
        // Construct a valid Japanese color scheme cube (White opposite Blue, Yellow opposite Green, Red opposite Orange)
        val japaneseSchemeMap = mapOf(
            CubeColor.WHITE to CubeColor.WHITE,   // U = White
            CubeColor.RED to CubeColor.RED,       // R = Red
            CubeColor.GREEN to CubeColor.YELLOW,  // F = Yellow (nonstandard!)
            CubeColor.YELLOW to CubeColor.BLUE,   // D = Blue (nonstandard!)
            CubeColor.ORANGE to CubeColor.ORANGE, // L = Orange
            CubeColor.BLUE to CubeColor.GREEN     // B = Green (nonstandard!)
        )
        val japaneseSolved = CubeState(CubeState.SOLVED.stickers.map { japaneseSchemeMap.getValue(it) })

        for (fromOrient in CubeOrientation.ALL_24) {
            val targetOrient = CubeOrientation.IDENTITY
            val guidance = UnifiedMoveInstruction.buildOrientationCorrection(
                canonicalState = japaneseSolved,
                currentOrientation = fromOrient,
                targetOrientation = targetOrient,
                stepIndex = 0,
                totalSteps = 15
            )
            // Must be strictly WHOLE_CUBE_ROTATION — NEVER confused with a single-layer face turn!
            assertEquals(GuidanceActionKind.WHOLE_CUBE_ROTATION, guidance.kind)
            assertNull("Whole-cube rotation must not set a single-layer viewMove", guidance.viewMove)
            assertNull("Whole-cube rotation must not set single-layer arrowKinematics", guidance.arrowKinematics)
            assertNotNull("Whole-cube rotation step must be populated", guidance.wholeCubeRotation)

            val rot = guidance.wholeCubeRotation!!
            assertTrue(rot.quarterTurns in 1..3)
            assertTrue(rot.axis in listOf(WholeCubeAxis.X, WholeCubeAxis.Y, WholeCubeAxis.Z))
            assertEquals(CubeColor.YELLOW, guidance.expectedFrontColor)
            assertEquals(CubeColor.WHITE, guidance.expectedTopColor)
            assertTrue(
                "Must anchor to actual scanned YELLOW front center, not hardcoded Green/Blue",
                guidance.holdingReferenceLine.contains("YELLOW center facing you")
            )
            assertTrue(
                "Must anchor to actual scanned WHITE top center",
                guidance.holdingReferenceLine.contains("WHITE center on top")
            )
        }
    }

    @Test
    fun optimal3DViewAnglesExposeEveryFaceIncludingBackAndBottom() {
        val rightAngles = UnifiedMoveInstruction.optimalCameraAnglesForFace(Face.R)
        val leftAngles = UnifiedMoveInstruction.optimalCameraAnglesForFace(Face.L)
        val backAngles = UnifiedMoveInstruction.optimalCameraAnglesForFace(Face.B)
        val downAngles = UnifiedMoveInstruction.optimalCameraAnglesForFace(Face.D)
        val upAngles = UnifiedMoveInstruction.optimalCameraAnglesForFace(Face.U)

        assertTrue("Right face view should yaw negatively to expose +X", rightAngles.first < 0f)
        assertTrue("Left face view should yaw positively to expose -X", leftAngles.first > 0f)
        assertTrue("Back face view must orbit behind cube (|yaw| > 110°)", abs(backAngles.first) > 110f)
        assertTrue("Bottom face view must tilt upward (pitch < 0°)", downAngles.second < 0f)
        assertTrue("Top face view must tilt downward (pitch > 25°)", upAngles.second > 25f)
    }

    @Test
    fun wrongMoveUndoCorrectionTrackingLossAndDesyncFlowStayConsistent() {
        val (s0, _) = CubeState.randomScramble(15, seed = 77L)
        val target = CubeMove.parse("U")!!
        val wrongMove = CubeMove.parse("U'")!!
        val sWrong = s0.applyMove(wrongMove)

        val machine = MoveVerificationMachine(settleWindowMs = 250L, desyncTimeoutMs = 1000L)
        machine.onObservation(s0, target, sWrong.faceStickers(Face.F), TrackingStatus.LOCKED_6DOF, true, 5000L)
        val wrongSnap = machine.onObservation(s0, target, sWrong.faceStickers(Face.F), TrackingStatus.LOCKED_6DOF, true, 5300L)

        assertEquals(VerificationState.WRONG_MOVE, wrongSnap.state)
        assertEquals(CubeMove.parse("U"), wrongSnap.undoCorrectionMove)
        assertEquals(sWrong, wrongSnap.observedWrongCubeState)

        // Synchronized Undo guidance points both AR arrow and 3D cube to the exact recovery move
        val undoGuidance = UnifiedMoveInstruction.buildForMove(
            canonicalState = s0,
            canonicalMove = target,
            activeOrientation = wrongSnap.activeOrientation,
            stepIndex = 3,
            totalSteps = 18,
            overrideViewMove = wrongSnap.undoCorrectionMove,
            isCorrection = true
        )
        assertEquals(GuidanceActionKind.UNDO_CORRECTION, undoGuidance.kind)
        assertEquals(CubeMove.parse("U"), undoGuidance.viewMove)
        assertEquals(Face.U, undoGuidance.arrowKinematics!!.targetFace)
        assertTrue(undoGuidance.primaryInstruction.startsWith("Undo:"))

        // Tracking loss transitions honestly without falsely confirming the step
        val lostSnap = machine.onObservation(s0, target, null, TrackingStatus.LOST_FALLBACK, true, 5500L)
        assertEquals(VerificationState.TRACKING_LOST, lostSnap.state)

        // Persistent unrecognizable stickers transition to DESYNCHRONIZED (triggers Orientation Assistant)
        val scrambledFar = CubeState.SOLVED.applyMoves("R U F' L2 D B' R2 U' F")
        val bogusFront = scrambledFar.faceStickers(Face.F)
        machine.onObservation(s0, target, bogusFront, TrackingStatus.LOCKED_6DOF, true, 6000L)
        val desyncSnap = machine.onObservation(s0, target, bogusFront, TrackingStatus.LOCKED_6DOF, true, 7200L)
        assertEquals(VerificationState.DESYNCHRONIZED, desyncSnap.state)
    }

    @Test
    fun pocoX6SensorIntrinsicsScalingAndFillCenterPreviewPreserveSquarePixels() {
        // Real hardware values queried via ADB on POCO X6 5G (garnet) Camera 0:
        // LENS_INTRINSIC_CALIBRATION = [3354.70, 3354.70, 2312.0, 1736.0, 0.0] on 4624x3472 active array
        val rawSensor = CameraIntrinsics(
            fx = 3354.70,
            fy = 3354.70,
            cx = 2312.0,
            cy = 1736.0,
            width = 4624,
            height = 3472
        )

        // Scaled to upright portrait 16:9 analysis frame (270x480 or 360x640)
        val uprightAnalysis = rawSensor.scaledTo(270, 480)
        assertEquals(270, uprightAnalysis.width)
        assertEquals(480, uprightAnalysis.height)
        // Pixels MUST remain square (fx == fy) — eliminates the 2.37x vertical stretch bug!
        assertEquals(uprightAnalysis.fx, uprightAnalysis.fy, 1e-6)
        assertEquals(135.0, uprightAnalysis.cx, 1e-6)
        assertEquals(240.0, uprightAnalysis.cy, 1e-6)
        // Expected scale = max(270 / 3472, 480 / 4624) = 480 / 4624 = 0.1038062 -> f ~ 348.24 px
        val expectedF = 3354.70 * (480.0 / 4624.0)
        assertEquals(expectedF, uprightAnalysis.fx, 0.5)

        // Mapped to POCO X6 5G full-screen 20:9 PreviewView (1220 x 2712, FILL_CENTER crops left/right slightly)
        val previewIntr = uprightAnalysis.forFillCenterPreview(1220, 2712)
        assertEquals(1220, previewIntr.width)
        assertEquals(2712, previewIntr.height)
        // Uniform FILL_CENTER scaling preserves square pixels in preview space too!
        assertEquals(previewIntr.fx, previewIntr.fy, 1e-4)
        assertEquals(610.0, previewIntr.cx, 1e-4)
        assertEquals(1356.0, previewIntr.cy, 1e-4)
    }

    @Test
    fun ippeSquareZ0FrontPlaneShiftsAccuratelyToCubeCenterInOpenGlSpace() {
        // Upright front-facing cube in OpenCV camera frame:
        // object +X -> cam +X, object +Y -> cam -Y (up), object +Z -> cam -Z (toward camera)
        val rOpenCv = doubleArrayOf(
            1.0,  0.0,  0.0,
            0.0, -1.0,  0.0,
            0.0,  0.0, -1.0
        )
        val frontPlaneZ = 0.18 // front face 18 cm from camera
        val tPlane = doubleArrayOf(0.0, 0.0, frontPlaneZ)

        val tCube = com.cubeguide.app.vision.tracking.ArCubeTracker.shiftFrontPlaneToCubeCenter(rOpenCv, tPlane)
        // Cube center must sit 28.5 mm FURTHER from the camera than the front face
        assertEquals(0.0, tCube[0], 1e-9)
        assertEquals(0.0, tCube[1], 1e-9)
        assertEquals(frontPlaneZ + 0.0285, tCube[2], 1e-9)

        // Converting to OpenGL ModelView must map:
        // - cube center (0, 0, 0) -> (0, 0, -0.2085)
        // - front face center (0, 0, +0.0285) -> (0, 0, -0.18)
        val mv = com.cubeguide.app.vision.tracking.ArCubeTracker.buildOpenGlModelView(rOpenCv, tCube)
        assertEquals(1.0f, mv[0], 1e-6f)   // +X right
        assertEquals(1.0f, mv[5], 1e-6f)   // +Y up
        assertEquals(1.0f, mv[10], 1e-6f)  // +Z toward camera
        assertEquals(-(frontPlaneZ + 0.0285).toFloat(), mv[14], 1e-5f)
        val frontCenterGlZ = mv[10] * 0.0285f + mv[14]
        assertEquals(-frontPlaneZ.toFloat(), frontCenterGlZ, 1e-5f)
    }

    @Test
    fun shouldShowCameraFaceArrowHidesBackFaceAndMismatchedGrips() {
        val id = CubeOrientation.IDENTITY
        val upsideDown = CubeOrientation.findByFrontAndUp(Face.F, Face.D)!!

        // Locked, visible, aligned -> show arrow
        assertTrue(UnifiedMoveInstruction.shouldShowCameraFaceArrow(true, false, id, id))
        assertTrue(UnifiedMoveInstruction.shouldShowCameraFaceArrow(true, false, id, null))
        // Hidden back face -> NEVER draw buried rear arrow
        assertFalse(UnifiedMoveInstruction.shouldShowCameraFaceArrow(true, true, id, id))
        // Mismatched grip (e.g. Top White vs Top Yellow) -> NEVER draw arrow on wrong layer
        assertFalse(UnifiedMoveInstruction.shouldShowCameraFaceArrow(true, false, id, upsideDown))
        // Unlocked -> hide
        assertFalse(UnifiedMoveInstruction.shouldShowCameraFaceArrow(false, false, id, id))
    }

    @Test
    fun turnAroundCameraTextAppearsOnlyWhenCubeNeedsTurningOrBackFace() {
        val id = CubeOrientation.IDENTITY
        val upsideDown = CubeOrientation.findByFrontAndUp(Face.F, Face.D)!!
        val backFront = CubeOrientation.findByFrontAndUp(Face.B, Face.U)!!

        val frontMove = UnifiedMoveInstruction.buildForMove(CubeState.SOLVED, CubeMove.parse("R")!!, id, 0, 5)
        // Aligned visible move -> no clutter text
        assertNull(UnifiedMoveInstruction.turnAroundCameraText(frontMove, true, id))
        assertNull(UnifiedMoveInstruction.turnAroundCameraText(frontMove, false, upsideDown))
        // Upside-down or turned-around cube -> clear single-line text
        assertTrue(UnifiedMoveInstruction.turnAroundCameraText(frontMove, true, upsideDown)!!.contains("upside down", ignoreCase = true))
        assertTrue(UnifiedMoveInstruction.turnAroundCameraText(frontMove, true, backFront)!!.contains("Turn cube around", ignoreCase = true))

        // Back-face move -> clear turn-around text
        val backMove = UnifiedMoveInstruction.buildForMove(CubeState.SOLVED, CubeMove.parse("B2")!!, id, 0, 5)
        assertTrue(UnifiedMoveInstruction.turnAroundCameraText(backMove, true, id)!!.contains("Turn cube around", ignoreCase = true))
    }
}
