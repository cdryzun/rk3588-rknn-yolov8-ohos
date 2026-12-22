package com.opi5p.rknnyolo

import com.opi5p.rknnyolo.model.RectFData
import com.opi5p.rknnyolo.model.computeDefaultCameraRotation
import com.opi5p.rknnyolo.model.computeViewportRect
import com.opi5p.rknnyolo.model.effectiveContentSize
import com.opi5p.rknnyolo.model.mapNormalizedBoxToView
import com.opi5p.rknnyolo.model.surfaceRotationToDegrees
import com.opi5p.rknnyolo.nativebridge.Detection
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class CoordinateMapperTest {

    @Test
    fun computeDefaultCameraRotation_opi5pOv13855FrontLandscape_returnsZero() {
        val rotation = computeDefaultCameraRotation(
            sensorOrientation = 270,
            displayRotationDeg = 90,
            isFrontFacing = true,
        )
        assertEquals(0, rotation)
    }

    @Test
    fun computeDefaultCameraRotation_frontCameraAllDisplayOrientations() {
        assertEquals(270, computeDefaultCameraRotation(270, 0, isFrontFacing = true))
        assertEquals(0, computeDefaultCameraRotation(270, 90, isFrontFacing = true))
        assertEquals(90, computeDefaultCameraRotation(270, 180, isFrontFacing = true))
        assertEquals(180, computeDefaultCameraRotation(270, 270, isFrontFacing = true))
    }

    @Test
    fun computeDefaultCameraRotation_backCameraAllDisplayOrientations() {
        assertEquals(90, computeDefaultCameraRotation(90, 0, isFrontFacing = false))
        assertEquals(0, computeDefaultCameraRotation(90, 90, isFrontFacing = false))
        assertEquals(270, computeDefaultCameraRotation(90, 180, isFrontFacing = false))
        assertEquals(180, computeDefaultCameraRotation(90, 270, isFrontFacing = false))
    }

    @Test
    fun computeDefaultCameraRotation_handlesNegativeAndWrappedAngles() {
        assertEquals(0, computeDefaultCameraRotation(-90, 90, isFrontFacing = true))
        assertEquals(90, computeDefaultCameraRotation(450, 0, isFrontFacing = false))
    }

    @Test
    fun surfaceRotationToDegrees_mapsStandardConstants() {
        assertEquals(0, surfaceRotationToDegrees(0))
        assertEquals(90, surfaceRotationToDegrees(1))
        assertEquals(180, surfaceRotationToDegrees(2))
        assertEquals(270, surfaceRotationToDegrees(3))
    }

    @Test
    fun effectiveContentSize_swapsOnlyOnQuarterTurns() {
        assertEquals(1280 to 720, effectiveContentSize(1280, 720, 0))
        assertEquals(720 to 1280, effectiveContentSize(1280, 720, 90))
        assertEquals(1280 to 720, effectiveContentSize(1280, 720, 180))
        assertEquals(720 to 1280, effectiveContentSize(1280, 720, 270))
    }

    @Test
    fun computeViewportRect_16by9MatchesFullScreen() {
        val rect = computeViewportRect(viewW = 1920, viewH = 1080, contentW = 1280, contentH = 720)
        assertEquals(0f, rect.left, 0.01f)
        assertEquals(0f, rect.top, 0.01f)
        assertEquals(1920f, rect.right, 0.01f)
        assertEquals(1080f, rect.bottom, 0.01f)
    }

    @Test
    fun computeViewportRect_4by3InLandscape16by9IsPillarboxedCentered() {
        val rect = computeViewportRect(viewW = 1920, viewH = 1080, contentW = 640, contentH = 480)
        assertEquals(240f, rect.left, 0.01f)
        assertEquals(0f, rect.top, 0.01f)
        assertEquals(1680f, rect.right, 0.01f)
        assertEquals(1080f, rect.bottom, 0.01f)
    }

    @Test
    fun computeViewportRect_squareInLandscape16by9IsPillarboxedCentered() {
        val rect = computeViewportRect(viewW = 1920, viewH = 1080, contentW = 640, contentH = 640)
        assertEquals(420f, rect.left, 0.01f)
        assertEquals(0f, rect.top, 0.01f)
        assertEquals(1500f, rect.right, 0.01f)
        assertEquals(1080f, rect.bottom, 0.01f)
    }

    @Test
    fun computeViewportRect_wideContentInSquareViewIsLetterboxedCentered() {
        val rect = computeViewportRect(viewW = 1000, viewH = 1000, contentW = 2000, contentH = 500)
        assertEquals(0f, rect.left, 0.01f)
        assertEquals(375f, rect.top, 0.01f)
        assertEquals(1000f, rect.right, 0.01f)
        assertEquals(625f, rect.bottom, 0.01f)
    }

    @Test
    fun computeViewportRect_invalidDimensionsReturnEmpty() {
        assertTrue(computeViewportRect(0, 1080, 1280, 720).isEmpty)
        assertTrue(computeViewportRect(1920, 1080, 0, 720).isEmpty)
        assertTrue(computeViewportRect(1920, -1, 1280, 720).isEmpty)
    }

    @Test
    fun mapNormalizedBoxToView_mapsAccuratelyInsidePillarboxedViewport() {
        val viewport = computeViewportRect(1920, 1080, 640, 480) // [240..1680] x [0..1080]
        val det = Detection(
            left = 0.25f,
            top = 0.5f,
            right = 0.75f,
            bottom = 1.0f,
            score = 0.88f,
            classId = 5,
        )
        val mapped = mapNormalizedBoxToView(det, viewport)
        assertEquals(600f, mapped.left, 0.01f)
        assertEquals(540f, mapped.top, 0.01f)
        assertEquals(1320f, mapped.right, 0.01f)
        assertEquals(1080f, mapped.bottom, 0.01f)
        assertEquals(0.88f, mapped.score, 0.001f)
        assertEquals(5, mapped.classId)
    }

    @Test
    fun mapNormalizedBoxToView_clampsOutOfRangeAndNormalizesInvertedCoordinates() {
        val viewport = RectFData(left = 100f, top = 50f, right = 900f, bottom = 550f)
        val det = Detection(
            left = 1.25f,
            top = 0.8f,
            right = -0.3f,
            bottom = -0.2f,
            score = 1.4f,
            classId = 0,
        )
        val mapped = mapNormalizedBoxToView(det, viewport)
        assertEquals(100f, mapped.left, 0.01f)
        assertEquals(50f, mapped.top, 0.01f)
        assertEquals(900f, mapped.right, 0.01f)
        assertEquals(450f, mapped.bottom, 0.01f)
        assertEquals(1.0f, mapped.score, 0.001f)
    }
}
