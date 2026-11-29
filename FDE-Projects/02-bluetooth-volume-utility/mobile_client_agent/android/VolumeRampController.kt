package com.bluetooth.volume.agent

import android.media.AudioManager
import kotlinx.coroutines.*
import org.json.JSONObject
import kotlin.math.abs

/**
 * Executes smooth asymmetric volume ramping.
 * Steps up gently (e.g. 80ms) to avoid startle, steps down swiftly (30ms) to protect hearing.
 */
class VolumeRampController(private val audioManager: AudioManager) {

    fun executeRamp(streamType: Int, toStep: Int, rampPlan: JSONObject?) {
        val currentStep = audioManager.getStreamVolume(streamType)
        if (currentStep == toStep) return

        val enabled = rampPlan?.optBoolean("enabled", false) ?: false
        val intervalMs = rampPlan?.optLong("step_interval_ms", 50L) ?: 50L

        if (!enabled) {
            audioManager.setStreamVolume(streamType, toStep, 0)
            return
        }

        CoroutineScope(Dispatchers.Default).launch {
            val stepDelta = if (toStep > currentStep) 1 else -1
            var step = currentStep

            while (step != toStep) {
                step += stepDelta
                audioManager.setStreamVolume(streamType, step, 0)
                delay(intervalMs)
            }
        }
    }
}
