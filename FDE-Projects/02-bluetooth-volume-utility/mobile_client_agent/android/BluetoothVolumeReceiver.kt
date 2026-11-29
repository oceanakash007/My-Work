package com.bluetooth.volume.agent

import android.bluetooth.BluetoothA2dp
import android.bluetooth.BluetoothDevice
import android.bluetooth.BluetoothProfile
import android.content.BroadcastReceiver
import android.content.Context
import android.content.Intent
import android.media.AudioManager
import android.os.Build
import android.util.Log
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import org.json.JSONObject
import java.net.HttpURLConnection
import java.net.URL
import java.time.Instant
import java.util.UUID

/**
 * Android BroadcastReceiver for Bluetooth Connection Events.
 * Intercepts ACL and A2DP state changes and triggers the Volume Decision Engine.
 */
class BluetoothVolumeReceiver : BroadcastReceiver() {

    companion object {
        private const val TAG = "BtVolAgent"
        private const val BACKEND_URL = "https://btvol.local.internal/api/v1/telemetry/event"
        private const val API_KEY = "dev-btvol-key-change-me"
    }

    override fun onReceive(context: Context, intent: Intent) {
        val action = intent.action ?: return
        val device: BluetoothDevice? = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
            intent.getParcelableExtra(BluetoothDevice.EXTRA_DEVICE, BluetoothDevice::class.java)
        } else {
            @Suppress("DEPRECATION")
            intent.getParcelableExtra(BluetoothDevice.EXTRA_DEVICE)
        }

        val macAddress = device?.address ?: return

        when (action) {
            BluetoothDevice.ACTION_ACL_CONNECTED,
            BluetoothA2dp.ACTION_CONNECTION_STATE_CHANGED -> {
                val state = intent.getIntExtra(BluetoothProfile.EXTRA_STATE, BluetoothProfile.STATE_CONNECTED)
                if (state == BluetoothProfile.STATE_CONNECTED) {
                    Log.i(TAG, "Accessory connected: $macAddress. Evaluating volume targets...")
                    dispatchTelemetry(context, macAddress, "CONNECTED")
                } else if (state == BluetoothProfile.STATE_DISCONNECTED) {
                    Log.i(TAG, "Accessory disconnected: $macAddress. Restoring defaults...")
                    dispatchTelemetry(context, macAddress, "DISCONNECTED")
                }
            }
        }
    }

    private fun dispatchTelemetry(context: Context, macAddress: String, eventType: String) {
        val audioManager = context.getSystemService(Context.AUDIO_SERVICE) as AudioManager
        val currentMedia = audioManager.getStreamVolume(AudioManager.STREAM_MUSIC)
        val maxMedia = audioManager.getStreamMaxVolume(AudioManager.STREAM_MUSIC)
        val mediaPct = (currentMedia.toFloat() / maxMedia * 100).toInt()

        CoroutineScope(Dispatchers.IO).launch {
            try {
                val payload = JSONObject().apply {
                    put("event_id", UUID.randomUUID().toString())
                    put("event_type", eventType)
                    put("mac_address", macAddress)
                    put("device_timestamp", Instant.now().toString())
                    put("platform", "ANDROID")
                    put("os_version", Build.VERSION.RELEASE)
                    put("agent_version", "2.0.0")
                    put("current_levels", JSONObject().apply {
                        put("media", mediaPct)
                        put("notification", 50)
                        put("in_call_voice", 60)
                        put("system_alert", 50)
                    })
                    put("active_call", audioManager.mode == AudioManager.MODE_IN_CALL)
                }

                val conn = URL(BACKEND_URL).openConnection() as HttpURLConnection
                conn.requestMethod = "POST"
                conn.setRequestProperty("Content-Type", "application/json")
                conn.setRequestProperty("X-API-Key", API_KEY)
                conn.doOutput = true

                conn.outputStream.use { os ->
                    os.write(payload.toString().toByteArray(Charsets.UTF_8))
                }

                if (conn.responseCode == 200) {
                    val resp = conn.inputStream.bufferedReader().use { it.readText() }
                    val jsonResp = JSONObject(resp)
                    applyVolumeTargets(context, jsonResp)
                }
            } catch (e: Exception) {
                Log.e(TAG, "Failed to dispatch telemetry event", e)
            }
        }
    }

    private fun applyVolumeTargets(context: Context, result: JSONObject) {
        val targets = result.optJSONObject("targets") ?: return
        val mediaTarget = targets.optJSONObject("media") ?: return
        val targetStep = mediaTarget.optInt("step", -1)
        val rampPlan = result.optJSONObject("ramp")

        val audioManager = context.getSystemService(Context.AUDIO_SERVICE) as AudioManager
        if (targetStep >= 0) {
            val rampController = VolumeRampController(audioManager)
            rampController.executeRamp(
                streamType = AudioManager.STREAM_MUSIC,
                toStep = targetStep,
                rampPlan = rampPlan
            )
        }
    }
}
