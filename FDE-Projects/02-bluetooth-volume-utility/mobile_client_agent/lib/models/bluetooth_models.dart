import 'dart:convert';

class StreamTarget {
  final int percent;
  final int step;
  final int maxSteps;
  final double iosScalar;
  final double gainDbfs;
  final double? estimatedSplDba;
  final int? deltaFromCurrentPercent;
  final List<String> adjustments;

  StreamTarget({
    required this.percent,
    required this.step,
    required this.maxSteps,
    required this.iosScalar,
    required this.gainDbfs,
    this.estimatedSplDba,
    this.deltaFromCurrentPercent,
    required this.adjustments,
  });

  factory StreamTarget.fromJson(Map<String, dynamic> json) {
    return StreamTarget(
      percent: json['percent'] as int,
      step: json['step'] as int,
      maxSteps: json['max_steps'] as int,
      iosScalar: (json['ios_scalar'] as num).toDouble(),
      gainDbfs: (json['gain_dbfs'] as num).toDouble(),
      estimatedSplDba: json['estimated_spl_dba'] != null ? (json['estimated_spl_dba'] as num).toDouble() : null,
      deltaFromCurrentPercent: json['delta_from_current_percent'] as int?,
      adjustments: List<String>.from(json['adjustments'] ?? []),
    );
  }
}

class RampPlan {
  final bool enabled;
  final int? fromPercent;
  final int toPercent;
  final int steps;
  final int stepIntervalMs;
  final int durationMs;

  RampPlan({
    required this.enabled,
    this.fromPercent,
    required this.toPercent,
    required this.steps,
    required this.stepIntervalMs,
    required this.durationMs,
  });

  factory RampPlan.fromJson(Map<String, dynamic> json) {
    return RampPlan(
      enabled: json['enabled'] as bool? ?? false,
      fromPercent: json['from_percent'] as int?,
      toPercent: json['to_percent'] as int? ?? 0,
      steps: json['steps'] as int? ?? 0,
      stepIntervalMs: json['step_interval_ms'] as int? ?? 0,
      durationMs: json['duration_ms'] as int? ?? 0,
    );
  }
}

class ExposureStatus {
  final double weeklyDosePercent;
  final String riskLevel;
  final double? targetMediaSplDba;
  final double? allowedMinutesAtTargetThisWeek;

  ExposureStatus({
    required this.weeklyDosePercent,
    required this.riskLevel,
    this.targetMediaSplDba,
    this.allowedMinutesAtTargetThisWeek,
  });

  factory ExposureStatus.fromJson(Map<String, dynamic> json) {
    return ExposureStatus(
      weeklyDosePercent: (json['weekly_dose_percent'] as num?)?.toDouble() ?? 0.0,
      riskLevel: json['risk_level'] as String? ?? 'LOW',
      targetMediaSplDba: (json['target_media_spl_dba'] as num?)?.toDouble(),
      allowedMinutesAtTargetThisWeek: (json['allowed_minutes_at_target_this_week'] as num?)?.toDouble(),
    );
  }
}

class EventResult {
  final String eventId;
  final bool idempotentReplay;
  final String macAddress;
  final String profileMatch;
  final String? profileId;
  final String deviceClass;
  final String? deviceName;
  final String linkState;
  final String action;
  final String applyMode;
  final Map<String, StreamTarget> targets;
  final RampPlan ramp;
  final ExposureStatus exposure;
  final List<String> decisionTrace;

  EventResult({
    required this.eventId,
    required this.idempotentReplay,
    required this.macAddress,
    required this.profileMatch,
    this.profileId,
    required this.deviceClass,
    this.deviceName,
    required this.linkState,
    required this.action,
    required this.applyMode,
    required this.targets,
    required this.ramp,
    required this.exposure,
    required this.decisionTrace,
  });

  factory EventResult.fromJson(Map<String, dynamic> json) {
    final rawTargets = json['targets'] as Map<String, dynamic>? ?? {};
    final parsedTargets = rawTargets.map(
      (key, value) => MapEntry(key, StreamTarget.fromJson(value as Map<String, dynamic>)),
    );

    return EventResult(
      eventId: json['event_id'] as String,
      idempotentReplay: json['idempotent_replay'] as bool? ?? false,
      macAddress: json['mac_address'] as String,
      profileMatch: json['profile_match'] as String? ?? 'REGISTERED',
      profileId: json['profile_id'] as String?,
      deviceClass: json['device_class'] as String? ?? 'UNKNOWN',
      deviceName: json['device_name'] as String?,
      linkState: json['link_state'] as String? ?? 'CONNECTED',
      action: json['action'] as String,
      applyMode: json['apply_mode'] as String,
      targets: parsedTargets,
      ramp: RampPlan.fromJson(json['ramp'] as Map<String, dynamic>? ?? {}),
      exposure: ExposureStatus.fromJson(json['exposure'] as Map<String, dynamic>? ?? {}),
      decisionTrace: List<String>.from(json['decision_trace'] ?? []),
    );
  }
}
