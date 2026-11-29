import 'package:flutter/material.dart';

class SplGaugeWidget extends StatelessWidget {
  final double splDba;
  final double weeklyDosePercent;
  final String riskLevel;

  const SplGaugeWidget({
    Key? key,
    required this.splDba,
    required this.weeklyDosePercent,
    required this.riskLevel,
  }) : super(key: key);

  Color _getRiskColor() {
    switch (riskLevel) {
      case 'EXCEEDED':
        return Colors.redAccent;
      case 'HIGH':
        return Colors.deepOrangeAccent;
      case 'MODERATE':
        return Colors.amber;
      case 'LOW':
      default:
        return Colors.tealAccent;
    }
  }

  @override
  Widget build(BuildContext context) {
    final riskColor = _getRiskColor();
    final clampedSpl = splDba.clamp(40.0, 110.0);
    final splFraction = (clampedSpl - 40.0) / 70.0;

    return Container(
      padding: const EdgeInsets.all(16.0),
      decoration: BoxDecoration(
        color: const Color(0xFF1E222D),
        borderRadius: BorderRadius.circular(16.0),
        border: Border.all(color: Colors.white12),
      ),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Row(
            mainAxisAlignment: MainAxisAlignment.spaceBetween,
            children: [
              const Text(
                'Acoustic Pressure & Exposure',
                style: TextStyle(
                  color: Colors.white70,
                  fontSize: 14.0,
                  fontWeight: FontWeight.w600,
                ),
              ),
              Container(
                padding: const EdgeInsets.symmetric(horizontal: 8.0, vertical: 4.0),
                decoration: BoxDecoration(
                  color: riskColor.withOpacity(0.2),
                  borderRadius: BorderRadius.circular(8.0),
                  border: Border.all(color: riskColor),
                ),
                child: Text(
                  'WHO DOSE: $riskLevel',
                  style: TextStyle(
                    color: riskColor,
                    fontSize: 11.0,
                    fontWeight: FontWeight.bold,
                  ),
                ),
              ),
            ],
          ),
          const SizedBox(height: 16.0),
          Row(
            children: [
              Expanded(
                flex: 3,
                child: Column(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: [
                    Text(
                      '${splDba.toStringAsFixed(1)} dBA',
                      style: const TextStyle(
                        color: Colors.white,
                        fontSize: 32.0,
                        fontWeight: FontWeight.bold,
                        letterSpacing: -0.5,
                      ),
                    ),
                    const SizedBox(height: 4.0),
                    const Text(
                      'Estimated Ear-Canal SPL',
                      style: TextStyle(color: Colors.white38, fontSize: 12.0),
                    ),
                  ],
                ),
              ),
              Expanded(
                flex: 2,
                child: Column(
                  crossAxisAlignment: CrossAxisAlignment.end,
                  children: [
                    Text(
                      '${weeklyDosePercent.toStringAsFixed(1)}%',
                      style: TextStyle(
                        color: riskColor,
                        fontSize: 22.0,
                        fontWeight: FontWeight.bold,
                      ),
                    ),
                    const SizedBox(height: 4.0),
                    const Text(
                      '7-Day WHO Budget',
                      style: TextStyle(color: Colors.white38, fontSize: 11.0),
                    ),
                  ],
                ),
              ),
            ],
          ),
          const SizedBox(height: 14.0),
          ClipRRect(
            borderRadius: BorderRadius.circular(4.0),
            child: LinearProgressIndicator(
              value: splFraction,
              backgroundColor: Colors.white10,
              valueColor: AlwaysStoppedAnimation<Color>(
                splDba > 85.0
                    ? Colors.redAccent
                    : splDba > 75.0
                        ? Colors.amberAccent
                        : Colors.tealAccent,
              ),
              minHeight: 8.0,
            ),
          ),
          const SizedBox(height: 6.0),
          const Row(
            mainAxisAlignment: MainAxisAlignment.spaceBetween,
            children: [
              Text('40 dBA (Whisper)', style: TextStyle(color: Colors.white24, fontSize: 10.0)),
              Text('80 dBA (WHO Safe Limit)', style: TextStyle(color: Colors.amber, fontSize: 10.0)),
              Text('110 dBA', style: TextStyle(color: Colors.white24, fontSize: 10.0)),
            ],
          ),
        ],
      ),
    );
  }
}
