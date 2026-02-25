# Combat Log Analysis

- Records analyzed: 2
- Fight duration: 2.5s

## Timeline
- t=1.0s: ability fire_iv (llm_decision)
- t=3.5s: wait  (parse_error: bad)

## Mistakes
- At 3.5s, waited while GCD abilities were ready (fire_iv).

## Performance
```json
{
  "job_name": "Black Mage",
  "elapsed_fight_time_sec": 2.5,
  "dps": {
    "gcd_uptime": 1.0,
    "ogcd_usage_on_cooldown_pct": 1.0,
    "dot_uptime": 0.0,
    "ability_usage": {
      "fire_iv": 1
    },
    "ability_usage_vs_expected": {
      "amplifier": -0.08333333333333333,
      "despair": -0.08333333333333333,
      "fire_iii": -0.08333333333333333,
      "fire_iv": 0.6666666666666667,
      "ley_lines": -0.08333333333333333,
      "sharpcast": -0.08333333333333333,
      "thunder_iii": -0.08333333333333333,
      "triplecast": -0.08333333333333333,
      "xenoglossy": -0.08333333333333333
    }
  },
  "survival": {
    "deaths": 0,
    "avoidable_aoe_hits": 0,
    "low_hp_events": 0,
    "low_hp_duration_sec": 0.0,
    "healer_gcd_heals_needed": 0
  },
  "execution": {
    "llm_response_rate": 0.5,
    "parse_error_rate": 0.5,
    "timeout_rate": 0.0,
    "rule_engine_override_rate": 0.0,
    "average_decision_latency_ms": 0.0,
    "llm_calls": 2,
    "decision_count": 2
  },
  "gcd": {
    "ideal_interval_sec": 2.5,
    "avg_interval_sec": 0.0,
    "intervals_tracked": 0,
    "clips": 0,
    "gaps": 0,
    "clip_rate": 0.0,
    "gap_rate": 0.0,
    "gcd_actions_per_min": 24.0
  }
}
```

## Rotation Alignment
- Opener match: 0/1 steps

## DPS Estimate
- GCD actions/min: 24.00
- Estimated performance score: 100.0/100

## Suggestions
- DoT uptime is 0.0% - refresh target DoT earlier.
- Parse error rate is 50.0% - enforce grammar-constrained output.

## Prompt Improvements
- Prioritize: DoT uptime is 0.0% - refresh target DoT earlier.
- Prioritize: Parse error rate is 50.0% - enforce grammar-constrained output.
- Avoid repeating: At 3.5s, waited while GCD abilities were ready (fire_iv).
