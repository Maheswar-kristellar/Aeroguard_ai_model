#!/usr/bin/env python3
"""
Real-time alerts monitor.
Watch alerts.jsonl and display them with color coding.

Usage:
    python monitor_alerts.py [--file alerts.jsonl] [--filter HIGH,CRITICAL]
"""

import json
import time
import sys
import os
from datetime import datetime
from collections import defaultdict

# ANSI color codes
COLORS = {
    "CRITICAL": "\033[91m",  # Red
    "HIGH": "\033[93m",      # Yellow
    "MEDIUM": "\033[94m",    # Blue
    "LOW": "\033[92m",       # Green
    "NORMAL": "\033[96m",    # Cyan
    "RESET": "\033[0m",
    "BOLD": "\033[1m",
}

def format_alert(alert):
    """Format alert for display."""
    risk = alert.get("risk_label", "UNKNOWN")
    color = COLORS.get(risk, "")
    reset = COLORS["RESET"]
    
    src_ip = alert.get("src_ip", "?")
    dst_ip = alert.get("dst_ip", "?")
    risk_score = alert.get("risk_score", 0)
    timestamp = alert.get("timestamp", datetime.now().isoformat())
    attack_type = alert.get("attack_type", "Unknown")
    
    return (f"{color}{COLORS['BOLD']}[{risk:8s}]{reset} "
            f"{src_ip:15s} → {dst_ip:15s} | "
            f"risk={risk_score:.4f} | type={attack_type:15s} | "
            f"{timestamp}")

def monitor_alerts_file(filepath="alerts.jsonl", filter_levels=None, tail=10):
    """Monitor alerts.jsonl file and display in real-time."""
    
    if not os.path.exists(filepath):
        print(f"File not found: {filepath}")
        return
    
    print(f"\n{'='*100}")
    print(f"📊 Monitoring: {filepath}")
    if filter_levels:
        print(f"   Filter: {', '.join(filter_levels)}")
    print(f"{'='*100}\n")
    
    last_pos = 0
    stats = defaultdict(int)
    
    try:
        while True:
            try:
                with open(filepath, "r") as f:
                    # Seek to last position
                    f.seek(last_pos)
                    
                    new_alerts = []
                    for line in f:
                        if line.strip():
                            try:
                                alert = json.loads(line)
                                risk_label = alert.get("risk_label", "UNKNOWN")
                                
                                # Apply filter
                                if filter_levels and risk_label not in filter_levels:
                                    continue
                                
                                new_alerts.append(alert)
                                stats[risk_label] += 1
                            except json.JSONDecodeError:
                                pass
                    
                    # Display new alerts
                    if new_alerts:
                        for alert in new_alerts[-tail:]:  # Show last N
                            print(format_alert(alert))
                    
                    # Update position
                    last_pos = f.tell()
                    
            except FileNotFoundError:
                pass
            
            time.sleep(1)
    
    except KeyboardInterrupt:
        print(f"\n\n{'='*100}")
        print("📈 Summary:")
        print(f"{'='*100}")
        for level in ["CRITICAL", "HIGH", "MEDIUM", "LOW", "NORMAL"]:
            if level in stats:
                emoji = "🔴" if level == "CRITICAL" else "🟠" if level == "HIGH" else "🟡" if level == "MEDIUM" else "🟢" if level == "LOW" else "⚪"
                print(f"{emoji} {level:10s}: {stats[level]:5d} alerts")
        print(f"{'='*100}\n")

def export_alerts_summary(filepath="alerts.jsonl"):
    """Generate a summary report from alerts."""
    
    if not os.path.exists(filepath):
        print(f"File not found: {filepath}")
        return
    
    alerts = []
    stats = defaultdict(int)
    attack_types = defaultdict(int)
    src_ips = defaultdict(int)
    
    with open(filepath, "r") as f:
        for line in f:
            if line.strip():
                try:
                    alert = json.loads(line)
                    alerts.append(alert)
                    stats[alert.get("risk_label", "UNKNOWN")] += 1
                    attack_types[alert.get("attack_type", "Unknown")] += 1
                    src_ips[alert.get("src_ip", "?")] += 1
                except json.JSONDecodeError:
                    pass
    
    print(f"\n{'='*80}")
    print("📋 ALERTS SUMMARY REPORT")
    print(f"{'='*80}\n")
    
    print(f"Total Alerts: {len(alerts)}\n")
    
    print("Risk Distribution:")
    for level in ["CRITICAL", "HIGH", "MEDIUM", "LOW", "NORMAL"]:
        count = stats.get(level, 0)
        pct = (count / len(alerts) * 100) if alerts else 0
        bar = "█" * int(pct / 2)
        print(f"  {level:10s}: {count:5d} ({pct:5.1f}%) {bar}")
    
    print(f"\nTop Attack Types:")
    for attack_type, count in sorted(attack_types.items(), key=lambda x: x[1], reverse=True)[:5]:
        print(f"  {attack_type:20s}: {count:5d}")
    
    print(f"\nMost Active Source IPs:")
    for src_ip, count in sorted(src_ips.items(), key=lambda x: x[1], reverse=True)[:5]:
        print(f"  {src_ip:20s}: {count:5d}")
    
    print(f"\n{'='*80}\n")

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Monitor real-time alerts from alerts.jsonl")
    parser.add_argument("--file", default="alerts.jsonl", help="Path to alerts.jsonl file")
    parser.add_argument("--filter", help="Comma-separated risk levels to show (e.g., HIGH,CRITICAL)")
    parser.add_argument("--tail", type=int, default=10, help="Show last N alerts per update")
    parser.add_argument("--report", action="store_true", help="Generate summary report and exit")
    
    args = parser.parse_args()
    
    # Generate report mode
    if args.report:
        export_alerts_summary(args.file)
        sys.exit(0)
    
    # Parse filter
    filter_levels = None
    if args.filter:
        filter_levels = [l.strip().upper() for l in args.filter.split(",")]
    
    # Start monitoring
    monitor_alerts_file(args.file, filter_levels, args.tail)
