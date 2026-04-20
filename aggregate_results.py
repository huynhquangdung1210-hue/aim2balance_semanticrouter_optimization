#!/usr/bin/env python3
"""
Aggregate text router evaluation results.
"""

import json
import os
from pathlib import Path

def main():
    results_dir = Path("results/text_router")
    summaries = []

    for file_path in results_dir.glob("*_summary.json"):
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
                if 'model' in data and 'average_accuracy' in data:
                    summaries.append(data)
                else:
                    print(f"Skipping {file_path.name}: missing required fields")
        except Exception as e:
            print(f"Error reading {file_path}: {e}")

    # Sort by average accuracy
    summaries.sort(key=lambda x: x.get('average_accuracy', 0), reverse=True)

    print("Text Router Evaluation Results")
    print("=" * 50)
    print("<10")
    print("-" * 50)

    for summary in summaries:
        model = summary['model']
        accuracy = summary['average_accuracy']
        print("<30")

    # Save overall summary
    overall = {
        'evaluation_type': 'text_router',
        'models_evaluated': len(summaries),
        'results': summaries
    }

    with open(results_dir / "overall_summary.json", 'w', encoding='utf-8') as f:
        json.dump(overall, f, indent=2, ensure_ascii=False)

    print(f"\nOverall summary saved to {results_dir / 'overall_summary.json'}")

if __name__ == "__main__":
    main()