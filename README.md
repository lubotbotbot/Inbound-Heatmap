# Inbound-Heatmap
Automated inboudn pallet damage detection and cumulative heatmap visualization tool 
# Automated Inbound Pallet Damage Heatmapping Tool

## Project Overview

This tool was developed as part of the Northern Illinois University Industrial and Systems Engineering Senior Design Project for Del Monte Foods, Fall 2026.

## Purpose

The program converts scanned inbound pallet inspection forms into cumulative and normalized heatmaps to visualize recurring locations of observed pallet damage.

## Functionality

- Converts scanned PDF inspection forms into digital images.
- Detects marked cells representing observed damage locations.
- Aggregates damage observations across multiple pallet inspections.
- Generates cumulative frequency and normalized intensity heatmaps.
- Provides descriptive statistics for inbound quality analysis.

## Source Files

- `pallet_scan.py` — Inspection form processing and marked-cell detection.
- `delmonte_dashboard.py` — Data aggregation and heatmap visualization.

## Development Status

The program was developed and demonstrated as a functional pilot. Further development is recommended to incorporate automated supplier identification and originating facility classification.

## AI Disclosure

ChatGPT (OpenAI) was utilized to assist with Python code generation, debugging, and refinement.
