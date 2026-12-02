# CR-001: Receive scans from the phone app

- **Date:** 2026-12-01
- **Requested by:** owner (chat request)
- **Status:** Proposed
- **Approved by (owner):** pending
- **Amendment (if approved):** AMD-001

## What is the change?
A single-user LAN server (`server/`): pairing, resumable upload, one job at a time, result download.

## Which charter section does it touch?
Section 7 non-goal "Backend platform: accounts and queues (Project G)". No accounts; the queue is one local worker.
Semantics (openings, objects) stay out.

## Why is it needed?
The phone app and this backend were not connected.

## Impact
Tasks T-028, T-029, T-030; ADR 003.
