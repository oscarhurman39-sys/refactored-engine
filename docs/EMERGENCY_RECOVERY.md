# Emergency stop and recovery checklist

Use this checklist for PAPER and an explicitly approved MT5 demo account. It does
not authorize real-money trading. The live-order boundary remains locked.

## Practice without a broker

Run the isolated persistence drill:

```powershell
py -3 -m refactored_engine.cli emergency-drill `
  --config config/paper.yaml `
  --output reports/emergency-drill.json
```

The drill uses a temporary local database. It proves that activation survives a
restart, a wrong reset phrase is refused, the exact manual reset works, and both
events are audited. It does not connect to market data, MT5, or an account and it
does not place or close an order.

## When something looks unsafe

1. Activate the emergency stop immediately and write a specific reason.
2. Pause new entries. Do not restart the application as a way to clear the
   problem; the stop is designed to survive restart.
3. Check the broker or simulator directly. Record the account ID, connection
   state, open positions, pending orders, and attached stop/target protection.
4. Run the system position check. A mismatch means new entries remain blocked.
5. Request cancellation of pending orders owned by this system. Never cancel
   unrelated orders automatically.
6. Decide separately whether system-owned positions should be closed. A temporary
   data error is not permission to close blindly. The local PAPER control refuses
   a close without a current executable quote.
7. Preserve logs, screenshots, audit export, terminal messages, and the exact time
   of the event. Do not edit old audit rows.
8. Diagnose the cause: old data, database failure, connection loss, position
   mismatch, rejected protection, loss limit, clock difference, World Monitor
   outage, or code/configuration error.

## Before resetting the emergency stop

Confirm all of these in plain language:

- The account identity and demo status are correct.
- Internal and broker positions match.
- Every remaining position has confirmed protection.
- Pending system orders are understood.
- Market and account information are current.
- The database is writable and the audit export succeeds.
- Daily loss, total drawdown, trade count, and loss streak are understood.
- World Monitor required inputs are current, or new entries will remain blocked.
- The original incident has a written cause and resolution.

Use the dashboard reset control, provide the completed review note, and confirm
the exact phrase `RESET EMERGENCY STOP`. Resetting the emergency stop does not
override another block. Resume new entries separately only after the health screen
is green and the exact resume confirmation is accepted.

## After recovery

Export the audit, run a restart check, and document remaining limitations. If the
incident involved an uncertain MT5 submission, do not retry it until reconciliation
proves whether the broker accepted the first request. If any credential may have
been exposed, revoke and rotate it outside the application before continuing.
