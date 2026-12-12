# commerce-erp-sync Integration Adapter

`llm-control-plane` governs catalog, currency, and ERP stock-reconciliation invariants before calling `commerce-erp-sync`'s public FastAPI endpoints (`POST /products/sync`, `POST /orders`, `POST /reconcile`).
Measured on the 12-case fixture suite (`tests/test_commerce_erp_sync_integration.py`): raw unguarded passthrough scores `6/12` (`0.5000`) -> `CommerceErpSyncAdapter` catches `12/12` (`1.0000`).
Run end to end against fixtures or unit integration tests with `PYTHONPATH=. python integrations/commerce-erp-sync/adapter.py` and `pytest tests/test_commerce_erp_sync_integration.py -v`.
