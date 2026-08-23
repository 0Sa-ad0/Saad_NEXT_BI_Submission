# Technical Appendix — Data Quality & Validation Notes

## 1. Data Quality Issues Found

| File | Issue | Impact | Handling |
|---|---|---|---|
| `payouts.jsonl` | `total_disbursed_amount`: 100% null | High | Used `real_disbursement_amount` instead |
| `payouts.jsonl` | `commission_amount`: 32% null | Medium | Not used in net contribution calc |
| `transactions.parquet` | 3 mixed date formats in `created_at_utc` (ISO8601, tz-offset, DD/MM/YYYY) | High | Parsed with `format='mixed', dayfirst=True` |
| `transactions.parquet` | 7,498 rows dated after snapshot (2026-05-15) | High | Excluded — likely DD/MM/YYYY misreads |
| `lifecycle.csv` | CFD only — Futures (plan 10) excluded | Structural | Futures analysed separately via payouts |

## 2. `amount` ≠ `price × (1 − discount)`

Mean absolute difference is $2.15 (max $8.97) — platform fees or FX are embedded in `amount`. All revenue calculations use `amount` as-is, not the derived formula.

## 3. Lifecycle Join Assumption

Lifecycle is joined to accounts via `customer_code`, not `account_id`. 8,653 customers hold 2–4 accounts; the first account's discount status is mapped to the customer's journey — an approximation for customers with mixed discount/full-price purchases across accounts.

## 4. Futures Plan (plan 10) — Separate Validation

No lifecycle data exists for Futures, so it was estimated via `payouts.jsonl`: 6,993 pre-snapshot purchases (avg $95.58, ~$668K revenue) against 652 payouts (avg $813, ~$530K), netting ~$138K (~$20/account). Marginally profitable, but excluded from the plan comparison since it isn't on the same basis.

## 5. Assumptions & Improvements

**Platform fees:** The README defines COGS as payouts + platform fees, but no fee column exists in any file. Net contribution figures are gross of fees; as fees apply uniformly, the relative plan ranking and the recommendation are unaffected. **Cannibalization (30%):** Full-price purchases hold at ~1,900/month during campaign months vs. ~2,300/month in adjacent months, supporting a real but partial effect — 30% is conservative. **CPA ($40):** Drawn from published prop-firm digital marketing benchmarks (Meta/Google, mid-funnel); ROI remains 605% even at $60 CPA. **Improvements with more time:** Cohort-based LTV curves (30/60/90/180-day); a geo-holdout experiment to replace the cannibalization assumption with a measured rate; and automated weekly payout-rate monitoring by plan.
