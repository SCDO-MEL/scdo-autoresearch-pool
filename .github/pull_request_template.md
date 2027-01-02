## Summary

<!-- What does this change, and why? Keep the description focused. -->

## Testing

- [ ] `python3 -m unittest discover -s tests -v`
- [ ] Contract tests, if `contracts/` changed: `python3 contracts/test/test_bounty_contract.py`, `python3 contracts/test/test_pool_contribution_registry.py`, `python3 contracts/test/test_pool_reward_distributor.py`, `python3 contracts/test/test_compute_escrow.py`
- [ ] I did not commit secrets, private keys, wallet files, or `.env` files

## Security impact

`GOVERNANCE.md` requires an explicit review note for security-sensitive changes
(coordinator auth, worker isolation, contract settlement, CI permissions).

- [ ] This change is not security-sensitive
- [ ] This change is security-sensitive. Review note:

<!-- If security-sensitive, describe the trust-boundary effect and why the change is safe. -->
