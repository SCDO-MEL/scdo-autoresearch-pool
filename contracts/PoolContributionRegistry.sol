// SPDX-License-Identifier: MIT
pragma solidity ^0.8.20;

/// @title PoolContributionRegistry - deployed on SCDO Shard0 mainnet
/// @notice Records GPU-pool contribution credit snapshots attested by the resolver.
///         Holds no funds: no payable functions.
contract PoolContributionRegistry {
    uint256 public constant SCDO_SHARD0_CHAIN_ID = 5680;
    address public owner;
    address public resolver;

    struct Snapshot {
        uint256 campaignId;
        bytes32 ledgerHash;     // sha256/keccak of the off-chain contribution ledger
        uint256 totalCredits;
        uint256 workerCount;
        uint256 recordedAt;
    }

    Snapshot[] private _snapshots;
    mapping(uint256 => mapping(address => uint256)) public credits; // campaignId => payout => credits

    event SnapshotRecorded(uint256 indexed snapshotId, uint256 indexed campaignId, bytes32 ledgerHash, uint256 totalCredits, uint256 workerCount);
    event CreditsRecorded(uint256 indexed campaignId, address indexed payout, uint256 creditUnits);

    constructor(address resolver_) {
        require(block.chainid == SCDO_SHARD0_CHAIN_ID, "wrong chain: SCDO Shard0 = 5680");
        owner = msg.sender;
        resolver = resolver_ == address(0) ? msg.sender : resolver_;
    }

    modifier onlyResolver() {
        require(msg.sender == resolver || msg.sender == owner, "not resolver");
        _;
    }

    function recordSnapshot(uint256 campaignId, bytes32 ledgerHash, uint256 totalCredits, uint256 workerCount)
        external onlyResolver returns (uint256 snapshotId)
    {
        _snapshots.push(Snapshot(campaignId, ledgerHash, totalCredits, workerCount, block.timestamp));
        snapshotId = _snapshots.length - 1;
        emit SnapshotRecorded(snapshotId, campaignId, ledgerHash, totalCredits, workerCount);
    }

    function recordCredits(uint256 campaignId, address[] calldata payouts, uint256[] calldata units) external onlyResolver {
        require(payouts.length == units.length, "length mismatch");
        for (uint256 i = 0; i < payouts.length; i++) {
            credits[campaignId][payouts[i]] = units[i];
            emit CreditsRecorded(campaignId, payouts[i], units[i]);
        }
    }

    function snapshotCount() external view returns (uint256) { return _snapshots.length; }
    function getSnapshot(uint256 id) external view returns (Snapshot memory) { return _snapshots[id]; }
}
